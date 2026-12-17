from __future__ import annotations

import ast
import json
import os
import shutil
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

from .common import (
    append_jsonl,
    is_available_by,
    read_csv,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .temporal_metadata import load_source_times


def _estimated_cost(usage: dict[str, int], pricing: dict[str, Any]) -> float:
    input_tokens = int(usage.get("input_tokens", 0))
    cached_tokens = int(usage.get("cached_input_tokens", 0))
    output_tokens = int(usage.get("output_tokens", 0))
    uncached = max(0, input_tokens - cached_tokens)
    return (
        uncached * float(pricing["input"])
        + cached_tokens * float(pricing.get("cached_input", pricing["input"]))
        + output_tokens * float(pricing["output"])
    ) / 1_000_000


def _callback_context() -> Any:
    try:
        from langchain_community.callbacks.manager import get_openai_callback

        return get_openai_callback()
    except ImportError:
        return nullcontext(None)


def _usage_from_callback(callback: Any, pricing: dict[str, Any]) -> dict[str, Any]:
    if callback is None:
        return {
            "available": False,
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": 0.0,
        }
    input_tokens = int(getattr(callback, "prompt_tokens", 0) or 0)
    output_tokens = int(getattr(callback, "completion_tokens", 0) or 0)
    cached_tokens = int(
        getattr(callback, "prompt_tokens_cached", 0)
        or getattr(callback, "cached_prompt_tokens", 0)
        or 0
    )
    usage = {
        "available": True,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_tokens,
        "output_tokens": output_tokens,
        "total_tokens": int(getattr(callback, "total_tokens", 0) or input_tokens + output_tokens),
    }
    usage["estimated_cost_usd"] = round(_estimated_cost(usage, pricing), 9)
    usage["callback_reported_cost_usd"] = float(getattr(callback, "total_cost", 0.0) or 0.0)
    return usage


@contextmanager
def _embedding_request_truncation(truncate_prompt_tokens: int | None) -> Any:
    """Apply vLLM's documented embedding truncation parameter uniformly.

    The official Qwen3 API-mode wrapper does not expose the vLLM
    ``truncate_prompt_tokens`` request field.  Inject it only while calling the
    local embeddings endpoint.  A value of -1 means the model's maximum context
    length and uses vLLM's deterministic left-truncation behavior.
    """

    if truncate_prompt_tokens is None:
        yield
        return
    if truncate_prompt_tokens < -1 or truncate_prompt_tokens == 0:
        raise ValueError("embedding_truncate_prompt_tokens must be -1 or a positive integer")

    from openai.resources.embeddings import Embeddings

    original_create = Embeddings.create

    def create_with_truncation(resource: Any, *args: Any, **kwargs: Any) -> Any:
        extra_body = dict(kwargs.pop("extra_body", None) or {})
        extra_body.setdefault("truncate_prompt_tokens", truncate_prompt_tokens)
        return original_create(resource, *args, extra_body=extra_body, **kwargs)

    Embeddings.create = create_with_truncation  # type: ignore[method-assign]
    try:
        yield
    finally:
        Embeddings.create = original_create  # type: ignore[method-assign]


def _resolve_checkpoint(cfg: dict[str, Any]) -> str:
    local = str(cfg["official"].get("local_checkpoint_path") or "").strip()
    if local:
        path = Path(local)
        if not path.exists():
            raise FileNotFoundError(f"Configured local checkpoint does not exist: {path}")
        return str(path)
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=str(cfg["official"]["checkpoint"]),
        revision=str(cfg["official"]["checkpoint_revision"]),
        cache_dir=str(cfg["project"]["hf_cache_root"]),
    )


def _resolve_text_embedding(cfg: dict[str, Any]) -> str:
    local = str(cfg["official"].get("local_text_embedding_path") or "").strip()
    if local:
        path = Path(local)
        if not path.exists():
            raise FileNotFoundError(f"Configured local text embedding does not exist: {path}")
        return str(path)
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=str(cfg["official"]["text_embedding_model"]),
        revision=str(cfg["official"]["text_embedding_revision"]),
        cache_dir=str(cfg["project"]["hf_cache_root"]),
    )


def _prepare_runtime_checkpoint(cfg: dict[str, Any]) -> str:
    """Create an immutable-weight runtime view with a revision-pinned embedder path.

    The official checkpoint config stores the embedding repository name but not its
    revision.  We preserve the official model weights and configuration values, and
    change only ``text_emb_model_name`` to the exact local snapshot selected in the
    experiment config.  This prevents a future Hugging Face ``main`` revision from
    silently changing the experiment.
    """

    source_root = Path(_resolve_checkpoint(cfg)).resolve()
    embedding_root = Path(_resolve_text_embedding(cfg)).resolve()
    source_config_path = source_root / "config.json"
    source_weights_reference = source_root / "model.pth"
    if not source_config_path.exists() or not source_weights_reference.exists():
        raise FileNotFoundError(
            f"Checkpoint is missing config.json or model.pth: {source_root}"
        )
    # Hugging Face snapshots normally expose model.pth as a relative symlink
    # into the repository blob store.  Hard-link the resolved blob, not the
    # snapshot symlink, because the latter becomes broken in a different dir.
    source_weights_path = source_weights_reference.resolve(strict=True)

    with source_config_path.open("r", encoding="utf-8") as handle:
        runtime_config = json.load(handle)
    dataset_config = runtime_config.get("dataset_config") or {}
    embedding_config = dataset_config.get("text_emb_model_cfgs") or {}
    if not embedding_config:
        raise ValueError("Checkpoint dataset_config.text_emb_model_cfgs is missing")
    configured_model = str(embedding_config.get("text_emb_model_name") or "")
    expected_model = str(cfg["official"]["text_embedding_model"])
    if configured_model != expected_model:
        raise ValueError(
            "Checkpoint embedding model mismatch: "
            f"expected {expected_model!r}, found {configured_model!r}"
        )
    embedding_config["text_emb_model_name"] = str(embedding_root)
    embedding_backend = str(
        cfg["retrieval"].get("embedding_backend", "vllm_http")
    ).strip().lower()
    # Keep the official embedding model and inputs unchanged while making the
    # HTTP serving batch fit reliably in the configured vLLM worker.  Batch
    # size affects request partitioning only; it does not change the encoded
    # texts or the model weights.
    embedding_batch_size = int(
        cfg["retrieval"].get(
            "embedding_batch_size", embedding_config.get("batch_size", 32)
        )
    )
    if embedding_batch_size < 1:
        raise ValueError("embedding_batch_size must be a positive integer")
    embedding_vllm_timeout = int(
        cfg["retrieval"].get(
            "embedding_vllm_timeout_seconds",
            embedding_config.get("vllm_timeout", 600),
        )
    )
    if embedding_vllm_timeout < 1:
        raise ValueError("embedding_vllm_timeout_seconds must be a positive integer")
    embedding_config["batch_size"] = embedding_batch_size
    embedding_config["vllm_timeout"] = embedding_vllm_timeout
    embedding_api_base = str(cfg["retrieval"].get("embedding_api_base") or "").strip()
    if embedding_backend == "sentence_transformers":
        embedding_config["_target_"] = (
            "greasoner_baseline.embedding.SentenceTransformerQwen3TextEmbModel"
        )
        embedding_config["max_seq_length"] = int(
            cfg["retrieval"].get("embedding_max_seq_length", 32768)
        )
        embedding_config["device"] = str(
            cfg["retrieval"].get("embedding_device", "auto")
        )
        embedding_config.pop("api_base", None)
        embedding_config.pop("api_key", None)
        embedding_config.pop("vllm_timeout", None)
    elif embedding_backend == "vllm_http" and embedding_api_base:
        embedding_config["api_base"] = embedding_api_base
        embedding_config["api_key"] = str(
            cfg["retrieval"].get("embedding_api_key") or "EMPTY"
        )
    elif embedding_backend != "vllm_http":
        raise ValueError(f"Unsupported embedding_backend: {embedding_backend!r}")
    dataset_config["text_emb_model_cfgs"] = embedding_config
    runtime_config["dataset_config"] = dataset_config
    if runtime_config.get("text_emb_model_config"):
        runtime_config["text_emb_model_config"]["text_emb_model_name"] = str(
            embedding_root
        )

    runtime_root = Path(cfg["project"]["output_root"]) / "00_config" / "runtime_checkpoint"
    runtime_root.mkdir(parents=True, exist_ok=True)
    write_json(runtime_root / "config.json", runtime_config)

    runtime_weights_path = runtime_root / "model.pth"
    if runtime_weights_path.is_symlink():
        runtime_weights_path.unlink()
    elif runtime_weights_path.exists() and (
        runtime_weights_path.stat().st_size != source_weights_path.stat().st_size
    ):
        runtime_weights_path.unlink()
    if not runtime_weights_path.exists():
        try:
            os.link(source_weights_path, runtime_weights_path)
        except OSError:
            shutil.copy2(source_weights_path, runtime_weights_path)

    manifest = {
        "status": "READY",
        "checkpoint_repo": cfg["official"]["checkpoint"],
        "checkpoint_revision": cfg["official"]["checkpoint_revision"],
        "checkpoint_source_path": str(source_root),
        "checkpoint_weights_reference": str(source_weights_reference),
        "checkpoint_weights_blob": str(source_weights_path),
        "checkpoint_config_sha256": sha256_file(source_config_path),
        "checkpoint_weights_sha256": sha256_file(source_weights_path),
        "runtime_checkpoint_path": str(runtime_root),
        "runtime_weights_sha256": sha256_file(runtime_weights_path),
        "text_embedding_repo": cfg["official"]["text_embedding_model"],
        "text_embedding_revision": cfg["official"]["text_embedding_revision"],
        "text_embedding_path": str(embedding_root),
        "configuration_changes": {
            "text_emb_model_name": "replaced with pinned local snapshot path",
            "embedding_backend": embedding_backend,
            "api_base": embedding_api_base or None,
            "embedding_truncate_prompt_tokens": cfg["retrieval"].get(
                "embedding_truncate_prompt_tokens"
            ),
            "embedding_batch_size": embedding_batch_size,
            "embedding_vllm_timeout_seconds": embedding_vllm_timeout,
            "embedding_max_seq_length": embedding_config.get("max_seq_length"),
            "embedding_device": embedding_config.get("device"),
        },
        "weights_changed": False,
    }
    if manifest["checkpoint_weights_sha256"] != manifest["runtime_weights_sha256"]:
        raise ValueError("Runtime checkpoint weights differ from the official checkpoint")
    write_json(runtime_root / "runtime_manifest.json", manifest)
    return str(runtime_root)


def _build_runtime(cfg: dict[str, Any], company: str, quarter: str) -> Any:
    from gfmrag import GFMRetriever
    from gfmrag.graph_index_construction.entity_linking_model import ColbertELModel
    from gfmrag.graph_index_construction.ner_model import LLMNERModel

    output_root = Path(cfg["project"]["output_root"])
    ner_model = LLMNERModel(
        llm_api="openai",
        model_name=str(cfg["retrieval"]["ner_model_id"]),
        max_tokens=int(cfg["retrieval"]["ner_max_output_tokens"]),
    )
    el_model = ColbertELModel(
        model_name_or_path=str(cfg["project"]["colbert_model_path"]),
        root=str(output_root / "07_logs" / "entity_linking" / company / quarter),
        force=False,
        batch_size=int(cfg["retrieval"].get("entity_linker_batch_size", 32)),
        use_fast=False,
    )
    truncate_prompt_tokens = cfg["retrieval"].get("embedding_truncate_prompt_tokens")
    truncate_prompt_tokens = (
        int(truncate_prompt_tokens) if truncate_prompt_tokens is not None else None
    )
    with _embedding_request_truncation(truncate_prompt_tokens):
        return GFMRetriever.from_index(
            data_dir=str(output_root / "02_indexes" / company),
            data_name=quarter,
            model_path=_prepare_runtime_checkpoint(cfg),
            ner_model=ner_model,
            el_model=el_model,
            graph_constructor=None,
            force_reindex=False,
        )


def _selected_edges(
    cfg: dict[str, Any], company: str, quarter: str, selected_ids: set[str]
) -> list[dict[str, Any]]:
    index_root = (
        Path(cfg["project"]["output_root"]) / "02_indexes" / company / quarter
    )
    mapping_rows = read_jsonl(index_root / "node_mapping.jsonl")
    mapping = {row["canonical_name"]: row["node_id"] for row in mapping_rows}
    if len(mapping) != len(mapping_rows):
        raise ValueError(f"Duplicate canonical node names in {company}/{quarter}")
    result = []
    for row in read_csv(index_root / "processed" / "stage1" / "edges.csv"):
        source_id = mapping.get(row["source"])
        target_id = mapping.get(row["target"])
        if source_id is None or target_id is None:
            raise ValueError(f"Unmapped indexed edge in {company}/{quarter}")
        if source_id not in selected_ids or target_id not in selected_ids:
            continue
        attributes = ast.literal_eval(row["attributes"])
        result.append(
            {
                "edge_id": attributes.get("edge_id"),
                "source_id": source_id,
                "relation_type": row["relation"],
                "target_id": target_id,
                "confidence": attributes.get("confidence"),
            }
        )
    return result


def run_retrieval(
    cfg: dict[str, Any], *, limit: int | None = None, dry_run: bool = False
) -> dict[str, Any]:
    output_root = Path(cfg["project"]["output_root"])
    questions_path = output_root / "01_inputs" / "questions.jsonl"
    if not questions_path.exists():
        raise FileNotFoundError("Run scripts/01_validate_inputs.py first")
    questions = read_jsonl(questions_path)
    checkpoint_path = output_root / "03_retrieval" / "greasoner_checkpoint.jsonl"
    completed_rows = read_jsonl(checkpoint_path) if checkpoint_path.exists() else []
    completed_ids = {row["sample_id"] for row in completed_rows}
    pending = [row for row in questions if row["sample_id"] not in completed_ids]
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be at least 1")
        pending = pending[:limit]

    missing_indexes = []
    for row in pending:
        stage1 = (
            output_root
            / "02_indexes"
            / row["company"]
            / row["source_quarter"]
            / "processed"
            / "stage1"
        )
        missing = [name for name in ("nodes.csv", "relations.csv", "edges.csv") if not (stage1 / name).exists()]
        if not (stage1.parent.parent / "node_mapping.jsonl").exists():
            missing.append("node_mapping.jsonl")
        if missing:
            missing_indexes.append(
                {"company": row["company"], "quarter": row["source_quarter"], "missing": missing}
            )
    if missing_indexes:
        raise FileNotFoundError(f"Missing prepared indexes: {missing_indexes[:5]}")

    # Validate every selected collection's edge mapping before any paid NER
    # call. The same frozen index files are then used for the result export.
    if not dry_run:
        for company, quarter in sorted(
            {(row["company"], row["source_quarter"]) for row in pending}
        ):
            _selected_edges(cfg, company, quarter, set())

    if dry_run:
        result = {
            "status": "DRY_RUN",
            "selected": len(pending),
            "already_completed": len(completed_ids),
            "first_pending": pending[0] if pending else None,
            "checkpoint": cfg["official"]["checkpoint"],
            "checkpoint_revision": cfg["official"]["checkpoint_revision"],
            "target_types": cfg["retrieval"]["target_types"],
            "top_k_per_type": cfg["retrieval"]["top_k_per_type"],
            "api_calls": 0,
        }
        write_json(output_root / "03_retrieval" / "dry_run.json", result)
        return result

    os.environ["HF_HOME"] = str(cfg["project"]["hf_cache_root"])
    target_types = [str(value) for value in cfg["retrieval"]["target_types"]]
    top_k = int(cfg["retrieval"]["top_k_per_type"])
    pricing = cfg["retrieval"]["pricing_per_million_tokens"]
    source_times = load_source_times(cfg)
    initial_completed = len(completed_ids)
    runtime = None
    runtime_key: tuple[str, str] | None = None

    for index, question in enumerate(pending, start=1):
        key = (str(question["company"]), str(question["source_quarter"]))
        if key != runtime_key:
            runtime = _build_runtime(cfg, *key)
            runtime_key = key
        assert runtime is not None
        truncate_prompt_tokens = cfg["retrieval"].get(
            "embedding_truncate_prompt_tokens"
        )
        truncate_prompt_tokens = (
            int(truncate_prompt_tokens) if truncate_prompt_tokens is not None else None
        )
        with _callback_context() as callback, _embedding_request_truncation(
            truncate_prompt_tokens
        ):
            raw_result = runtime.retrieve(
                str(question["question"]),
                top_k=top_k,
                target_types=target_types,
            )
        usage = _usage_from_callback(callback, pricing)
        retrieved: list[dict[str, Any]] = []
        rank = 0
        selected_ids: set[str] = set()
        for target_type in target_types:
            for type_rank, item in enumerate(raw_result.get(target_type, []), start=1):
                rank += 1
                attributes = item.get("attributes") or {}
                node_id = str(attributes.get("node_id") or item["id"])
                available_time = str(attributes.get("available_time") or "").strip()
                source_time = source_times.get((key[0], key[1], node_id))
                if source_time and available_time and source_time != available_time:
                    raise ValueError(f"Indexed and source timestamps conflict: {key}/{node_id}")
                available_time = available_time or source_time or ""
                if not available_time or not is_available_by(
                    available_time, question["information_cutoff"]
                ):
                    raise ValueError(f"Missing or future evidence timestamp: {key}/{node_id}")
                selected_ids.add(node_id)
                retrieved.append(
                    {
                        "rank": rank,
                        "type_rank": type_rank,
                        "canonical_type": target_type,
                        "canonical_name": item["id"],
                        "node_id": node_id,
                        "layer": attributes.get("layer"),
                        "original_node_type": attributes.get("original_node_type"),
                        "label": attributes.get("label"),
                        "available_time": available_time,
                        "source_table": attributes.get("source_table"),
                        "score": float(item["score"]),
                        "search_text": attributes.get("search_text"),
                    }
                )
        record = {
            **question,
            "baseline": cfg["experiment"]["baseline"],
            "retrieval_method": cfg["retrieval"]["retrieval_method"],
            "checkpoint": cfg["official"]["checkpoint"],
            "checkpoint_revision": cfg["official"]["checkpoint_revision"],
            "target_types": target_types,
            "top_k_per_type": top_k,
            "embedding_truncate_prompt_tokens": truncate_prompt_tokens,
            "retrieved": retrieved,
            "selected_subgraph_edges": _selected_edges(cfg, *key, selected_ids),
            "usage": usage,
        }
        append_jsonl(checkpoint_path, record)
        completed_ids.add(question["sample_id"])
        completed_count = initial_completed + index
        print(
            f"[{completed_count}/{len(questions)}] {key[0]} {key[1]} "
            f"{question.get('question_id')} OK tokens={usage['total_tokens']:,} "
            f"cost=${usage['estimated_cost_usd']:.6f}",
            flush=True,
        )

    checkpoint_rows = read_jsonl(checkpoint_path) if checkpoint_path.exists() else []
    by_id = {row["sample_id"]: row for row in checkpoint_rows}
    ordered = [by_id[row["sample_id"]] for row in questions if row["sample_id"] in by_id]
    write_jsonl(output_root / "03_retrieval" / "retrieval_results.jsonl", ordered)
    aggregate = {
        "queries": len(ordered),
        "input_tokens": sum(int(row.get("usage", {}).get("input_tokens", 0)) for row in ordered),
        "cached_input_tokens": sum(int(row.get("usage", {}).get("cached_input_tokens", 0)) for row in ordered),
        "output_tokens": sum(int(row.get("usage", {}).get("output_tokens", 0)) for row in ordered),
        "total_tokens": sum(int(row.get("usage", {}).get("total_tokens", 0)) for row in ordered),
        "estimated_cost_usd": round(
            sum(float(row.get("usage", {}).get("estimated_cost_usd", 0.0)) for row in ordered), 9
        ),
    }
    result = {
        "status": "COMPLETED" if len(ordered) == len(questions) else "PARTIAL",
        "baseline": cfg["experiment"]["baseline"],
        "retrieval_method": cfg["retrieval"]["retrieval_method"],
        "checkpoint": cfg["official"]["checkpoint"],
        "target_types": target_types,
        "top_k_per_type": top_k,
        "embedding_truncate_prompt_tokens": cfg["retrieval"].get(
            "embedding_truncate_prompt_tokens"
        ),
        "questions": len(questions),
        "completed": len(ordered),
        "remaining": len(questions) - len(ordered),
        "usage": aggregate,
        "checkpoint_path": str(checkpoint_path),
    }
    write_json(output_root / "03_retrieval" / "retrieval_manifest.json", result)
    return result

