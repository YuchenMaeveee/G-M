from __future__ import annotations

import hashlib
import importlib
import json
import os
import random
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken

from .common import read_jsonl, selected_pairs, sha256_file, write_json, write_jsonl


EMBEDDING_KEY = "SBERT"


def _tree_config_fingerprint(cfg: dict[str, Any]) -> str:
    contract = {
        "raptor": {
            "implementation": cfg["raptor"]["implementation"],
            "official_commit": cfg["raptor"]["official_commit"],
            "tokenizer": cfg["raptor"]["tokenizer"],
            "max_tree_layers": cfg["raptor"]["max_tree_layers"],
            "clustering": cfg["raptor"]["clustering"],
            "reduction_dimension": cfg["raptor"]["reduction_dimension"],
            "soft_membership_threshold": cfg["raptor"][
                "soft_membership_threshold"
            ],
            "max_cluster_tokens": cfg["raptor"]["max_cluster_tokens"],
            "random_seed": cfg["raptor"]["random_seed"],
            "summary_max_output_tokens": cfg["raptor"][
                "summary_max_output_tokens"
            ],
        },
        "embedding": cfg["embedding"],
        "summarization_model": cfg["summarization_model"],
    }
    return hashlib.sha256(
        json.dumps(contract, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _vendor_types() -> tuple[type[Any], type[Any]]:
    project_root = Path(__file__).resolve().parents[2]
    package_root = project_root / "vendor" / "raptor" / "raptor"
    # The official package __init__ eagerly imports its optional FAISS retriever.
    # Tree construction only needs these two modules, so register a private
    # namespace package and preserve their original relative imports without
    # requiring an unrelated FAISS installation on Windows.
    package_name = "_gm_official_raptor"
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(package_root)]
        package.__package__ = package_name
        sys.modules[package_name] = package
    cluster_module = importlib.import_module(f"{package_name}.cluster_utils")
    structures_module = importlib.import_module(f"{package_name}.tree_structures")
    return cluster_module.RAPTOR_Clustering, structures_module.Node


def _cluster_plan(
    rows: list[dict[str, Any]],
    embeddings: np.ndarray,
    cfg: dict[str, Any],
    *,
    layer_number: int,
) -> list[list[int]]:
    if embeddings.shape[0] != len(rows):
        raise ValueError(
            f"Node/embedding mismatch: {len(rows)} rows versus {embeddings.shape}"
        )
    if embeddings.ndim != 2 or embeddings.shape[1] != 768:
        raise ValueError(f"Unexpected embedding matrix shape: {embeddings.shape}")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding matrix contains non-finite values")

    clustering_type, node_type = _vendor_types()
    seed = int(cfg["raptor"]["random_seed"]) + layer_number
    random.seed(seed)
    np.random.seed(seed)
    tokenizer = tiktoken.get_encoding(str(cfg["raptor"]["tokenizer"]))
    nodes = [
        node_type(
            text=str(row["text"]),
            index=index,
            children=set(),
            embeddings={EMBEDDING_KEY: embeddings[index]},
        )
        for index, row in enumerate(rows)
    ]
    clusters = clustering_type.perform_clustering(
        nodes,
        EMBEDDING_KEY,
        max_length_in_cluster=int(cfg["raptor"]["max_cluster_tokens"]),
        tokenizer=tokenizer,
        reduction_dimension=int(cfg["raptor"]["reduction_dimension"]),
        threshold=float(cfg["raptor"]["soft_membership_threshold"]),
        verbose=False,
    )
    plan = [sorted(int(node.index) for node in cluster) for cluster in clusters]
    if not plan or any(not cluster for cluster in plan):
        raise RuntimeError("RAPTOR clustering produced an empty cluster plan")
    covered = {index for cluster in plan for index in cluster}
    missing = sorted(set(range(len(rows))) - covered)
    if missing:
        raise RuntimeError(f"RAPTOR clustering omitted node indices: {missing[:10]}")
    return plan


def _cluster_context(
    rows: list[dict[str, Any]], cluster: list[int]
) -> tuple[str, list[str]]:
    texts: list[str] = []
    child_ids: list[str] = []
    for index in cluster:
        row = rows[index]
        texts.append(" ".join(str(row["text"]).splitlines()))
        child_ids.append(str(row["node_id"]))
    return "\n\n".join(texts).strip() + "\n\n", child_ids


def _usage_value(response: Any, name: str) -> int | None:
    usage = getattr(response, "usage", None)
    value = getattr(usage, name, None) if usage is not None else None
    return int(value) if value is not None else None


def _summarize_context(
    cfg: dict[str, Any], context: str
) -> tuple[str, dict[str, Any]]:
    key_name = str(cfg["summarization_model"]["api_key_env"])
    if not os.getenv(key_name):
        raise RuntimeError(f"{key_name} is not set in this terminal")

    from openai import OpenAI

    client = OpenAI()
    model_cfg = cfg["summarization_model"]
    response = client.responses.create(
        model=str(model_cfg["model_id"]),
        input=[
            {"role": "system", "content": str(model_cfg["system_prompt"])},
            {
                "role": "user",
                "content": str(model_cfg["user_prompt_template"]).format(
                    context=context
                ),
            },
        ],
        temperature=float(model_cfg["temperature"]),
        max_output_tokens=int(model_cfg["max_output_tokens"]),
        store=bool(model_cfg["store"]),
    )
    summary = str(response.output_text or "").strip()
    if not summary:
        raise RuntimeError("OpenAI returned an empty RAPTOR summary")
    metadata = {
        "response_id": getattr(response, "id", None),
        "input_tokens": _usage_value(response, "input_tokens"),
        "output_tokens": _usage_value(response, "output_tokens"),
    }
    return summary, metadata


def _write_numpy(path: Path, matrix: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, matrix, allow_pickle=False)
    temporary.replace(path)


def _load_local_embedding_model(cfg: dict[str, Any]) -> Any:
    from sentence_transformers import SentenceTransformer

    model_path = Path(cfg["project"]["embedding_model_path"])
    return SentenceTransformer(
        str(model_path),
        device=str(cfg["embedding"]["device"]),
        local_files_only=True,
    )


def _load_completed_layer(layer_dir: Path) -> tuple[list[dict[str, Any]], np.ndarray]:
    rows = read_jsonl(layer_dir / "nodes.jsonl")
    vectors = np.load(layer_dir / "embeddings.npy", allow_pickle=False)
    if vectors.shape != (len(rows), 768):
        raise RuntimeError(f"Invalid completed layer in {layer_dir}: {vectors.shape}")
    return rows, vectors


def _build_pair(
    cfg: dict[str, Any],
    company: str,
    quarter: str,
    *,
    budget: dict[str, int | None],
    embedding_model_holder: dict[str, Any],
) -> dict[str, Any]:
    output_root = Path(cfg["project"]["output_root"])
    leaf_dir = output_root / "02_leaves" / company / quarter
    tree_dir = output_root / "03_trees" / company / quarter
    leaves_path = leaf_dir / "leaves.jsonl"
    leaf_embeddings_path = leaf_dir / "embeddings.npy"
    leaf_manifest_path = leaf_dir / "manifest.json"
    if not all(
        path.is_file()
        for path in (leaves_path, leaf_embeddings_path, leaf_manifest_path)
    ):
        raise FileNotFoundError(f"Stage 03 is incomplete for {company} {quarter}")

    leaf_manifest = json.loads(leaf_manifest_path.read_text(encoding="utf-8"))
    fingerprint = _tree_config_fingerprint(cfg)
    final_manifest_path = tree_dir / "manifest.json"
    if final_manifest_path.is_file():
        existing = json.loads(final_manifest_path.read_text(encoding="utf-8"))
        if (
            existing.get("status") == "TREE_BUILT"
            and existing.get("tree_config_fingerprint") == fingerprint
            and existing.get("leaves_sha256") == sha256_file(leaves_path)
            and existing.get("leaf_embeddings_sha256")
            == sha256_file(leaf_embeddings_path)
        ):
            return {
                "status": "TREE_BUILT",
                "skipped": True,
                "summary_api_calls": 0,
                "manifest": existing,
            }

    leaf_rows = read_jsonl(leaves_path)
    current_rows = [
        {
            "node_id": str(row["leaf_id"]),
            "node_type": "leaf",
            "layer": 0,
            "text": str(row["text"]),
        }
        for row in leaf_rows
    ]
    current_embeddings = np.load(leaf_embeddings_path, allow_pickle=False)
    if current_embeddings.shape != (len(current_rows), 768):
        raise RuntimeError(
            f"Invalid leaf embeddings for {company} {quarter}: "
            f"{current_embeddings.shape}"
        )

    tree_dir.mkdir(parents=True, exist_ok=True)
    layers: list[dict[str, Any]] = [
        {
            "layer": 0,
            "node_type": "leaf",
            "nodes": len(current_rows),
            "nodes_path": str(leaves_path),
            "embeddings_path": str(leaf_embeddings_path),
            "nodes_sha256": sha256_file(leaves_path),
            "embeddings_sha256": sha256_file(leaf_embeddings_path),
        }
    ]
    api_calls_for_pair = 0
    max_layers = int(cfg["raptor"]["max_tree_layers"])
    reduction_dimension = int(cfg["raptor"]["reduction_dimension"])

    for layer_number in range(1, max_layers + 1):
        if len(current_rows) <= reduction_dimension + 1:
            break

        layer_dir = tree_dir / f"layer_{layer_number:02d}"
        layer_manifest_path = layer_dir / "manifest.json"
        source_fingerprint = _canonical_hash(
            {
                "node_ids": [row["node_id"] for row in current_rows],
                "texts": [row["text"] for row in current_rows],
                "embedding_sha256": hashlib.sha256(
                    current_embeddings.tobytes()
                ).hexdigest(),
            }
        )
        if layer_manifest_path.is_file():
            layer_manifest = json.loads(
                layer_manifest_path.read_text(encoding="utf-8")
            )
            if (
                layer_manifest.get("status") == "LAYER_BUILT"
                and layer_manifest.get("source_fingerprint") == source_fingerprint
                and layer_manifest.get("tree_config_fingerprint") == fingerprint
            ):
                current_rows, current_embeddings = _load_completed_layer(layer_dir)
                layers.append(layer_manifest)
                continue

        clusters_path = layer_dir / "clusters.json"
        if clusters_path.is_file():
            cluster_record = json.loads(clusters_path.read_text(encoding="utf-8"))
            if (
                cluster_record.get("source_fingerprint") != source_fingerprint
                or cluster_record.get("tree_config_fingerprint") != fingerprint
            ):
                raise RuntimeError(
                    f"Stale partial cluster plan in {clusters_path}; remove only "
                    "this incomplete layer before retrying"
                )
            clusters = [[int(i) for i in c] for c in cluster_record["clusters"]]
        else:
            clusters = _cluster_plan(
                current_rows,
                current_embeddings,
                cfg,
                layer_number=layer_number,
            )
            write_json(
                clusters_path,
                {
                    "status": "CLUSTERS_PLANNED",
                    "layer": layer_number,
                    "source_fingerprint": source_fingerprint,
                    "tree_config_fingerprint": fingerprint,
                    "clusters": clusters,
                },
            )

        partial_path = layer_dir / "summaries.partial.jsonl"
        partial_rows = read_jsonl(partial_path) if partial_path.is_file() else []
        completed = {int(row["cluster_index"]): row for row in partial_rows}
        for cluster_index, cluster in enumerate(clusters):
            context, child_ids = _cluster_context(current_rows, cluster)
            context_sha = hashlib.sha256(context.encode("utf-8")).hexdigest()
            if cluster_index in completed:
                cached = completed[cluster_index]
                if (
                    cached.get("context_sha256") != context_sha
                    or cached.get("children") != child_ids
                ):
                    raise RuntimeError(
                        f"Stale partial summary at {partial_path}: cluster "
                        f"{cluster_index}"
                    )
                continue

            maximum = budget["maximum"]
            used = int(budget["used"] or 0)
            if maximum is not None and used >= int(maximum):
                return {
                    "status": "PARTIAL",
                    "skipped": False,
                    "summary_api_calls": api_calls_for_pair,
                    "company": company,
                    "quarter": quarter,
                    "layer": layer_number,
                    "completed_clusters": len(completed),
                    "clusters": len(clusters),
                    "partial_path": str(partial_path),
                }

            summary, api_metadata = _summarize_context(cfg, context)
            tokenizer = tiktoken.get_encoding(str(cfg["raptor"]["tokenizer"]))
            record = {
                "cluster_index": cluster_index,
                "children": child_ids,
                "context_sha256": context_sha,
                "summary": summary,
                "summary_tokens": len(tokenizer.encode(summary)),
                "model_id": cfg["summarization_model"]["model_id"],
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                **api_metadata,
            }
            completed[cluster_index] = record
            partial_rows = [completed[index] for index in sorted(completed)]
            write_jsonl(partial_path, partial_rows)
            budget["used"] = used + 1
            api_calls_for_pair += 1
            print(
                f"{company} {quarter} layer {layer_number}: "
                f"summary {cluster_index + 1}/{len(clusters)} OK",
                flush=True,
            )

        ordered = [completed[index] for index in range(len(clusters))]
        summary_texts = [str(row["summary"]) for row in ordered]
        if "model" not in embedding_model_holder:
            embedding_model_holder["model"] = _load_local_embedding_model(cfg)
        vectors = embedding_model_holder["model"].encode(
            summary_texts,
            batch_size=32,
            normalize_embeddings=bool(cfg["embedding"]["normalize_embeddings"]),
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32, copy=False)
        if vectors.shape != (len(summary_texts), 768) or not np.isfinite(vectors).all():
            raise RuntimeError(f"Invalid layer embedding matrix: {vectors.shape}")

        nodes = [
            {
                "node_id": f"S{layer_number:02d}_{index:06d}",
                "node_type": "summary",
                "layer": layer_number,
                "cluster_index": index,
                "children": row["children"],
                "text": row["summary"],
                "token_count": row["summary_tokens"],
            }
            for index, row in enumerate(ordered)
        ]
        nodes_path = layer_dir / "nodes.jsonl"
        embeddings_path = layer_dir / "embeddings.npy"
        write_jsonl(nodes_path, nodes)
        _write_numpy(embeddings_path, vectors)
        layer_manifest = {
            "status": "LAYER_BUILT",
            "layer": layer_number,
            "node_type": "summary",
            "source_nodes": len(current_rows),
            "nodes": len(nodes),
            "source_fingerprint": source_fingerprint,
            "tree_config_fingerprint": fingerprint,
            "nodes_path": str(nodes_path),
            "embeddings_path": str(embeddings_path),
            "nodes_sha256": sha256_file(nodes_path),
            "embeddings_sha256": sha256_file(embeddings_path),
            "summarization_model": cfg["summarization_model"]["model_id"],
        }
        write_json(layer_manifest_path, layer_manifest)
        layers.append(layer_manifest)
        current_rows = nodes
        current_embeddings = vectors

    manifest = {
        "status": "TREE_BUILT",
        "method": "RAPTOR",
        "company": company,
        "quarter": quarter,
        "leaves": len(leaf_rows),
        "summary_layers": len(layers) - 1,
        "summary_nodes": sum(int(layer["nodes"]) for layer in layers[1:]),
        "root_nodes": len(current_rows),
        "layers": layers,
        "leaves_sha256": sha256_file(leaves_path),
        "leaf_embeddings_sha256": sha256_file(leaf_embeddings_path),
        "tree_config_fingerprint": fingerprint,
        "official_repository": cfg["raptor"]["official_repository"],
        "official_commit": cfg["raptor"]["official_commit"],
        "summarization_model": cfg["summarization_model"]["model_id"],
        "original_paper_summarization_model": cfg["summarization_model"][
            "original_paper_model"
        ],
        "model_substitution_reason": cfg["summarization_model"][
            "substitution_reason"
        ],
        "store": bool(cfg["summarization_model"]["store"]),
    }
    write_json(final_manifest_path, manifest)
    return {
        "status": "TREE_BUILT",
        "skipped": False,
        "summary_api_calls": api_calls_for_pair,
        "manifest": manifest,
    }


def build_trees(
    cfg: dict[str, Any],
    *,
    limit: int | None = None,
    max_new_summaries: int | None = None,
) -> dict[str, Any]:
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if max_new_summaries is not None and max_new_summaries < 1:
        raise ValueError("max_new_summaries must be positive")

    gm_root = Path(cfg["project"]["gm_root"])
    hf_root = gm_root / "model_cache" / "huggingface"
    os.environ["HF_HOME"] = str(hf_root)
    os.environ["HF_HUB_CACHE"] = str(hf_root / "hub")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    pairs = selected_pairs(cfg)
    if limit is not None:
        pairs = pairs[:limit]
    budget: dict[str, int | None] = {
        "maximum": max_new_summaries,
        "used": 0,
    }
    embedding_model_holder: dict[str, Any] = {}
    completed = 0
    skipped = 0

    for ordinal, (company, quarter) in enumerate(pairs, start=1):
        result = _build_pair(
            cfg,
            company,
            quarter,
            budget=budget,
            embedding_model_holder=embedding_model_holder,
        )
        if result["status"] == "PARTIAL":
            result.update(
                {
                    "company_quarters_requested": len(pairs),
                    "company_quarters_completed": completed,
                    "company_quarters_skipped": skipped,
                    "new_summary_api_calls": int(budget["used"] or 0),
                }
            )
            return result
        completed += 1
        skipped += int(bool(result["skipped"]))
        manifest = result["manifest"]
        print(
            f"[{ordinal}/{len(pairs)}] {company} {quarter}: TREE_BUILT "
            f"({manifest['leaves']} leaves, {manifest['summary_nodes']} summaries, "
            f"{manifest['summary_layers']} layers)",
            flush=True,
        )

    summary = {
        "status": "TREES_BUILT",
        "company_quarters": len(pairs),
        "completed": completed - skipped,
        "skipped": skipped,
        "new_summary_api_calls": int(budget["used"] or 0),
        "output_root": str(Path(cfg["project"]["output_root"]) / "03_trees"),
    }
    write_json(Path(summary["output_root"]) / "manifest.json", summary)
    return summary
