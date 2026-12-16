from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
from graphrag.config.embeddings import entity_description_embedding
from graphrag.config.load_config import load_config as load_graphrag_config
from graphrag.query.factory import get_local_search_engine
from graphrag.query.indexer_adapters import (
    read_indexer_communities,
    read_indexer_covariates,
    read_indexer_entities,
    read_indexer_relationships,
    read_indexer_reports,
    read_indexer_text_units,
)
from graphrag.utils.api import get_embedding_store

from .common import (
    forbidden_keys,
    make_sample_id,
    normalize_answer_format,
    question_path,
    read_jsonl,
    selected_pairs,
    write_json,
    write_jsonl,
)
from .global_query import (
    _append_jsonl,
    _context_summary,
    _json_safe,
    _query_text,
    parse_global_response,
)
from .vector_repair import inspect_vector_tables


RETRIEVAL_METHOD = "GraphRAGMS_local"


def load_local_query_manifest(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    input_root = Path(cfg["project"]["input_manifest_root"])
    index_root = Path(cfg["project"]["index_root"])
    expected_per_pair = int(cfg["experiment"]["expected_questions_per_company_quarter"])
    for company, quarter in selected_pairs(cfg):
        path = question_path(cfg, company, quarter)
        questions = read_jsonl(path)
        if len(questions) != expected_per_pair:
            raise ValueError(f"Expected {expected_per_pair} questions in {path}, got {len(questions)}")
        input_manifest_path = input_root / company / quarter / "manifest.json"
        input_manifest = json.loads(input_manifest_path.read_text(encoding="utf-8"))
        for question in questions:
            blocked = forbidden_keys(question)
            if blocked:
                raise ValueError(f"Forbidden pre-prediction keys in {path}: {blocked}")
            answer_format, repaired = normalize_answer_format(question)
            row = {
                "sample_id": make_sample_id(company, quarter, question["question"]),
                "company": company,
                "source_quarter": quarter,
                "question_id": question.get("id"),
                "question": question["question"],
                "category": question.get("category"),
                "answer_format": answer_format,
                "answer_format_repaired": repaired,
                "unit": question.get("unit", ""),
                "information_cutoff": input_manifest.get("graph_as_of"),
                "retrieval_method": RETRIEVAL_METHOD,
                "prompt_version": cfg["local_query"]["prompt_version"],
                "workspace": str(index_root / company / quarter),
            }
            row["query_text"] = _query_text(row)
            rows.append(row)
    expected = int(cfg["experiment"]["expected_total_questions"])
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} total questions, got {len(rows)}")
    ids = [row["sample_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Local query sample_id values are not unique")
    return rows


def inspect_local_indexes(
    cfg: dict[str, Any],
    pairs: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    required = {
        "entities.parquet",
        "communities.parquet",
        "community_reports.parquet",
        "text_units.parquet",
        "relationships.parquet",
    }
    failures: list[dict[str, Any]] = []
    index_root = Path(cfg["project"]["index_root"])
    pairs_to_check = pairs if pairs is not None else selected_pairs(cfg)
    for company, quarter in pairs_to_check:
        workspace = index_root / company / quarter
        output = workspace / "output"
        missing = sorted(name for name in required if not (output / name).exists())
        vectors = inspect_vector_tables(workspace)
        if missing or not vectors["ready"] or not (workspace / "settings.yaml").exists():
            failures.append(
                {
                    "company": company,
                    "quarter": quarter,
                    "missing": missing,
                    "vector_tables": vectors,
                    "settings_exists": (workspace / "settings.yaml").exists(),
                }
            )
    return {
        "checked": len(pairs_to_check),
        "ready": len(pairs_to_check) - len(failures),
        "failures": failures,
    }


def _make_local_engine(cfg: dict[str, Any], workspace: Path):
    graph_config = load_graphrag_config(root_dir=workspace)
    output = workspace / "output"
    entities_df = pd.read_parquet(output / "entities.parquet")
    communities_df = pd.read_parquet(output / "communities.parquet")
    reports_df = pd.read_parquet(output / "community_reports.parquet")
    text_units_df = pd.read_parquet(output / "text_units.parquet")
    relationships_df = pd.read_parquet(output / "relationships.parquet")
    covariates_path = output / "covariates.parquet"
    covariates = (
        read_indexer_covariates(pd.read_parquet(covariates_path))
        if covariates_path.exists()
        else []
    )
    level = int(cfg["local_query"]["community_level"])
    description_store = get_embedding_store(
        config=graph_config.vector_store,
        embedding_name=entity_description_embedding,
    )
    prompt_path = Path(cfg["_config_path"]).parent / str(cfg["local_query"]["system_prompt"])
    engine = get_local_search_engine(
        config=graph_config,
        reports=read_indexer_reports(reports_df, communities_df, level),
        text_units=read_indexer_text_units(text_units_df),
        entities=read_indexer_entities(entities_df, communities_df, level),
        relationships=read_indexer_relationships(relationships_df),
        covariates={"claims": covariates},
        response_type=str(cfg["local_query"]["response_type"]),
        description_embedding_store=description_store,
        system_prompt=prompt_path.read_text(encoding="utf-8"),
    )
    local_cfg = cfg["local_query"]
    engine.model_params["max_completion_tokens"] = int(
        cfg["answer_model"]["max_output_tokens"]
    )
    engine.context_builder_params.update(
        {
            "text_unit_prop": float(local_cfg["text_unit_prop"]),
            "community_prop": float(local_cfg["community_prop"]),
            "conversation_history_max_turns": int(
                local_cfg["conversation_history_max_turns"]
            ),
            "top_k_mapped_entities": int(local_cfg["top_k_entities"]),
            "top_k_relationships": int(local_cfg["top_k_relationships"]),
            "max_context_tokens": int(local_cfg["max_context_tokens"]),
        }
    )
    return engine


def _usage(result: Any, query_text: str, tokenizer: Any, cfg: dict[str, Any]) -> dict[str, Any]:
    query_tokens = len(tokenizer.encode(query_text))
    chat_input = int(result.prompt_tokens) + query_tokens
    chat_output = int(result.output_tokens)
    embedding_input = query_tokens
    prices = cfg["local_query"]["pricing_per_million_tokens"]
    cost = (
        chat_input / 1_000_000 * float(prices["chat_input"])
        + chat_output / 1_000_000 * float(prices["chat_output"])
        + embedding_input / 1_000_000 * float(prices["embedding_input"])
    )
    return {
        "model_id": cfg["answer_model"]["model_id"],
        "embedding_model_id": cfg["embedding"]["model_id"],
        "llm_calls": int(result.llm_calls),
        "embedding_calls": 1,
        "chat_input_tokens": chat_input,
        "chat_output_tokens": chat_output,
        "embedding_input_tokens": embedding_input,
        "total_tokens": chat_input + chat_output + embedding_input,
        "estimated_cost_usd": round(cost, 6),
        "llm_calls_categories": _json_safe(result.llm_calls_categories or {}),
        "chat_input_tokens_categories": _json_safe(
            result.prompt_tokens_categories or {}
        ),
        "chat_output_tokens_categories": _json_safe(
            result.output_tokens_categories or {}
        ),
        "counting_method": "GraphRAG tokenizer estimate plus one query embedding",
    }


def aggregate_local_usage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    usages = [row.get("usage") or {} for row in rows if row.get("status") == "OK"]
    return {
        "queries": len(usages),
        "llm_calls": sum(int(row.get("llm_calls", 0)) for row in usages),
        "embedding_calls": sum(int(row.get("embedding_calls", 0)) for row in usages),
        "chat_input_tokens": sum(int(row.get("chat_input_tokens", 0)) for row in usages),
        "chat_output_tokens": sum(int(row.get("chat_output_tokens", 0)) for row in usages),
        "embedding_input_tokens": sum(
            int(row.get("embedding_input_tokens", 0)) for row in usages
        ),
        "total_tokens": sum(int(row.get("total_tokens", 0)) for row in usages),
        "estimated_cost_usd": round(
            sum(float(row.get("estimated_cost_usd", 0)) for row in usages), 6
        ),
    }


async def _run_pending(
    cfg: dict[str, Any],
    pending: list[dict[str, Any]],
    checkpoint_path: Path,
    existing_rows: list[dict[str, Any]],
) -> None:
    engine = None
    active_workspace: Path | None = None
    expected = int(cfg["experiment"]["expected_total_questions"])
    for row in pending:
        workspace = Path(row["workspace"])
        if workspace != active_workspace:
            engine = _make_local_engine(cfg, workspace)
            active_workspace = workspace
        assert engine is not None
        started = time.perf_counter()
        result = await engine.search(query=row["query_text"])
        response = str(result.response or "").strip()
        context_text = str(result.context_text or "").strip()
        if context_text:
            parsed, parse_status = parse_global_response(
                response, row["answer_format"], str(row.get("unit") or "")
            )
        else:
            parsed, parse_status = None, "EMPTY_CONTEXT"
        usage = _usage(result, row["query_text"], engine.tokenizer, cfg)
        record = {
            **{key: value for key, value in row.items() if key != "query_text"},
            "status": "OK",
            "query_text": row["query_text"],
            "query_method": "local",
            "community_level": int(cfg["local_query"]["community_level"]),
            "model_id": cfg["answer_model"]["model_id"],
            "embedding_model_id": cfg["embedding"]["model_id"],
            "response": response,
            "parse_status": parse_status,
            "parsed": parsed,
            "usage": usage,
            "completion_time_seconds": round(time.perf_counter() - started, 6),
            "context_records": _context_summary(result.context_data),
            "context_text": _json_safe(context_text),
        }
        _append_jsonl(checkpoint_path, record)
        existing_rows.append(record)
        completed = len({item["sample_id"] for item in existing_rows if item.get("status") == "OK"})
        cumulative = aggregate_local_usage(existing_rows)
        print(
            f"[{completed}/{expected}] {row['company']} {row['source_quarter']} "
            f"{row['question_id']} {parse_status}",
            flush=True,
        )
        print(
            "    used tokens: "
            f"chat_input={usage['chat_input_tokens']:,}, "
            f"chat_output={usage['chat_output_tokens']:,}, "
            f"embedding={usage['embedding_input_tokens']:,}, "
            f"total={usage['total_tokens']:,}; cost=${usage['estimated_cost_usd']:.4f}",
            flush=True,
        )
        print(
            f"    cumulative: total={cumulative['total_tokens']:,}; "
            f"cost=${cumulative['estimated_cost_usd']:.4f}",
            flush=True,
        )


def materialize_local_predictions(cfg: dict[str, Any]) -> dict[str, Any]:
    root = Path(cfg["project"]["output_root"])
    checkpoint_path = root / "03_retrieval" / "local_search_checkpoint.jsonl"
    manifest = load_local_query_manifest(cfg)
    checkpoint_rows = read_jsonl(checkpoint_path) if checkpoint_path.exists() else []
    locally_reparsed = 0
    for row in checkpoint_rows:
        if row.get("status") != "OK" or row.get("parse_status") in {
            "OK",
            "REPAIRED_JSON",
        }:
            continue
        parsed, parse_status = parse_global_response(
            str(row.get("response") or ""),
            str(row.get("answer_format") or ""),
            str(row.get("unit") or ""),
        )
        if parsed is not None and parse_status in {"OK", "REPAIRED_JSON"}:
            row["parsed"] = parsed
            row["parse_status"] = parse_status
            locally_reparsed += 1
    if locally_reparsed:
        write_jsonl(checkpoint_path, checkpoint_rows)
    by_id = {
        str(row["sample_id"]): row
        for row in checkpoint_rows
        if row.get("status") == "OK"
    }
    ordered = [by_id[row["sample_id"]] for row in manifest if row["sample_id"] in by_id]
    raw_rows = [
        {
            "sample_id": row["sample_id"],
            "company": row["company"],
            "source_quarter": row["source_quarter"],
            "question_id": row.get("question_id"),
            "prompt_version": row["prompt_version"],
            "retrieval_method": row["retrieval_method"],
            "query_method": row["query_method"],
            "model_id": row["model_id"],
            "embedding_model_id": row["embedding_model_id"],
            "usage": row["usage"],
            "response": row["response"],
        }
        for row in ordered
    ]
    parsed_rows = [
        {
            "sample_id": row["sample_id"],
            "company": row["company"],
            "source_quarter": row["source_quarter"],
            "question_id": row.get("question_id"),
            "prompt_version": row["prompt_version"],
            "retrieval_method": row["retrieval_method"],
            "parse_status": row["parse_status"],
            **(row.get("parsed") or {}),
        }
        for row in ordered
    ]
    prediction_dir = root / "05_predictions"
    write_jsonl(prediction_dir / "local_raw_generations.jsonl", raw_rows)
    write_jsonl(prediction_dir / "local_parsed_predictions.jsonl", parsed_rows)
    expected = int(cfg["experiment"]["expected_total_questions"])
    parse_failures = sum(
        row["parse_status"] not in {"OK", "REPAIRED_JSON"} for row in parsed_rows
    )
    result = {
        "status": "COMPLETED" if len(parsed_rows) == expected else "PARTIAL",
        "baseline": "GraphRAGMSLocal",
        "retrieval_method": RETRIEVAL_METHOD,
        "execution_mode": "GraphRAG_local",
        "model_id": cfg["answer_model"]["model_id"],
        "embedding_model_id": cfg["embedding"]["model_id"],
        "queries": expected,
        "predictions": len(parsed_rows),
        "remaining": expected - len(parsed_rows),
        "parse_failures": parse_failures,
        "locally_reparsed": locally_reparsed,
        "usage": aggregate_local_usage(ordered),
        "checkpoint_path": str(checkpoint_path),
    }
    write_json(prediction_dir / "local_prediction_manifest.json", result)
    return result


def run_local_queries(
    cfg: dict[str, Any],
    *,
    limit: int | None = None,
    start_index: int = 1,
    dry_run: bool = False,
    retry_parse_failures: bool = False,
    retry_empty_context: bool = False,
    force_retry: bool = False,
) -> dict[str, Any]:
    if limit is not None and limit < 1:
        raise ValueError("--limit must be at least 1")
    if force_retry and limit is None:
        raise ValueError("--force-retry requires --limit to bound API calls")
    manifest = load_local_query_manifest(cfg)
    expected = len(manifest)
    if start_index < 1 or start_index > expected:
        raise ValueError(f"--start-index must be between 1 and {expected}")
    root = Path(cfg["project"]["output_root"])
    query_path = root / "04_prompts" / "local_search_queries.jsonl"
    write_jsonl(query_path, manifest)
    checkpoint_path = root / "03_retrieval" / "local_search_checkpoint.jsonl"
    existing_rows = read_jsonl(checkpoint_path) if checkpoint_path.exists() else []
    failures = [
        row
        for row in existing_rows
        if row.get("status") == "OK"
        and row.get("parse_status") not in {"OK", "REPAIRED_JSON"}
    ]
    empty_context = [
        row
        for row in existing_rows
        if row.get("status") == "OK" and not str(row.get("context_text") or "").strip()
    ]
    retry_rows: list[dict[str, Any]] = []
    if retry_parse_failures:
        retry_rows.extend(failures)
    if retry_empty_context:
        retry_rows.extend(empty_context)
    if force_retry:
        force_ids = {
            str(row["sample_id"])
            for row in manifest[start_index - 1 : start_index - 1 + int(limit)]
        }
        retry_rows.extend(
            row for row in existing_rows if str(row.get("sample_id")) in force_ids
        )
    retry_by_id = {str(row["sample_id"]): row for row in retry_rows}
    retry_ids = set(retry_by_id)
    existing_ids = [str(row.get("sample_id")) for row in existing_rows]
    if len(set(existing_ids)) != len(existing_ids):
        raise ValueError("Local checkpoint contains duplicate sample_id values")
    retained_rows = [
        row for row in existing_rows if str(row.get("sample_id")) not in retry_ids
    ]
    completed_ids = {
        str(row["sample_id"]) for row in retained_rows if row.get("status") == "OK"
    }
    candidates = manifest[start_index - 1 :]
    pending = (
        [row for row in candidates if row["sample_id"] in retry_ids]
        if retry_parse_failures or retry_empty_context or force_retry
        else [row for row in candidates if row["sample_id"] not in completed_ids]
    )
    if limit is not None:
        pending = pending[:limit]

    pairs_to_check: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for row in pending:
        pair = (str(row["company"]), str(row["source_quarter"]))
        if pair not in seen_pairs:
            pairs_to_check.append(pair)
            seen_pairs.add(pair)
    readiness = inspect_local_indexes(cfg, pairs_to_check)
    write_json(root / "00_local_readiness.json", readiness)
    if readiness["failures"]:
        raise RuntimeError("One or more selected GraphRAG indexes are not ready for Local Search")

    if retry_rows and not dry_run:
        history_path = root / "03_retrieval" / "local_retry_history.jsonl"
        for row in retry_by_id.values():
            _append_jsonl(history_path, row)
        existing_rows = retained_rows
        write_jsonl(checkpoint_path, existing_rows)
    elif retry_rows:
        existing_rows = retained_rows

    if dry_run:
        first = pending[0] if pending else None
        previous = os.environ.get(str(cfg["answer_model"]["api_key_env"]))
        os.environ[str(cfg["answer_model"]["api_key_env"])] = (
            previous or "offline-engine-validation-only"
        )
        try:
            engine = _make_local_engine(cfg, Path(first["workspace"])) if first else None
            engine_validation = (
                {
                    "engine": type(engine).__name__,
                    "max_context_tokens": engine.context_builder_params["max_context_tokens"],
                    "top_k_entities": engine.context_builder_params["top_k_mapped_entities"],
                    "top_k_relationships": engine.context_builder_params["top_k_relationships"],
                }
                if engine
                else None
            )
        finally:
            if previous is None:
                os.environ.pop(str(cfg["answer_model"]["api_key_env"]), None)
            else:
                os.environ[str(cfg["answer_model"]["api_key_env"])] = previous
        return {
            "status": "DRY_RUN",
            "baseline": "GraphRAGMSLocal",
            "queries": expected,
            "already_completed": len(completed_ids),
            "selected_pending": len(pending),
            "parse_failures_available_for_retry": len(failures),
            "empty_context_available_for_retry": len(empty_context),
            "force_retry": force_retry,
            "indexes": readiness,
            "first_pending": (
                {
                    key: first[key]
                    for key in ("sample_id", "company", "source_quarter", "question_id", "workspace")
                }
                if first
                else None
            ),
            "engine_validation": engine_validation,
            "query_manifest_path": str(query_path),
            "checkpoint_path": str(checkpoint_path),
            "api_calls": 0,
        }

    api_key_env = str(cfg["answer_model"]["api_key_env"])
    if pending and not os.getenv(api_key_env):
        raise RuntimeError(f"{api_key_env} is missing in this terminal")
    if pending:
        asyncio.run(_run_pending(cfg, pending, checkpoint_path, existing_rows))
    checkpoint_rows = read_jsonl(checkpoint_path) if checkpoint_path.exists() else []
    completed_ids = {
        str(row["sample_id"]) for row in checkpoint_rows if row.get("status") == "OK"
    }
    result = {
        "status": "COMPLETED" if len(completed_ids) == expected else "PARTIAL",
        "baseline": "GraphRAGMSLocal",
        "retrieval_method": RETRIEVAL_METHOD,
        "query_method": "local",
        "model_id": cfg["answer_model"]["model_id"],
        "embedding_model_id": cfg["embedding"]["model_id"],
        "queries": expected,
        "completed": len(completed_ids),
        "remaining": expected - len(completed_ids),
        "parse_failures": sum(
            row.get("parse_status") not in {"OK", "REPAIRED_JSON"}
            for row in checkpoint_rows
            if row.get("status") == "OK"
        ),
        "usage": aggregate_local_usage(checkpoint_rows),
        "checkpoint_path": str(checkpoint_path),
    }
    write_json(root / "03_retrieval" / "local_query_manifest.json", result)
    return result
