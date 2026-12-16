from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lightrag import QueryParam

from .common import (
    append_jsonl,
    make_sample_id,
    normalize_answer_format,
    question_path,
    read_jsonl,
    selected_pairs,
    write_json,
    write_jsonl,
)
from .indexing import _make_rag, inspect_index
from .provider import configure_provider, reset_usage, usage_snapshot


def _usage_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "llm_calls",
        "embedding_calls",
        "llm_input_tokens",
        "cached_input_tokens",
        "llm_output_tokens",
        "embedding_input_tokens",
        "total_tokens",
        "estimated_cost_usd",
    )
    result = {key: after.get(key, 0) - before.get(key, 0) for key in keys}
    result["estimated_cost_usd"] = round(result["estimated_cost_usd"], 8)
    return result


def _load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {row["sample_id"]: row for row in read_jsonl(path)}


def _all_questions(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for company, quarter in selected_pairs(cfg):
        questions = read_jsonl(question_path(cfg, company, quarter))
        for question in questions:
            answer_format, repaired = normalize_answer_format(question)
            rows.append(
                {
                    "sample_id": make_sample_id(company, quarter, question["question"]),
                    "company": company,
                    "source_quarter": quarter,
                    "question_id": question.get("id"),
                    "question": question["question"],
                    "category": question.get("category"),
                    "answer_format": answer_format,
                    "answer_format_repaired": repaired,
                    "unit": question.get("unit"),
                    "answer_source_quarter": question.get("answer_source_quarter"),
                }
            )
    return rows


def retrieve_hybrid_contexts(
    cfg: dict[str, Any],
    *,
    limit: int | None = None,
    dry_run: bool = False,
    retry_failures: bool = False,
) -> dict[str, Any]:
    output_root = Path(cfg["project"]["output_root"])
    checkpoint_path = output_root / "03_retrieval" / "hybrid_checkpoint.jsonl"
    contexts_path = output_root / "03_retrieval" / "hybrid_contexts.jsonl"
    usage_log = output_root / "07_logs" / "api_usage.jsonl"
    questions = _all_questions(cfg)
    question_positions = {
        row["sample_id"]: position for position, row in enumerate(questions, start=1)
    }
    expected = int(cfg["experiment"]["expected_total_questions"])
    if len(questions) != expected:
        raise ValueError(f"Expected {expected} questions, found {len(questions)}")

    incomplete_indexes = []
    for company, quarter in selected_pairs(cfg):
        inspection = inspect_index(output_root / "02_indexes" / company / quarter)
        if not inspection["complete"]:
            incomplete_indexes.append({"company": company, "quarter": quarter, **inspection})
    if incomplete_indexes:
        raise RuntimeError(
            f"LightRAG indexes are incomplete ({len(incomplete_indexes)}/40); "
            "finish step 02 before retrieval"
        )

    existing = _load_checkpoint(checkpoint_path)
    candidates = []
    for row in questions:
        previous = existing.get(row["sample_id"])
        if previous is None or (retry_failures and previous.get("status") == "ERROR"):
            candidates.append(row)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be at least 1")
        candidates = candidates[:limit]

    if dry_run:
        return {
            "status": "DRY_RUN",
            "baseline": "LightRAG",
            "retrieval_method": "LightRAG_hybrid",
            "queries": len(questions),
            "already_completed": sum(
                row.get("status") == "OK" for row in existing.values()
            ),
            "selected_new_queries": len(candidates),
            "indexes_ready": 40,
            "api_calls": 0,
        }

    reset_usage()
    current_pair: tuple[str, str] | None = None
    rag = None
    processed = 0
    stopped_on_error = False
    query_cfg = cfg["lightrag"]
    for row in candidates:
        pair = (row["company"], row["source_quarter"])
        if pair != current_pair:
            configure_provider(
                cfg,
                phase="retrieval",
                company=pair[0],
                quarter=pair[1],
                usage_log_path=usage_log,
                max_output_tokens=512,
            )
            rag = _make_rag(cfg, output_root / "02_indexes" / pair[0] / pair[1])
            current_pair = pair

        before = usage_snapshot()
        try:
            context = rag.query(
                row["question"],
                param=QueryParam(
                    mode=str(query_cfg["query_mode"]),
                    only_need_context=True,
                    top_k=int(query_cfg["top_k"]),
                    max_token_for_text_unit=int(query_cfg["max_token_for_text_unit"]),
                    max_token_for_global_context=int(
                        query_cfg["max_token_for_global_context"]
                    ),
                    max_token_for_local_context=int(
                        query_cfg["max_token_for_local_context"]
                    ),
                ),
            )
            status = "OK" if str(context).strip() else "EMPTY_CONTEXT"
            error = None
        except Exception as exc:
            context = ""
            status = "ERROR"
            error = f"{type(exc).__name__}: {exc}"
        after = usage_snapshot()
        record = {
            **row,
            "status": status,
            "retrieval_method": "LightRAG_hybrid",
            "model_id": cfg["llm"]["model_id"],
            "embedding_model_id": cfg["embedding"]["model_id"],
            "context": context,
            "usage": _usage_delta(before, after),
            "error": error,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        append_jsonl(checkpoint_path, record)
        existing[row["sample_id"]] = record
        processed += 1
        absolute = question_positions[row["sample_id"]]
        print(
            f"[{absolute}/{len(questions)}] {row['company']} {row['source_quarter']} "
            f"{row['question_id']} {status} tokens={record['usage']['total_tokens']:,} "
            f"cost=${record['usage']['estimated_cost_usd']:.4f}"
        )
        if status == "ERROR":
            stopped_on_error = True
            break

    ordered = [existing[row["sample_id"]] for row in questions if row["sample_id"] in existing]
    write_jsonl(contexts_path, ordered)
    ok = sum(row.get("status") == "OK" for row in ordered)
    result = {
        "status": "FAILED" if stopped_on_error else ("COMPLETED" if ok == expected else "PARTIAL"),
        "baseline": "LightRAG",
        "retrieval_method": "LightRAG_hybrid",
        "model_id": cfg["llm"]["model_id"],
        "embedding_model_id": cfg["embedding"]["model_id"],
        "queries": expected,
        "completed": ok,
        "remaining": expected - ok,
        "processed_this_run": processed,
        "usage": usage_snapshot(),
        "checkpoint_path": str(checkpoint_path),
        "contexts_path": str(contexts_path),
    }
    write_json(output_root / "03_retrieval" / "manifest.json", result)
    return result
