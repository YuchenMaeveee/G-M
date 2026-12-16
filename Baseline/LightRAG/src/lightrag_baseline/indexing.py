from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lightrag import LightRAG

from .common import filtered_pairs, read_jsonl, write_json
from .provider import configure_provider, reset_usage, usage_snapshot


REQUIRED_INDEX_FILES = (
    "kv_store_full_docs.json",
    "kv_store_text_chunks.json",
    "vdb_entities.json",
    "vdb_relationships.json",
    "vdb_chunks.json",
    "graph_chunk_entity_relation.graphml",
)


def _json_count(path: Path) -> int:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return 0
    if isinstance(value, dict):
        if isinstance(value.get("data"), list):
            return len(value["data"])
        return len(value)
    if isinstance(value, list):
        return len(value)
    return 0


def inspect_index(workspace: Path) -> dict[str, Any]:
    missing = [name for name in REQUIRED_INDEX_FILES if not (workspace / name).exists()]
    counts = {
        name: _json_count(workspace / name)
        for name in REQUIRED_INDEX_FILES
        if name.endswith(".json") and (workspace / name).exists()
    }
    graph_path = workspace / "graph_chunk_entity_relation.graphml"
    graph_bytes = graph_path.stat().st_size if graph_path.exists() else 0
    complete = (
        not missing
        and counts.get("kv_store_full_docs.json", 0) > 0
        and counts.get("kv_store_text_chunks.json", 0) > 0
        and counts.get("vdb_entities.json", 0) > 0
        and counts.get("vdb_relationships.json", 0) > 0
        and counts.get("vdb_chunks.json", 0) > 0
        and graph_bytes > 0
    )
    return {
        "complete": complete,
        "missing_files": missing,
        "row_counts": counts,
        "graph_bytes": graph_bytes,
    }


def _document_text(row: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"[UNIT_ID: {row.get('unit_id')}]",
            f"[AVAILABLE_TIME: {row.get('available_time')}]",
            f"[DOCUMENT_TYPE: {row.get('document_type')}]",
            f"[TITLE: {row.get('title')}]",
            f"[LOCATOR: {row.get('provenance_locator')}]",
            "",
            str(row["text"]),
        ]
    )


def _make_rag(cfg: dict[str, Any], workspace: Path) -> LightRAG:
    method = cfg["lightrag"]
    return LightRAG(
        working_dir=str(workspace),
        kv_storage=str(method["storage"]["kv"]),
        vector_storage=str(method["storage"]["vector"]),
        graph_storage=str(method["storage"]["graph"]),
        chunk_token_size=int(method["chunk_token_size"]),
        chunk_overlap_token_size=int(method["chunk_overlap_token_size"]),
        tiktoken_model_name="gpt-4o-mini",
        entity_extract_max_gleaning=int(method["entity_extract_max_gleaning"]),
        entity_summary_to_max_tokens=int(method["entity_summary_to_max_tokens"]),
        embedding_batch_num=int(cfg["embedding"]["batch_size"]),
        embedding_func_max_async=int(cfg["embedding"]["max_async"]),
        llm_model_name=str(cfg["llm"]["model_id"]),
        llm_model_max_token_size=128000,
        llm_model_max_async=int(cfg["llm"]["max_async"]),
        llm_model_kwargs={},
        enable_llm_cache=True,
        addon_params={"language": str(method["language"])},
    )


def build_indexes(
    cfg: dict[str, Any],
    *,
    company: str | None = None,
    quarter: str | None = None,
    start_index: int = 1,
    limit: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    if start_index < 1:
        raise ValueError("--start-index must be at least 1")
    pairs = filtered_pairs(cfg, company, quarter)
    indexed_pairs = list(enumerate(pairs, start=1))[start_index - 1 :]
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be at least 1")
        indexed_pairs = indexed_pairs[:limit]

    output_root = Path(cfg["project"]["output_root"])
    input_root = output_root / "01_input"
    index_root = output_root / "02_indexes"
    usage_log = output_root / "07_logs" / "api_usage.jsonl"
    records: list[dict[str, Any]] = []
    stopped_on_failure = False

    for position, (pair_company, pair_quarter) in indexed_pairs:
        workspace = index_root / pair_company / pair_quarter
        before = inspect_index(workspace)
        base = {
            "position": position,
            "company": pair_company,
            "quarter": pair_quarter,
            "workspace": str(workspace),
        }
        if before["complete"]:
            record = {**base, "status": "SKIPPED_COMPLETE", "inspection": before}
            records.append(record)
            print(f"[{position}/40] {pair_company} {pair_quarter}: SKIPPED_COMPLETE")
            continue
        if dry_run:
            record = {**base, "status": "WOULD_RUN", "inspection": before}
            records.append(record)
            print(f"[{position}/40] {pair_company} {pair_quarter}: WOULD_RUN")
            continue

        documents_path = input_root / pair_company / pair_quarter / "documents.jsonl"
        if not documents_path.exists():
            raise FileNotFoundError(f"Run 01_prepare_inputs.py first: {documents_path}")
        documents = read_jsonl(documents_path)
        workspace.mkdir(parents=True, exist_ok=True)
        configure_provider(
            cfg,
            phase="indexing",
            company=pair_company,
            quarter=pair_quarter,
            usage_log_path=usage_log,
            max_output_tokens=int(cfg["llm"]["indexing_max_output_tokens"]),
        )
        reset_usage()
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.perf_counter()
        try:
            rag = _make_rag(cfg, workspace)
            rag.insert([_document_text(row) for row in documents])
            after = inspect_index(workspace)
            status = "COMPLETED" if after["complete"] else "INCOMPLETE"
            error = None
        except Exception as exc:  # preserve partial official cache for safe resume
            after = inspect_index(workspace)
            status = "FAILED"
            error = f"{type(exc).__name__}: {exc}"
        usage = usage_snapshot()
        elapsed = time.perf_counter() - started
        record = {
            **base,
            "status": status,
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": round(elapsed, 3),
            "documents": len(documents),
            "inspection": after,
            "token_usage": usage,
            "error": error,
        }
        records.append(record)
        print(
            f"[{position}/40] {pair_company} {pair_quarter}: {status} "
            f"tokens={usage['total_tokens']:,} cost=${usage['estimated_cost_usd']:.4f}"
        )
        if status != "COMPLETED":
            stopped_on_failure = True
            break

    result = {
        "status": "DRY_RUN" if dry_run else ("FAILED" if stopped_on_failure else "COMPLETED"),
        "model_id": cfg["llm"]["model_id"],
        "embedding_model_id": cfg["embedding"]["model_id"],
        "query_mode": cfg["lightrag"]["query_mode"],
        "start_index": start_index,
        "selected": len(indexed_pairs),
        "completed": sum(row["status"] == "COMPLETED" for row in records),
        "skipped_complete": sum(row["status"] == "SKIPPED_COMPLETE" for row in records),
        "failed": sum(row["status"] in {"FAILED", "INCOMPLETE"} for row in records),
        "records": records,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(output_root / "07_logs" / "02_index_build_status.json", result)
    return result
