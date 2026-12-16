from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet
import yaml

from .common import selected_pairs, write_json
from .index_build import inspect_token_usage


EMBEDDING_SOURCES = {
    "entity_description": "entities.parquet",
    "community_full_content": "community_reports.parquet",
    "text_unit_text": "text_units.parquet",
}


def inspect_vector_tables(workspace: Path) -> dict[str, Any]:
    output = workspace / "output"
    expected: dict[str, int] = {}
    for name, parquet_name in EMBEDDING_SOURCES.items():
        path = output / parquet_name
        expected[name] = (
            parquet.ParquetFile(path).metadata.num_rows if path.exists() else 0
        )

    actual: dict[str, int] = {}
    database = output / "lancedb"
    if database.exists():
        import lancedb

        db = lancedb.connect(str(database))
        table_names = set(db.table_names())
        for name in EMBEDDING_SOURCES:
            actual[name] = db.open_table(name).count_rows() if name in table_names else 0
    else:
        actual = {name: 0 for name in EMBEDDING_SOURCES}

    issues = [
        f"{name}: expected {expected[name]} rows, found {actual.get(name, 0)}"
        for name in EMBEDDING_SOURCES
        if expected[name] <= 0 or actual.get(name, 0) != expected[name]
    ]
    return {
        "ready": not issues,
        "expected_rows": expected,
        "actual_rows": actual,
        "issues": issues,
    }


def _fixed_settings(settings: dict[str, Any], vector_size: int) -> dict[str, Any]:
    fixed = copy.deepcopy(settings)
    vector_store = fixed.setdefault("vector_store", {})
    schemas = vector_store.setdefault("index_schema", {})
    for name in EMBEDDING_SOURCES:
        schema = schemas.setdefault(name, {})
        schema["index_name"] = name
        schema["vector_size"] = vector_size
    embed_text = fixed.setdefault("embed_text", {})
    embed_text["names"] = list(EMBEDDING_SOURCES)
    return fixed


def _usage_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "cache_files",
        "files_with_usage",
        "requests",
        "embedding_input_tokens",
        "total_tokens",
    )
    delta = {
        field: int(after.get(field, 0) or 0) - int(before.get(field, 0) or 0)
        for field in fields
    }
    delta["estimated_cost_usd"] = round(
        float(after.get("estimated_cost_usd", 0) or 0)
        - float(before.get("estimated_cost_usd", 0) or 0),
        6,
    )
    return delta


def repair_vector_indexes(
    cfg: dict[str, Any],
    *,
    start_index: int = 1,
    limit: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    pairs = selected_pairs(cfg)
    if start_index < 1 or start_index > len(pairs):
        raise ValueError(f"--start-index must be between 1 and {len(pairs)}")
    selected = pairs[start_index - 1 :]
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be at least 1")
        selected = selected[:limit]

    index_root = Path(cfg["project"]["index_root"])
    vector_size = int(cfg["embedding"]["vector_size"])
    records: list[dict[str, Any]] = []
    executable = Path(sys.executable).parent / "graphrag.exe"

    if not dry_run and not os.getenv(str(cfg["embedding"]["api_key_env"])):
        raise RuntimeError(
            f"{cfg['embedding']['api_key_env']} is missing in this terminal"
        )

    for offset, (company, quarter) in enumerate(selected, start=start_index):
        workspace = index_root / company / quarter
        settings_path = workspace / "settings.yaml"
        stats_path = workspace / "output" / "stats.json"
        settings = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
        fixed = _fixed_settings(settings, vector_size)
        before = inspect_vector_tables(workspace)
        record: dict[str, Any] = {
            "position": offset,
            "company": company,
            "quarter": quarter,
            "workspace": str(workspace),
            "before": before,
        }
        if dry_run:
            record["status"] = "READY" if before["ready"] else "WOULD_REPAIR"
            records.append(record)
            continue

        original_stats = (
            json.loads(stats_path.read_text(encoding="utf-8"))
            if stats_path.exists()
            else {}
        )
        usage_before = inspect_token_usage(workspace)
        temporary = copy.deepcopy(fixed)
        temporary["workflows"] = ["generate_text_embeddings"]
        settings_path.write_text(
            yaml.safe_dump(temporary, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        command = [
            str(executable),
            "index",
            "--root",
            str(workspace),
            "--method",
            "standard",
            "--verbose",
            "--cache",
        ]
        try:
            result = subprocess.run(command, check=False)
            if result.returncode != 0:
                raise RuntimeError(
                    f"Embedding repair exited with code {result.returncode}"
                )
            repair_stats = (
                json.loads(stats_path.read_text(encoding="utf-8"))
                if stats_path.exists()
                else {}
            )
            merged_stats = dict(original_stats)
            merged_workflows = dict(original_stats.get("workflows", {}))
            merged_workflows.update(repair_stats.get("workflows", {}))
            merged_stats["workflows"] = merged_workflows
            merged_stats["total_runtime"] = float(
                original_stats.get("total_runtime", 0) or 0
            ) + float(repair_stats.get("total_runtime", 0) or 0)
            write_json(stats_path, merged_stats)
        except Exception:
            if original_stats:
                write_json(stats_path, original_stats)
            raise
        finally:
            fixed.pop("workflows", None)
            settings_path.write_text(
                yaml.safe_dump(fixed, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )

        after = inspect_vector_tables(workspace)
        usage_after = inspect_token_usage(workspace)
        record.update(
            {
                "status": "REPAIRED" if after["ready"] else "INCOMPLETE",
                "after": after,
                "new_api_usage": _usage_delta(usage_before, usage_after),
            }
        )
        records.append(record)
        print(
            f"[{offset}/40] {company} {quarter}: {record['status']} "
            f"new_embedding_tokens={record['new_api_usage']['embedding_input_tokens']:,} "
            f"new_cost=${record['new_api_usage']['estimated_cost_usd']:.6f}",
            flush=True,
        )
        if not after["ready"]:
            break

    result = {
        "status": "DRY_RUN" if dry_run else (
            "COMPLETED" if all(row["status"] == "REPAIRED" for row in records)
            else "INCOMPLETE"
        ),
        "start_index": start_index,
        "selected": len(selected),
        "processed": len(records),
        "records": records,
    }
    status_path = Path(cfg["project"]["output_root"]) / "02_indexes" / "vector_repair_status.json"
    write_json(status_path, result)
    return result
