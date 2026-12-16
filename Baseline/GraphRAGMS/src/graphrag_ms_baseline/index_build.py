from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .common import selected_pairs, write_json


STANDARD_WORKFLOWS = {
    "load_input_documents",
    "create_base_text_units",
    "create_final_documents",
    "extract_graph",
    "finalize_graph",
    "extract_covariates",
    "create_communities",
    "create_final_text_units",
    "create_community_reports",
    "generate_text_embeddings",
}

REQUIRED_OUTPUTS = {
    "documents.parquet",
    "text_units.parquet",
    "entities.parquet",
    "relationships.parquet",
    "communities.parquet",
    "community_reports.parquet",
    "stats.json",
}

GPT4O_MINI_INPUT_PER_MILLION = 0.15
GPT4O_MINI_CACHED_INPUT_PER_MILLION = 0.075
GPT4O_MINI_OUTPUT_PER_MILLION = 0.60
EMBEDDING_3_SMALL_INPUT_PER_MILLION = 0.02


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def inspect_token_usage(workspace: Path) -> dict[str, Any]:
    """Aggregate successful API usage recorded in a GraphRAG JSON cache."""
    cache_root = workspace / "cache"
    by_model: dict[str, dict[str, int]] = {}
    cache_files = files_with_usage = invalid_cache_files = 0

    if cache_root.exists():
        for path in cache_root.rglob("*"):
            if not path.is_file():
                continue
            cache_files += 1
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError, UnicodeDecodeError):
                invalid_cache_files += 1
                continue

            result = payload.get("result") or {}
            response = result.get("response") or {}
            usage = response.get("usage") or payload.get("usage") or {}
            if not isinstance(usage, dict) or not usage:
                continue

            input_tokens = int(
                usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0
            )
            output_tokens = int(
                usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
            )
            details = (
                usage.get("prompt_tokens_details")
                or usage.get("input_tokens_details")
                or {}
            )
            cached_tokens = int(details.get("cached_tokens", 0) or 0)
            cache_write_tokens = int(details.get("cache_write_tokens", 0) or 0)
            model = str(response.get("model") or payload.get("model") or "unknown")

            model_usage = by_model.setdefault(
                model,
                {
                    "requests": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cached_input_tokens": 0,
                    "cache_write_tokens": 0,
                },
            )
            model_usage["requests"] += 1
            model_usage["input_tokens"] += input_tokens
            model_usage["output_tokens"] += output_tokens
            model_usage["cached_input_tokens"] += cached_tokens
            model_usage["cache_write_tokens"] += cache_write_tokens
            files_with_usage += 1

    llm_input = llm_output = embedding_input = cached_input = cache_write = 0
    estimated_cost = 0.0
    unknown_price_models: list[str] = []
    for model, usage in by_model.items():
        model_input = usage["input_tokens"]
        model_output = usage["output_tokens"]
        model_cached = min(usage["cached_input_tokens"], model_input)
        if model.startswith("text-embedding-3-small"):
            embedding_input += model_input
            estimated_cost += (
                model_input / 1_000_000 * EMBEDDING_3_SMALL_INPUT_PER_MILLION
            )
        else:
            llm_input += model_input
            llm_output += model_output
            cached_input += model_cached
            cache_write += usage["cache_write_tokens"]
            if model.startswith("gpt-4o-mini"):
                uncached_input = model_input - model_cached
                estimated_cost += (
                    uncached_input / 1_000_000 * GPT4O_MINI_INPUT_PER_MILLION
                    + model_cached
                    / 1_000_000
                    * GPT4O_MINI_CACHED_INPUT_PER_MILLION
                    + model_output / 1_000_000 * GPT4O_MINI_OUTPUT_PER_MILLION
                )
            else:
                unknown_price_models.append(model)

    return {
        "cache_files": cache_files,
        "files_with_usage": files_with_usage,
        "invalid_cache_files": invalid_cache_files,
        "requests": sum(item["requests"] for item in by_model.values()),
        "llm_input_tokens": llm_input,
        "cached_input_tokens": cached_input,
        "cache_write_tokens": cache_write,
        "llm_output_tokens": llm_output,
        "embedding_input_tokens": embedding_input,
        "total_tokens": llm_input + llm_output + embedding_input,
        "estimated_cost_usd": round(estimated_cost, 6),
        "unknown_price_models": sorted(unknown_price_models),
        "by_model": by_model,
    }


def _empty_token_usage() -> dict[str, Any]:
    return {
        "cache_files": 0,
        "files_with_usage": 0,
        "invalid_cache_files": 0,
        "requests": 0,
        "llm_input_tokens": 0,
        "cached_input_tokens": 0,
        "cache_write_tokens": 0,
        "llm_output_tokens": 0,
        "embedding_input_tokens": 0,
        "total_tokens": 0,
        "estimated_cost_usd": 0.0,
        "unknown_price_models": [],
        "by_model": {},
    }


def _merge_token_usage(total: dict[str, Any], usage: dict[str, Any]) -> None:
    integer_fields = (
        "cache_files",
        "files_with_usage",
        "invalid_cache_files",
        "requests",
        "llm_input_tokens",
        "cached_input_tokens",
        "cache_write_tokens",
        "llm_output_tokens",
        "embedding_input_tokens",
        "total_tokens",
    )
    for field in integer_fields:
        total[field] += int(usage.get(field, 0) or 0)
    total["estimated_cost_usd"] = round(
        float(total["estimated_cost_usd"])
        + float(usage.get("estimated_cost_usd", 0) or 0),
        6,
    )
    total["unknown_price_models"] = sorted(
        set(total["unknown_price_models"])
        | set(usage.get("unknown_price_models", []))
    )
    for model, model_usage in usage.get("by_model", {}).items():
        aggregate = total["by_model"].setdefault(
            model,
            {
                "requests": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_input_tokens": 0,
                "cache_write_tokens": 0,
            },
        )
        for field in aggregate:
            aggregate[field] += int(model_usage.get(field, 0) or 0)


def _print_token_usage(
    usage: dict[str, Any], label: str = "used tokens"
) -> None:
    print(
        f"    {label}: "
        f"llm_input={usage['llm_input_tokens']:,}, "
        f"cached={usage['cached_input_tokens']:,}, "
        f"llm_output={usage['llm_output_tokens']:,}, "
        f"embedding={usage['embedding_input_tokens']:,}, "
        f"total={usage['total_tokens']:,}",
        flush=True,
    )
    print(
        f"    estimated API cost: ${usage['estimated_cost_usd']:.4f}",
        flush=True,
    )


def inspect_index(workspace: Path) -> dict[str, Any]:
    output_dir = workspace / "output"
    missing_outputs = sorted(
        name for name in REQUIRED_OUTPUTS if not (output_dir / name).exists()
    )
    stats_path = output_dir / "stats.json"
    stats: dict[str, Any] = {}
    if stats_path.exists():
        try:
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    completed_workflows = set(stats.get("workflows", {}))
    missing_workflows = sorted(STANDARD_WORKFLOWS - completed_workflows)
    total_runtime = float(stats.get("total_runtime", 0) or 0)
    row_counts: dict[str, int] = {}
    quality_issues: list[str] = []
    try:
        import pyarrow.parquet as parquet

        for name in REQUIRED_OUTPUTS:
            if not name.endswith(".parquet") or not (output_dir / name).exists():
                continue
            row_counts[name] = parquet.ParquetFile(output_dir / name).metadata.num_rows
    except Exception as exc:  # pragma: no cover - defensive audit reporting
        quality_issues.append(f"Unable to inspect parquet row counts: {exc}")

    for name, rows in row_counts.items():
        if rows == 0:
            quality_issues.append(f"{name} contains zero rows")
    community_rows = row_counts.get("communities.parquet")
    report_rows = row_counts.get("community_reports.parquet")
    if (
        community_rows is not None
        and report_rows is not None
        and report_rows != community_rows
    ):
        quality_issues.append(
            "community report coverage is incomplete: "
            f"{report_rows}/{community_rows}"
        )

    vector_store = output_dir / "lancedb"
    if not any(path.is_file() for path in vector_store.rglob("*")):
        quality_issues.append("LanceDB embeddings are missing")

    complete = (
        not missing_outputs
        and not missing_workflows
        and not quality_issues
        and total_runtime > 0
    )
    return {
        "complete": complete,
        "missing_outputs": missing_outputs,
        "missing_workflows": missing_workflows,
        "row_counts": row_counts,
        "quality_issues": quality_issues,
        "total_runtime_seconds": total_runtime,
    }


def build_indexes(
    cfg: dict[str, Any],
    *,
    start_index: int = 1,
    limit: int | None = None,
    dry_run: bool = False,
    use_cache: bool = True,
) -> dict[str, Any]:
    pairs = selected_pairs(cfg)
    if start_index < 1 or start_index > len(pairs):
        raise ValueError(f"--start-index must be between 1 and {len(pairs)}")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be at least 1")
    selected = pairs[start_index - 1 :]
    if limit is not None:
        selected = selected[:limit]

    if not dry_run and not os.getenv("GRAPHRAG_API_KEY"):
        raise RuntimeError(
            "GRAPHRAG_API_KEY is missing in this terminal. Set it before indexing."
        )

    output_root = Path(cfg["project"]["output_root"])
    workspace_root = output_root / "02_indexes"
    status_path = workspace_root / "03_index_build_status.json"
    executable = Path(sys.executable).parent / "graphrag.exe"
    if not executable.exists():
        raise FileNotFoundError(f"GraphRAG executable not found: {executable}")

    records: list[dict[str, Any]] = []
    completed = skipped = failed = 0
    selected_token_usage = _empty_token_usage()
    for position, (company, quarter) in enumerate(selected, start=start_index):
        workspace = workspace_root / company / quarter
        before = inspect_index(workspace)
        if before["complete"]:
            token_usage = inspect_token_usage(workspace)
            _merge_token_usage(selected_token_usage, token_usage)
            skipped += 1
            record = {
                "position": position,
                "company": company,
                "quarter": quarter,
                "status": "SKIPPED_COMPLETE",
                "workspace": str(workspace),
                "token_usage": token_usage,
                "checked_at": _utc_now(),
            }
            records.append(record)
            print(f"[{position}/40] {company} {quarter}: SKIPPED_COMPLETE", flush=True)
            _print_token_usage(token_usage)
            if len(selected) > 1:
                _print_token_usage(selected_token_usage, "selected cumulative")
            continue

        if dry_run:
            record = {
                "position": position,
                "company": company,
                "quarter": quarter,
                "status": "WOULD_RUN",
                "workspace": str(workspace),
                "inspection": before,
                "checked_at": _utc_now(),
            }
            records.append(record)
            print(f"[{position}/40] {company} {quarter}: WOULD_RUN", flush=True)
            continue

        command = [
            str(executable),
            "index",
            "--root",
            str(workspace),
            "--method",
            str(cfg["graphrag"]["index_method"]),
            "--verbose",
            "--cache" if use_cache else "--no-cache",
        ]
        print(f"[{position}/40] {company} {quarter}: STARTED", flush=True)
        started_at = _utc_now()
        result = subprocess.run(command, check=False)
        after = inspect_index(workspace)
        token_usage = inspect_token_usage(workspace)
        _merge_token_usage(selected_token_usage, token_usage)
        if result.returncode == 0 and after["complete"]:
            completed += 1
            status = "COMPLETED"
        else:
            failed += 1
            status = "FAILED"
        record = {
            "position": position,
            "company": company,
            "quarter": quarter,
            "status": status,
            "workspace": str(workspace),
            "started_at": started_at,
            "finished_at": _utc_now(),
            "return_code": result.returncode,
            "inspection": after,
            "token_usage": token_usage,
        }
        records.append(record)
        summary = {
            "status": "RUNNING" if status == "COMPLETED" else "FAILED",
            "model": cfg["indexing_model"]["model_id"],
            "start_index": start_index,
            "selected": len(selected),
            "completed": completed,
            "skipped_complete": skipped,
            "failed": failed,
            "token_usage": selected_token_usage,
            "records": records,
            "updated_at": _utc_now(),
        }
        write_json(status_path, summary)
        print(f"[{position}/40] {company} {quarter}: {status}", flush=True)
        _print_token_usage(token_usage)
        if len(selected) > 1:
            _print_token_usage(selected_token_usage, "selected cumulative")
        if status == "FAILED":
            raise RuntimeError(
                f"Indexing failed or produced incomplete output for {company} {quarter}. "
                f"See {workspace / 'logs'}"
            )

    final_status = "DRY_RUN" if dry_run else "COMPLETED"
    summary = {
        "status": final_status,
        "model": cfg["indexing_model"]["model_id"],
        "start_index": start_index,
        "selected": len(selected),
        "completed": completed,
        "skipped_complete": skipped,
        "failed": failed,
        "token_usage": selected_token_usage,
        "records": records,
        "updated_at": _utc_now(),
    }
    write_json(status_path, summary)
    if not dry_run and records:
        print("SELECTED RANGE TOTAL", flush=True)
        _print_token_usage(selected_token_usage)
    return summary
