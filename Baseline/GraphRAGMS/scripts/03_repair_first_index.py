from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

import _bootstrap  # noqa: F401
from graphrag_ms_baseline.common import load_config, write_json
from graphrag_ms_baseline.index_build import inspect_index


REPAIR_WORKFLOWS = [
    "create_community_reports",
    "generate_text_embeddings",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Repair the first GraphRAG index by reusing successful local LLM cache "
            "entries and rerunning only community reports plus embeddings"
        )
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--repair-model", default="gpt-5.6-sol")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    workspace = (
        Path(cfg["project"]["output_root"])
        / "02_indexes"
        / "Alphabet"
        / "FY2025_Q1"
    )
    before = inspect_index(workspace)
    plan = {
        "status": "REPAIR_REQUIRED" if not before["complete"] else "ALREADY_COMPLETE",
        "workspace": str(workspace),
        "repair_model": args.repair_model,
        "workflows": REPAIR_WORKFLOWS,
        "before": before,
    }
    if args.dry_run or before["complete"]:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return
    if not os.getenv("GRAPHRAG_API_KEY"):
        raise RuntimeError(
            "GRAPHRAG_API_KEY is missing in this terminal. Set it before repair."
        )

    settings_path = workspace / "settings.yaml"
    stats_path = workspace / "output" / "stats.json"
    original_settings = settings_path.read_bytes()
    original_stats = (
        json.loads(stats_path.read_text(encoding="utf-8"))
        if stats_path.exists()
        else {}
    )
    settings = yaml.safe_load(original_settings.decode("utf-8"))
    settings["completion_models"]["indexing_completion_model"] = {
        "model_provider": "openai",
        "model": args.repair_model,
        "auth_method": "api_key",
        "api_key": "${GRAPHRAG_API_KEY}",
        "retry": {"type": "exponential_backoff", "max_retries": 7},
        "call_args": {"reasoning_effort": "none"},
    }
    settings["workflows"] = REPAIR_WORKFLOWS
    temporary = settings_path.with_suffix(".yaml.repair.tmp")
    temporary.write_text(
        yaml.safe_dump(settings, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    temporary.replace(settings_path)

    executable = Path(sys.executable).parent / "graphrag.exe"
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
            raise RuntimeError(f"GraphRAG repair exited with code {result.returncode}")

        repair_stats = json.loads(stats_path.read_text(encoding="utf-8"))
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
        restore = settings_path.with_suffix(".yaml.restore.tmp")
        restore.write_bytes(original_settings)
        restore.replace(settings_path)

    after = inspect_index(workspace)
    output = {
        "status": "REPAIRED" if after["complete"] else "REPAIR_INCOMPLETE",
        "workspace": str(workspace),
        "repair_model": args.repair_model,
        "workflows": REPAIR_WORKFLOWS,
        "before": before,
        "after": after,
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))
    if not after["complete"]:
        raise RuntimeError("Repair finished but the strict index audit still failed")


if __name__ == "__main__":
    main()
