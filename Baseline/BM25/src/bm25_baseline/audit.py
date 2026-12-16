from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import FORBIDDEN_PRE_PREDICTION_KEYS, is_available_by, read_jsonl, write_json


def _forbidden_paths(value: Any, prefix: str = "$") -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{prefix}.{key}"
            if key in FORBIDDEN_PRE_PREDICTION_KEYS:
                found.append(child_path)
            found.extend(_forbidden_paths(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_forbidden_paths(child, f"{prefix}[{index}]"))
    return found


def audit(cfg: dict[str, Any]) -> dict[str, Any]:
    root = Path(cfg["project"]["output_root"])
    retrieval_path = root / "03_retrieval" / "retrieval_results.jsonl"
    prompts_path = root / "04_prompts" / "prompts.jsonl"
    predictions_path = root / "05_predictions" / "parsed_predictions.jsonl"
    checks: list[dict[str, Any]] = []

    retrieval_rows = read_jsonl(retrieval_path) if retrieval_path.exists() else []
    leakage_failures = []
    forbidden_failures = []
    for row in retrieval_rows:
        forbidden_failures.extend(
            {"sample_id": row.get("sample_id"), "path": path}
            for path in _forbidden_paths(row)
        )
        for evidence in row.get("retrieved", []):
            if not is_available_by(evidence.get("available_time"), row.get("information_cutoff")):
                leakage_failures.append(
                    {"sample_id": row.get("sample_id"), "unit_id": evidence.get("unit_id")}
                )
    checks.append({"name": "retrieval_file_exists", "pass": retrieval_path.exists()})
    checks.append({"name": "no_temporal_leakage", "pass": not leakage_failures, "failures": leakage_failures})
    checks.append({"name": "no_forbidden_keys", "pass": not forbidden_failures, "failures": forbidden_failures})
    checks.append(
        {
            "name": "expected_retrieval_count",
            "pass": len(retrieval_rows) == int(cfg["experiment"]["expected_total_questions"]),
            "observed": len(retrieval_rows),
            "expected": int(cfg["experiment"]["expected_total_questions"]),
        }
    )
    checks.append({"name": "prompts_file_exists", "pass": prompts_path.exists()})
    checks.append({"name": "predictions_file_exists", "pass": predictions_path.exists()})
    report = {
        "status": "PASS" if all(item["pass"] for item in checks) else "FAIL",
        "checks": checks,
    }
    write_json(root / "07_logs" / "audit_report.json", report)
    return report

