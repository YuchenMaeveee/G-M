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
    rows = read_jsonl(retrieval_path) if retrieval_path.exists() else []
    expected_top_k = int(cfg["qwen3_embedding"]["top_k"])
    expected_method = str(
        cfg["qwen3_embedding"].get("retrieval_method")
        or cfg["qwen3_embedding"]["model_id"].split("/")[-1]
    )
    leakage: list[dict[str, Any]] = []
    forbidden: list[dict[str, Any]] = []
    bad_method: list[str] = []
    bad_top_k: list[str] = []
    sample_ids: list[str] = []
    for row in rows:
        sample_id = str(row.get("sample_id"))
        sample_ids.append(sample_id)
        if row.get("retrieval_method") != expected_method:
            bad_method.append(sample_id)
        if len(row.get("retrieved", [])) != expected_top_k:
            bad_top_k.append(sample_id)
        forbidden.extend({"sample_id": sample_id, "path": p} for p in _forbidden_paths(row))
        for evidence in row.get("retrieved", []):
            if not is_available_by(evidence.get("available_time"), row.get("information_cutoff")):
                leakage.append({"sample_id": sample_id, "unit_id": evidence.get("unit_id")})

    checks = [
        {"name": "retrieval_file_exists", "pass": retrieval_path.exists()},
        {
            "name": "retrieval_method_matches_config",
            "pass": not bad_method,
            "expected": expected_method,
            "failures": bad_method,
        },
        {"name": "top_k_complete", "pass": not bad_top_k, "failures": bad_top_k},
        {"name": "sample_ids_unique", "pass": len(sample_ids) == len(set(sample_ids))},
        {"name": "no_temporal_leakage", "pass": not leakage, "failures": leakage},
        {"name": "no_forbidden_keys", "pass": not forbidden, "failures": forbidden},
        {
            "name": "expected_retrieval_count",
            "pass": len(rows) == int(cfg["experiment"]["expected_total_questions"]),
            "observed": len(rows),
            "expected": int(cfg["experiment"]["expected_total_questions"]),
        },
        {"name": "prompts_file_exists", "pass": prompts_path.exists()},
        {"name": "predictions_file_exists", "pass": predictions_path.exists()},
    ]
    report = {"status": "PASS" if all(x["pass"] for x in checks) else "FAIL", "checks": checks}
    write_json(root / "07_logs" / "audit_report.json", report)
    return report
