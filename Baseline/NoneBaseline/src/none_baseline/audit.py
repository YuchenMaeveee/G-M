from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .common import FORBIDDEN_PRE_PREDICTION_KEYS, read_jsonl, write_json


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
    prompts_path = root / "01_prompts" / "prompts.jsonl"
    predictions_path = root / "02_predictions" / "parsed_predictions.jsonl"
    prediction_manifest_path = root / "02_predictions" / "prediction_manifest.json"
    evaluation_summary_path = root / "03_evaluation" / "summary.json"
    per_question_path = root / "03_evaluation" / "per_question_results.csv"
    expected = int(cfg["experiment"]["expected_total_questions"])
    marker = str(cfg["none_baseline"]["evidence_marker"])

    prompts = read_jsonl(prompts_path) if prompts_path.exists() else []
    predictions = read_jsonl(predictions_path) if predictions_path.exists() else []
    prediction_manifest = (
        json.loads(prediction_manifest_path.read_text(encoding="utf-8"))
        if prediction_manifest_path.exists()
        else {}
    )
    sample_ids = [str(row.get("sample_id")) for row in prompts]
    prediction_ids = [str(row.get("sample_id")) for row in predictions]
    forbidden = [
        {"sample_id": row.get("sample_id"), "path": path}
        for row in prompts
        for path in _forbidden_paths(row)
    ]
    wrong_baseline = [
        row.get("sample_id") for row in prompts if row.get("baseline") != "None"
    ]
    missing_marker = [
        row.get("sample_id")
        for row in prompts
        if marker not in str(row.get("messages", [{}, {}])[-1].get("content", ""))
    ]
    retrieval_payloads = [
        row.get("sample_id")
        for row in prompts
        if any(key in row for key in ("retrieved", "documents", "graph_context", "corpus"))
    ]

    checks = [
        {"name": "prompts_file_exists", "pass": prompts_path.exists()},
        {
            "name": "expected_prompt_count",
            "pass": len(prompts) == expected,
            "observed": len(prompts),
            "expected": expected,
        },
        {
            "name": "prompt_sample_ids_unique",
            "pass": len(sample_ids) == len(set(sample_ids)),
        },
        {"name": "baseline_is_none", "pass": not wrong_baseline, "failures": wrong_baseline},
        {"name": "no_retrieval_payload", "pass": not retrieval_payloads, "failures": retrieval_payloads},
        {"name": "no_evidence_marker_present", "pass": not missing_marker, "failures": missing_marker},
        {"name": "no_forbidden_keys", "pass": not forbidden, "failures": forbidden},
        {"name": "predictions_file_exists", "pass": predictions_path.exists()},
        {
            "name": "expected_prediction_count",
            "pass": len(predictions) == expected,
            "observed": len(predictions),
            "expected": expected,
        },
        {
            "name": "prediction_sample_ids_unique",
            "pass": len(prediction_ids) == len(set(prediction_ids)),
        },
        {
            "name": "prediction_ids_match_prompts",
            "pass": set(prediction_ids) == set(sample_ids) and len(predictions) == len(prompts),
        },
        {
            "name": "prediction_run_completed_without_parse_failures",
            "pass": (
                prediction_manifest.get("status") == "COMPLETED"
                and int(prediction_manifest.get("prompts", -1)) == expected
                and int(prediction_manifest.get("predictions", -1)) == expected
                and int(prediction_manifest.get("remaining", -1)) == 0
                and int(prediction_manifest.get("parse_failures", -1)) == 0
                and prediction_manifest.get("retrieval_enabled") is False
            ),
        },
        {"name": "evaluation_summary_file_exists", "pass": evaluation_summary_path.exists()},
        {"name": "per_question_results_file_exists", "pass": per_question_path.exists()},
        {
            "name": "model_configuration_frozen",
            "pass": (
                cfg["model"].get("model_id") == "gpt-4o-mini-2024-07-18"
                and float(cfg["model"].get("temperature", -1)) == 0
                and int(cfg["model"].get("max_output_tokens", 0)) == 512
                and cfg["model"].get("store") is False
                and cfg["model"].get("tools_enabled") is False
            ),
        },
    ]
    report = {
        "status": "PASS" if all(item["pass"] for item in checks) else "FAIL",
        "checks": checks,
    }
    write_json(root / "04_logs" / "audit_report.json", report)
    return report

