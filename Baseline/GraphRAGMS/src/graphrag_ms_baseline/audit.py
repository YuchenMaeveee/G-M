from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .common import FORBIDDEN_PRE_PREDICTION_KEYS, read_jsonl, selected_pairs, write_json
from .global_query import RETRIEVAL_METHOD
from .index_build import inspect_index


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


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def audit(cfg: dict[str, Any]) -> dict[str, Any]:
    root = Path(cfg["project"]["output_root"])
    query_path = root / "04_prompts" / "global_search_queries.jsonl"
    checkpoint_path = root / "03_retrieval" / "global_search_checkpoint.jsonl"
    prediction_path = root / "05_predictions" / "parsed_predictions.jsonl"
    prediction_manifest_path = root / "05_predictions" / "prediction_manifest.json"
    evaluation_path = root / "06_evaluation" / "summary.json"
    expected = int(cfg["experiment"]["expected_total_questions"])

    query_rows = read_jsonl(query_path) if query_path.exists() else []
    checkpoint_rows = read_jsonl(checkpoint_path) if checkpoint_path.exists() else []
    prediction_rows = read_jsonl(prediction_path) if prediction_path.exists() else []
    query_ids = [str(row.get("sample_id")) for row in query_rows]
    checkpoint_ids = [
        str(row.get("sample_id")) for row in checkpoint_rows if row.get("status") == "OK"
    ]
    prediction_ids = [str(row.get("sample_id")) for row in prediction_rows]

    index_failures: list[dict[str, Any]] = []
    input_failures: list[dict[str, Any]] = []
    for company, quarter in selected_pairs(cfg):
        workspace = root / "02_indexes" / company / quarter
        inspection = inspect_index(workspace)
        if not inspection["complete"]:
            index_failures.append({"company": company, "quarter": quarter, **inspection})
        input_manifest = _load_json(root / "01_input" / company / quarter / "manifest.json")
        if (
            not input_manifest
            or int(input_manifest.get("temporal_leakage_failures", -1)) != 0
            or int(input_manifest.get("forbidden_key_failures", -1)) != 0
        ):
            input_failures.append({"company": company, "quarter": quarter})

    forbidden_failures = [
        {"sample_id": row.get("sample_id"), "path": path}
        for row in query_rows
        for path in _forbidden_paths(row)
    ]
    query_config_failures = [
        str(row.get("sample_id"))
        for row in checkpoint_rows
        if row.get("status") == "OK"
        and (
            row.get("retrieval_method") != RETRIEVAL_METHOD
            or row.get("query_method") != "global"
            or int(row.get("community_level", -1))
            != int(cfg["global_query"]["community_level"])
            or bool(row.get("dynamic_community_selection"))
            != bool(cfg["global_query"].get("dynamic_community_selection", False))
            or row.get("model_id") != cfg["answer_model"]["model_id"]
        )
    ]
    route_failures = [
        str(row.get("sample_id"))
        for row in query_rows
        if Path(str(row.get("workspace"))).resolve()
        != (root / "02_indexes" / str(row.get("company")) / str(row.get("source_quarter"))).resolve()
    ]
    token_failures = [
        str(row.get("sample_id"))
        for row in checkpoint_rows
        if row.get("status") == "OK"
        and (
            int((row.get("usage") or {}).get("llm_calls", 0)) < 1
            or int((row.get("usage") or {}).get("total_tokens", 0)) < 1
        )
    ]
    parse_failures = [
        str(row.get("sample_id"))
        for row in prediction_rows
        if row.get("parse_status") not in {"OK", "REPAIRED_JSON"}
    ]
    manifest = _load_json(prediction_manifest_path)
    evaluation = _load_json(evaluation_path)

    checks = [
        {
            "name": "all_40_indexes_complete",
            "pass": not index_failures,
            "failures": index_failures,
        },
        {
            "name": "all_inputs_temporally_clean",
            "pass": not input_failures,
            "failures": input_failures,
        },
        {"name": "query_file_exists", "pass": query_path.exists()},
        {
            "name": "expected_query_count",
            "pass": len(query_rows) == expected,
            "observed": len(query_rows),
            "expected": expected,
        },
        {"name": "query_sample_ids_unique", "pass": len(set(query_ids)) == len(query_ids)},
        {
            "name": "no_forbidden_pre_prediction_keys",
            "pass": not forbidden_failures,
            "failures": forbidden_failures,
        },
        {"name": "workspace_routes_match_company_quarter", "pass": not route_failures, "failures": route_failures},
        {"name": "checkpoint_file_exists", "pass": checkpoint_path.exists()},
        {
            "name": "expected_successful_query_count",
            "pass": len(checkpoint_ids) == expected,
            "observed": len(checkpoint_ids),
            "expected": expected,
        },
        {"name": "checkpoint_sample_ids_unique", "pass": len(set(checkpoint_ids)) == len(checkpoint_ids)},
        {"name": "global_query_configuration_frozen", "pass": not query_config_failures, "failures": query_config_failures},
        {"name": "query_usage_recorded", "pass": not token_failures, "failures": token_failures},
        {"name": "prediction_file_exists", "pass": prediction_path.exists()},
        {
            "name": "expected_prediction_count",
            "pass": len(prediction_rows) == expected,
            "observed": len(prediction_rows),
            "expected": expected,
        },
        {"name": "prediction_sample_ids_unique", "pass": len(set(prediction_ids)) == len(prediction_ids)},
        {"name": "prediction_ids_match_queries", "pass": set(prediction_ids) == set(query_ids)},
        {"name": "prediction_parse_success", "pass": not parse_failures, "failures": parse_failures},
        {
            "name": "prediction_manifest_completed",
            "pass": (
                manifest.get("status") == "COMPLETED"
                and int(manifest.get("predictions", -1)) == expected
                and int(manifest.get("remaining", -1)) == 0
                and int(manifest.get("parse_failures", -1)) == 0
                and manifest.get("model_id") == cfg["answer_model"]["model_id"]
            ),
        },
        {
            "name": "evaluation_complete",
            "pass": (
                evaluation_path.exists()
                and int(evaluation.get("questions", -1)) == expected
                and int(evaluation.get("predictions_found", -1)) == expected
                and int(evaluation.get("numeric", {}).get("n", -1)) == 600
                and int(evaluation.get("boolean", {}).get("n", -1)) == 600
            ),
        },
    ]
    report = {
        "status": "PASS" if all(item["pass"] for item in checks) else "FAIL",
        "baseline": "GraphRAGMS",
        "checks": checks,
    }
    write_json(root / "07_logs" / "audit_report.json", report)
    return report
