from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .common import (
    FORBIDDEN_PRE_PREDICTION_KEYS,
    is_available_by,
    read_json,
    read_jsonl,
    selected_pairs,
    write_json,
)


def _forbidden_paths(value: Any, prefix: str = "$") -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{prefix}.{key}"
            # A retrieved graph node's descriptive label is evidence metadata,
            # not a question's hidden answer label.
            graph_node_label = key == "label" and re.fullmatch(
                r"\$\.retrieved\[\d+\]", prefix
            )
            if key in FORBIDDEN_PRE_PREDICTION_KEYS and not graph_node_label:
                found.append(child_path)
            found.extend(_forbidden_paths(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.extend(_forbidden_paths(child, f"{prefix}[{index}]"))
    return found


def audit(cfg: dict[str, Any]) -> dict[str, Any]:
    root = Path(cfg["project"]["output_root"])
    validation_path = root / "01_inputs" / "input_validation.json"
    retrieval_path = root / "03_retrieval" / "retrieval_results.jsonl"
    prompts_path = root / "04_prompts" / "prompts.jsonl"
    predictions_path = root / "05_predictions" / "parsed_predictions.jsonl"
    evaluation_path = root / "06_evaluation" / "summary.json"

    validation = read_json(validation_path) if validation_path.exists() else {}
    rows = read_jsonl(retrieval_path) if retrieval_path.exists() else []
    expected_total = int(cfg["experiment"]["expected_total_questions"])
    expected_types = [str(value) for value in cfg["retrieval"]["target_types"]]
    expected_top_k = int(cfg["retrieval"]["top_k_per_type"])
    expected_method = str(cfg["retrieval"]["retrieval_method"])

    index_manifests = []
    for company, quarter in selected_pairs(cfg):
        path = root / "02_indexes" / company / quarter / "index_manifest.json"
        index_manifests.append(read_json(path) if path.exists() else {"status": "MISSING", "path": str(path)})

    sample_ids: list[str] = []
    bad_method: list[str] = []
    bad_types: list[str] = []
    bad_counts: list[dict[str, Any]] = []
    leakage: list[dict[str, Any]] = []
    forbidden: list[dict[str, Any]] = []
    for row in rows:
        sample_id = str(row.get("sample_id"))
        sample_ids.append(sample_id)
        if row.get("retrieval_method") != expected_method:
            bad_method.append(sample_id)
        if row.get("target_types") != expected_types:
            bad_types.append(sample_id)
        by_type: dict[str, int] = {value: 0 for value in expected_types}
        for evidence in row.get("retrieved", []):
            node_type = str(evidence.get("canonical_type"))
            by_type[node_type] = by_type.get(node_type, 0) + 1
            try:
                if not is_available_by(evidence.get("available_time"), row.get("information_cutoff")):
                    leakage.append({"sample_id": sample_id, "node_id": evidence.get("node_id")})
            except ValueError:
                leakage.append({"sample_id": sample_id, "node_id": evidence.get("node_id")})
        for node_type, count in by_type.items():
            if count > expected_top_k:
                bad_counts.append({"sample_id": sample_id, "type": node_type, "observed": count})
        forbidden.extend({"sample_id": sample_id, "path": path} for path in _forbidden_paths(row))

    predictions = read_jsonl(predictions_path) if predictions_path.exists() else []
    parse_failures = [row.get("sample_id") for row in predictions if row.get("parse_status") == "INVALID_JSON"]
    checks = [
        {"name": "input_validation_passed", "pass": validation.get("status") == "PASS"},
        {
            "name": "all_indexes_prepared",
            "pass": len(index_manifests) == int(cfg["experiment"]["expected_company_quarters"])
            and all(row.get("status") == "PREPARED" for row in index_manifests),
            "observed": sum(row.get("status") == "PREPARED" for row in index_manifests),
            "expected": int(cfg["experiment"]["expected_company_quarters"]),
        },
        {"name": "retrieval_file_exists", "pass": retrieval_path.exists()},
        {"name": "retrieval_method_matches_config", "pass": not bad_method, "failures": bad_method},
        {"name": "retrieval_target_types_match", "pass": not bad_types, "failures": bad_types},
        {"name": "top_k_per_type_not_exceeded", "pass": not bad_counts, "failures": bad_counts},
        {"name": "retrieval_sample_ids_unique", "pass": len(sample_ids) == len(set(sample_ids))},
        {"name": "no_temporal_leakage", "pass": not leakage, "failures": leakage},
        {"name": "no_forbidden_keys", "pass": not forbidden, "failures": forbidden},
        {
            "name": "expected_retrieval_count",
            "pass": len(rows) == expected_total,
            "observed": len(rows),
            "expected": expected_total,
        },
        {"name": "prompts_file_exists", "pass": prompts_path.exists()},
        {
            "name": "expected_prediction_count",
            "pass": len(predictions) == expected_total,
            "observed": len(predictions),
            "expected": expected_total,
        },
        {"name": "prediction_sample_ids_unique", "pass": len(predictions) == len({row.get('sample_id') for row in predictions})},
        {"name": "all_predictions_parse", "pass": not parse_failures, "failures": parse_failures},
        {"name": "evaluation_summary_exists", "pass": evaluation_path.exists()},
    ]
    result = {
        "status": "PASS" if all(row["pass"] for row in checks) else "FAIL",
        "baseline": cfg["experiment"]["baseline"],
        "checks": checks,
    }
    write_json(root / "07_logs" / "audit_report.json", result)
    return result

