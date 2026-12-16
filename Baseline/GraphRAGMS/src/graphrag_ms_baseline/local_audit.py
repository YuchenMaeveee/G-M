from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .audit import _forbidden_paths
from .common import read_jsonl, selected_pairs, write_json
from .local_query import RETRIEVAL_METHOD
from .vector_repair import inspect_vector_tables


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def audit_local(cfg: dict[str, Any]) -> dict[str, Any]:
    root = Path(cfg["project"]["output_root"])
    expected = int(cfg["experiment"]["expected_total_questions"])
    query_path = root / "04_prompts" / "local_search_queries.jsonl"
    checkpoint_path = root / "03_retrieval" / "local_search_checkpoint.jsonl"
    prediction_path = root / "05_predictions" / "local_parsed_predictions.jsonl"
    prediction_manifest_path = root / "05_predictions" / "local_prediction_manifest.json"
    evaluation_path = root / "06_evaluation" / "local_summary.json"
    leakage_path = root / "07_logs" / "local_pre_prediction_leakage_audit.json"

    queries = read_jsonl(query_path) if query_path.exists() else []
    checkpoint = read_jsonl(checkpoint_path) if checkpoint_path.exists() else []
    predictions = read_jsonl(prediction_path) if prediction_path.exists() else []
    manifest = _load_json(prediction_manifest_path)
    evaluation = _load_json(evaluation_path)
    leakage = _load_json(leakage_path)

    query_ids = [str(row.get("sample_id")) for row in queries]
    checkpoint_ids = [str(row.get("sample_id")) for row in checkpoint]
    prediction_ids = [str(row.get("sample_id")) for row in predictions]
    forbidden = [
        {"sample_id": row.get("sample_id"), "paths": paths}
        for row in queries
        if (paths := _forbidden_paths(row))
    ]
    vector_failures = []
    for company, quarter in selected_pairs(cfg):
        inspection = inspect_vector_tables(Path(cfg["project"]["index_root"]) / company / quarter)
        if not inspection["ready"]:
            vector_failures.append({"company": company, "quarter": quarter, **inspection})
    checkpoint_config_failures = [
        str(row.get("sample_id"))
        for row in checkpoint
        if (
            row.get("status") != "OK"
            or row.get("retrieval_method") != RETRIEVAL_METHOD
            or row.get("query_method") != "local"
            or row.get("model_id") != cfg["answer_model"]["model_id"]
            or row.get("embedding_model_id") != cfg["embedding"]["model_id"]
            or row.get("prompt_version") != cfg["local_query"]["prompt_version"]
            or int(row.get("community_level", -1)) != int(cfg["local_query"]["community_level"])
        )
    ]
    empty_context = [
        str(row.get("sample_id"))
        for row in checkpoint
        if not str(row.get("context_text") or "").strip()
    ]
    usage_failures = [
        str(row.get("sample_id"))
        for row in checkpoint
        if (
            int((row.get("usage") or {}).get("llm_calls", 0)) != 1
            or int((row.get("usage") or {}).get("embedding_calls", 0)) != 1
            or int((row.get("usage") or {}).get("total_tokens", 0)) <= 0
        )
    ]
    parse_failures = [
        str(row.get("sample_id"))
        for row in predictions
        if row.get("parse_status") not in {"OK", "REPAIRED_JSON"}
    ]

    checks = [
        {"name": "pre_prediction_leakage_audit_passed", "pass": leakage.get("status") == "PASS"},
        {"name": "all_40_named_vector_indexes_ready", "pass": not vector_failures, "failures": vector_failures},
        {"name": "expected_query_count", "pass": len(queries) == expected, "observed": len(queries)},
        {"name": "query_ids_unique", "pass": len(set(query_ids)) == expected},
        {"name": "no_forbidden_query_fields", "pass": not forbidden, "failures": forbidden},
        {"name": "expected_checkpoint_count", "pass": len(checkpoint) == expected, "observed": len(checkpoint)},
        {"name": "checkpoint_ids_unique", "pass": len(set(checkpoint_ids)) == expected},
        {"name": "checkpoint_ids_match_queries", "pass": set(checkpoint_ids) == set(query_ids)},
        {"name": "local_configuration_frozen", "pass": not checkpoint_config_failures, "failures": checkpoint_config_failures},
        {"name": "all_contexts_nonempty", "pass": not empty_context, "failures": empty_context},
        {"name": "usage_recorded_for_every_query", "pass": not usage_failures, "failures": usage_failures},
        {"name": "expected_prediction_count", "pass": len(predictions) == expected, "observed": len(predictions)},
        {"name": "prediction_ids_unique", "pass": len(set(prediction_ids)) == expected},
        {"name": "prediction_ids_match_queries", "pass": set(prediction_ids) == set(query_ids)},
        {"name": "all_predictions_parsed", "pass": not parse_failures, "failures": parse_failures},
        {
            "name": "prediction_manifest_completed",
            "pass": (
                manifest.get("status") == "COMPLETED"
                and int(manifest.get("predictions", -1)) == expected
                and int(manifest.get("remaining", -1)) == 0
                and int(manifest.get("parse_failures", -1)) == 0
            ),
        },
        {
            "name": "evaluation_complete",
            "pass": (
                int(evaluation.get("questions", -1)) == expected
                and int(evaluation.get("predictions_found", -1)) == expected
                and int((evaluation.get("numeric") or {}).get("n", -1)) == 600
                and int((evaluation.get("boolean") or {}).get("n", -1)) == 600
            ),
        },
    ]
    report = {
        "status": "PASS" if all(check["pass"] for check in checks) else "FAIL",
        "baseline": "GraphRAGMSLocal",
        "checks": checks,
    }
    write_json(root / "07_logs" / "local_audit_report.json", report)
    return report
