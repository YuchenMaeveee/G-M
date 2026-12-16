from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .common import read_jsonl, selected_pairs, write_json
from .indexing import inspect_index


def _check(name: str, passed: bool, **details: Any) -> dict[str, Any]:
    return {"name": name, "pass": bool(passed), **details}


def audit_results(cfg: dict[str, Any]) -> dict[str, Any]:
    root = Path(cfg["project"]["output_root"])
    expected_questions = int(cfg["experiment"]["expected_total_questions"])
    expected_pairs = int(cfg["experiment"]["expected_company_quarters"])
    checks: list[dict[str, Any]] = []

    complete_indexes = sum(
        inspect_index(root / "02_indexes" / company / quarter)["complete"]
        for company, quarter in selected_pairs(cfg)
    )
    checks.append(
        _check(
            "all_indexes_complete",
            complete_indexes == expected_pairs,
            observed=complete_indexes,
            expected=expected_pairs,
        )
    )
    checks.append(
        _check(
            "retrieval_method_is_lightrag_hybrid",
            str(cfg["lightrag"]["query_mode"]) == "hybrid",
            observed=cfg["lightrag"]["query_mode"],
        )
    )

    preflight_path = root / "07_logs" / "03_pre_prediction_audit.json"
    preflight = (
        json.loads(preflight_path.read_text(encoding="utf-8-sig"))
        if preflight_path.exists()
        else {}
    )
    checks.append(
        _check(
            "pre_prediction_leakage_audit_passed",
            preflight.get("status") == "PASS",
            observed=preflight.get("status", "MISSING"),
        )
    )

    contexts_path = root / "03_retrieval" / "hybrid_contexts.jsonl"
    contexts = read_jsonl(contexts_path) if contexts_path.exists() else []
    context_ids = [row.get("sample_id") for row in contexts]
    checks.extend(
        [
            _check(
                "expected_retrieval_count",
                len(contexts) == expected_questions,
                observed=len(contexts),
                expected=expected_questions,
            ),
            _check(
                "retrieval_sample_ids_unique",
                len(context_ids) == len(set(context_ids)),
            ),
            _check(
                "all_retrievals_successful",
                bool(contexts) and all(row.get("status") == "OK" for row in contexts),
            ),
        ]
    )

    predictions_path = root / "05_predictions" / "parsed_predictions.jsonl"
    predictions = read_jsonl(predictions_path) if predictions_path.exists() else []
    prediction_ids = [row.get("sample_id") for row in predictions]
    checks.extend(
        [
            _check(
                "expected_prediction_count",
                len(predictions) == expected_questions,
                observed=len(predictions),
                expected=expected_questions,
            ),
            _check(
                "prediction_sample_ids_unique",
                len(prediction_ids) == len(set(prediction_ids)),
            ),
            _check(
                "all_predictions_parse",
                bool(predictions)
                and all(row.get("parse_status") != "INVALID_JSON" for row in predictions),
                failures=sum(
                    row.get("parse_status") == "INVALID_JSON" for row in predictions
                ),
            ),
        ]
    )
    summary_path = root / str(cfg["evaluation"]["summary_relative"])
    checks.append(_check("evaluation_summary_exists", summary_path.exists()))

    result = {
        "status": "PASS" if all(item["pass"] for item in checks) else "FAIL",
        "baseline": "LightRAG",
        "checks": checks,
    }
    write_json(root / "07_logs" / "final_audit.json", result)
    return result
