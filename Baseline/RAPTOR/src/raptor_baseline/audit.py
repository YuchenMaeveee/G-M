from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .common import (
    FORBIDDEN_PRE_PREDICTION_KEYS,
    is_available_by,
    read_jsonl,
    write_json,
)


EVIDENCE_ID_RE = re.compile(r"^E(\d+)$")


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
    retrieval_path = root / "04_retrieval" / "retrieval_results.jsonl"
    prompts_path = root / "05_prompts" / "prompts.jsonl"
    predictions_path = root / "06_predictions" / "parsed_predictions.jsonl"
    prediction_manifest_path = root / "06_predictions" / "prediction_manifest.json"
    evaluation_path = root / "07_evaluation" / "summary.json"
    leaf_manifest_path = root / "02_leaves" / "manifest.json"
    tree_manifest_path = root / "03_trees" / "manifest.json"
    expected = int(cfg["experiment"]["expected_total_questions"])
    expected_pairs = int(cfg["experiment"]["expected_company_quarters"])
    checks: list[dict[str, Any]] = []

    retrieval_rows = read_jsonl(retrieval_path) if retrieval_path.exists() else []
    prompt_rows = read_jsonl(prompts_path) if prompts_path.exists() else []
    prediction_rows = read_jsonl(predictions_path) if predictions_path.exists() else []
    prompt_by_id = {row["sample_id"]: row for row in prompt_rows}

    leakage_failures: list[dict[str, Any]] = []
    forbidden_failures: list[dict[str, Any]] = []
    method_failures: list[str] = []
    budget_failures: list[dict[str, Any]] = []
    retrieval_ids: list[str] = []
    for row in retrieval_rows:
        sample_id = str(row.get("sample_id"))
        retrieval_ids.append(sample_id)
        if row.get("retrieval_method") != "RAPTOR_collapsed_tree":
            method_failures.append(sample_id)
        nodes = list(row.get("retrieved") or [])
        observed_tokens = sum(int(node.get("token_count") or 0) for node in nodes)
        token_limit = int(row.get("retrieval_max_tokens") or 0)
        top_k = int(row.get("retrieval_top_k") or 0)
        if (
            not nodes
            or len(nodes) > top_k
            or observed_tokens != int(row.get("retrieved_tokens") or 0)
            or observed_tokens > token_limit
        ):
            budget_failures.append(
                {
                    "sample_id": sample_id,
                    "nodes": len(nodes),
                    "top_k": top_k,
                    "tokens": observed_tokens,
                    "token_limit": token_limit,
                }
            )
        forbidden_failures.extend(
            {"artifact": "retrieval", "sample_id": sample_id, "path": path}
            for path in _forbidden_paths(row)
        )
        for node in nodes:
            if node.get("node_type") == "leaf" and node.get("available_time"):
                if not is_available_by(
                    node["available_time"], row.get("information_cutoff")
                ):
                    leakage_failures.append(
                        {"sample_id": sample_id, "node_id": node.get("node_id")}
                    )

    for row in prompt_rows:
        forbidden_failures.extend(
            {
                "artifact": "prompt",
                "sample_id": row.get("sample_id"),
                "path": path,
            }
            for path in _forbidden_paths(row)
        )

    invalid_evidence_ids: list[dict[str, Any]] = []
    parse_failures: list[str] = []
    prediction_ids: list[str] = []
    for row in prediction_rows:
        sample_id = str(row.get("sample_id"))
        prediction_ids.append(sample_id)
        if row.get("parse_status") not in {"OK", "REPAIRED_JSON"}:
            parse_failures.append(sample_id)
        prompt = prompt_by_id.get(sample_id)
        available = len(prompt.get("retrieved_node_ids", [])) if prompt else 0
        for evidence_id in row.get("evidence_ids", []):
            match = EVIDENCE_ID_RE.fullmatch(str(evidence_id))
            if not match or not 1 <= int(match.group(1)) <= available:
                invalid_evidence_ids.append(
                    {"sample_id": sample_id, "evidence_id": evidence_id}
                )

    prompt_ids = [str(row.get("sample_id")) for row in prompt_rows]
    prediction_manifest = _load_json(prediction_manifest_path)
    evaluation = _load_json(evaluation_path)
    leaf_manifest = _load_json(leaf_manifest_path)
    tree_manifest = _load_json(tree_manifest_path)

    checks.extend(
        [
            {"name": "retrieval_file_exists", "pass": retrieval_path.exists()},
            {
                "name": "retrieval_method_is_raptor_collapsed_tree",
                "pass": not method_failures,
                "failures": method_failures,
            },
            {
                "name": "retrieval_budget_and_top_k_valid",
                "pass": not budget_failures,
                "failures": budget_failures,
            },
            {
                "name": "retrieval_sample_ids_unique",
                "pass": len(set(retrieval_ids)) == len(retrieval_ids),
            },
            {
                "name": "no_temporal_leakage",
                "pass": not leakage_failures,
                "failures": leakage_failures,
            },
            {
                "name": "no_forbidden_pre_prediction_keys",
                "pass": not forbidden_failures,
                "failures": forbidden_failures,
            },
            {
                "name": "expected_retrieval_count",
                "pass": len(retrieval_rows) == expected,
                "observed": len(retrieval_rows),
                "expected": expected,
            },
            {"name": "prompts_file_exists", "pass": prompts_path.exists()},
            {
                "name": "expected_prompt_count",
                "pass": len(prompt_rows) == expected,
                "observed": len(prompt_rows),
                "expected": expected,
            },
            {
                "name": "prompt_sample_ids_unique",
                "pass": len(set(prompt_ids)) == len(prompt_ids),
            },
            {"name": "predictions_file_exists", "pass": predictions_path.exists()},
            {
                "name": "expected_prediction_count",
                "pass": len(prediction_rows) == expected,
                "observed": len(prediction_rows),
                "expected": expected,
            },
            {
                "name": "prediction_sample_ids_unique",
                "pass": len(set(prediction_ids)) == len(prediction_ids),
            },
            {
                "name": "prediction_ids_match_prompts",
                "pass": set(prediction_ids) == set(prompt_ids),
            },
            {
                "name": "prediction_parse_success",
                "pass": not parse_failures,
                "failures": parse_failures,
            },
            {
                "name": "prediction_evidence_ids_valid",
                "pass": not invalid_evidence_ids,
                "failures": invalid_evidence_ids,
            },
            {
                "name": "prediction_manifest_completed",
                "pass": (
                    prediction_manifest.get("status") == "COMPLETED"
                    and int(prediction_manifest.get("predictions", -1)) == expected
                    and int(prediction_manifest.get("remaining", -1)) == 0
                    and int(prediction_manifest.get("parse_failures", -1)) == 0
                    and prediction_manifest.get("structured_outputs_applied_to_all")
                    is True
                    and prediction_manifest.get("model_id")
                    == cfg["answer_model"]["model_id"]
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
            {
                "name": "all_leaf_collections_prepared",
                "pass": (
                    leaf_manifest.get("status") == "LEAVES_EMBEDDED"
                    and int(leaf_manifest.get("company_quarters", -1)) == expected_pairs
                    and int(leaf_manifest.get("completed", 0))
                    + int(leaf_manifest.get("skipped", 0))
                    == expected_pairs
                ),
            },
            {
                "name": "all_raptor_trees_built",
                "pass": (
                    tree_manifest.get("status") == "TREES_BUILT"
                    and int(tree_manifest.get("company_quarters", -1)) == expected_pairs
                    and int(tree_manifest.get("completed", 0))
                    + int(tree_manifest.get("skipped", 0))
                    == expected_pairs
                ),
            },
        ]
    )
    report = {
        "status": "PASS" if all(item["pass"] for item in checks) else "FAIL",
        "baseline": "RAPTOR",
        "checks": checks,
    }
    write_json(root / "08_logs" / "audit_report.json", report)
    return report
