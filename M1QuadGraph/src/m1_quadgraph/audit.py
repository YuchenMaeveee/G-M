"""Stage 07: evidence, parsing, arithmetic and metric integrity checks; no API calls."""

from collections import Counter
from pathlib import Path
import json
from .common import (
    PROJECT_ROOT,
    is_available_by,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    write_json,
)
from .evaluation import recorded_config, validate_answers
from .prediction import _assess, load_policy, aggregate_usage
from .prompts import compact


def audit(cfg, *, recorded=False):
    effective = recorded_config(cfg) if recorded else cfg
    root = Path(effective["project"]["output_root"])
    paths = cfg["recorded_results"]
    prediction_path = (
        PROJECT_ROOT / paths["predictions"]
        if recorded
        else root / "05_predictions/parsed_predictions.jsonl"
    )
    prompt_path = (
        PROJECT_ROOT / paths["prompts"]
        if recorded
        else root / "04_prompts/prompts.jsonl"
    )
    response_path = (
        PROJECT_ROOT / paths["responses"]
        if recorded
        else root / "05_predictions/direct_checkpoint.jsonl"
    )
    predictions, prompts, attempts = (
        read_jsonl(p) for p in (prediction_path, prompt_path, response_path)
    )
    if not recorded and (root / "05_predictions/retry_attempts.jsonl").exists():
        attempts += read_jsonl(root / "05_predictions/retry_attempts.jsonl")
    expected = cfg["experiment"]["expected_total_questions"]
    checks = []

    def check(name, passed, detail=None):
        checks.append({"name": name, "pass": bool(passed), "detail": detail})

    try:
        validate_answers(predictions, expected)
        check("all_answers_valid", True)
    except ValueError as exc:
        check("all_answers_valid", False, str(exc))
    by_prompt = {p["sample_id"]: p for p in prompts}
    check("prompt_ids_unique_and_complete", len(prompts) == len(by_prompt) == expected)
    check(
        "prediction_ids_match_prompts",
        set(by_prompt) == {p["sample_id"] for p in predictions},
    )
    active = {}
    for row in attempts:
        if row["sample_id"] not in by_prompt:
            continue
        assessed = _assess(row, by_prompt[row["sample_id"]], load_policy(cfg))
        if row["sample_id"] not in active or assessed["parse_status"] == "OK":
            active[row["sample_id"]] = {**row, **assessed}
    check("responses_complete", set(active) == set(by_prompt))
    mismatches, citations, future, message_hashes = [], [], [], []
    flags = Counter()
    flagged = 0
    for prediction in predictions:
        sid = prediction["sample_id"]
        if sid not in active or sid not in by_prompt:
            continue
        row, prompt = active[sid], by_prompt[sid]
        parsed = row["parsed"] or {}
        if row["parse_status"] != "OK" or any(
            prediction.get(k) != v for k, v in parsed.items()
        ):
            mismatches.append(sid)
        if not set(parsed.get("evidence_ids", [])) <= set(
            prompt["included_evidence_ids"]
        ):
            citations.append(sid)
        if row.get("prompt_messages_sha256") != sha256_text(
            compact(prompt["messages"])
        ):
            message_hashes.append(sid)
        for node in prompt["citation_map"]:
            try:
                if not is_available_by(
                    node.get("available_time"), prompt["information_cutoff"]
                ):
                    future.append((sid, node["node_id"]))
            except ValueError:
                future.append((sid, node["node_id"]))
        flags.update(row["validation"]["flags"])
        flagged += bool(row["validation"]["flags"])
    check("raw_responses_reproduce_predictions", not mismatches, mismatches[:5])
    check(
        "prompt_messages_match_recorded_requests",
        not message_hashes,
        message_hashes[:5],
    )
    check("all_citations_in_supplied_evidence", not citations, citations[:5])
    check("no_missing_or_future_citation_times", not future, future[:5])
    retrieval_path = (
        PROJECT_ROOT / paths["retrievals"]
        if recorded
        else root / "03_retrieval/retrieval_results.jsonl"
    )
    retrieval_ids, subgraph_errors = [], []
    if retrieval_path.exists():
        with retrieval_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                sid = row["sample_id"]
                retrieval_ids.append(sid)
                nodes = {n["evidence_id"]: n for n in row["retrieved"]}
                prompt = by_prompt.get(sid)
                if prompt is None or any(
                    c["evidence_id"] not in nodes
                    or nodes[c["evidence_id"]]["node_id"] != c["node_id"]
                    for c in prompt["citation_map"]
                ):
                    subgraph_errors.append((sid, "citation_mapping"))
                for item in [*row["retrieved"], *row["selected_subgraph_edges"]]:
                    try:
                        if not is_available_by(
                            item.get("available_time")
                            or item.get("effective_available_time"),
                            row["information_cutoff"],
                        ):
                            subgraph_errors.append((sid, "future_evidence"))
                    except ValueError:
                        subgraph_errors.append((sid, "missing_timestamp"))
    check(
        "subgraphs_complete_and_time_bounded",
        len(retrieval_ids) == len(set(retrieval_ids)) == expected
        and set(retrieval_ids) == set(by_prompt)
        and not subgraph_errors,
        subgraph_errors[:5],
    )
    altered = []
    for item in read_json(PROJECT_ROOT / "data/manifest.json")["files"]:
        path = PROJECT_ROOT / item["path"]
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            altered.append(item["path"])
    check("bundled_data_hashes_match", not altered, altered[:5])
    manifest_path = root / "06_evaluation/evaluation_manifest.json"
    summary_path = root / "06_evaluation/summary.json"
    evaluated = manifest_path.exists() and summary_path.exists()
    if evaluated:
        evaluation = read_json(manifest_path)
        evaluated = evaluation["source_predictions_sha256"] == sha256_file(
            prediction_path
        ) and evaluation["summary_sha256"] == sha256_file(summary_path)
    check("evaluation_matches_current_predictions", evaluated)
    if recorded:
        check(
            "recorded_metrics_reproduced",
            summary_path.exists()
            and read_json(summary_path)
            == read_json(PROJECT_ROOT / paths["expected_summary"]),
        )
    passed = all(c["pass"] for c in checks)
    report = {
        "status": ("PASS_WITH_WARNINGS" if flagged else "PASS") if passed else "FAIL",
        "mode": "recorded" if recorded else "new_run",
        "questions": len(predictions),
        "checks": checks,
        "consistency_flagged": flagged,
        "consistency_flag_counts": dict(flags),
        "consistency_flags_are_parse_failures": False,
        "answers_changed": 0,
        "api_calls": 0,
        "usage": aggregate_usage(attempts),
    }
    write_json(root / "07_logs/audit_report.json", report)
    return report
