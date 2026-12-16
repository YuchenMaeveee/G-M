"""Stage 06: score all questions; this is the only stage that consumes labels."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
import math
import shutil
from .common import (
    PROJECT_ROOT,
    ensure_output_layout,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
)
from .metrics import evaluate as score_metrics


def validate_answers(rows, expected):
    ids = [row["sample_id"] for row in rows]
    if len(ids) != expected or len(set(ids)) != expected:
        raise ValueError("Predictions must contain every sample exactly once")
    failures = [r["sample_id"] for r in rows if r["parse_status"] != "OK"]
    if failures:
        raise ValueError(f"Finish invalid responses before evaluation: {failures[:10]}")
    for row in rows:
        answer = row.get("answer")
        if row["task_type"] == "numeric":
            if (
                isinstance(answer, bool)
                or not isinstance(answer, (int, float))
                or not math.isfinite(answer)
            ):
                raise ValueError("Every numeric question must have a finite forecast")
        elif not isinstance(answer, bool):
            raise ValueError("Every event question must have a Boolean forecast")


def recorded_config(cfg):
    result = deepcopy(cfg)
    result["project"]["output_root"] = str(
        PROJECT_ROOT / cfg["recorded_results"]["output_root"]
    )
    return result


def evaluate(cfg, *, recorded=False):
    effective = recorded_config(cfg) if recorded else cfg
    root = ensure_output_layout(effective)
    path = (
        PROJECT_ROOT / cfg["recorded_results"]["predictions"]
        if recorded
        else root / "05_predictions/parsed_predictions.jsonl"
    )
    rows = read_jsonl(path)
    validate_answers(rows, cfg["experiment"]["expected_total_questions"])
    expected_tasks = {
        "numeric": cfg["experiment"]["expected_numeric_questions"],
        "event": cfg["experiment"]["expected_event_questions"],
    }
    if Counter(r["task_type"] for r in rows) != expected_tasks:
        raise ValueError("Task counts differ from the experiment contract")
    for item in read_json(PROJECT_ROOT / "data/manifest.json")["files"]:
        if (
            item["kind"] == "label"
            and sha256_file(PROJECT_ROOT / item["path"]) != item["sha256"]
        ):
            raise ValueError("Evaluation label file changed: " + item["path"])
    destination = root / "05_predictions/parsed_predictions.jsonl"
    if recorded:
        shutil.copyfile(path, destination)
    summary = score_metrics(effective)
    if summary["questions"] != len(rows) or summary["predictions_found"] != len(rows):
        raise ValueError("Prediction IDs do not match the labelled questions")
    identical = None
    if recorded:
        identical = summary == read_json(
            PROJECT_ROOT / cfg["recorded_results"]["expected_summary"]
        )
        if not identical:
            raise ValueError("Recomputed metrics differ from the recorded reference")
    write_json(
        root / "06_evaluation/evaluation_manifest.json",
        {
            "status": "PASS",
            "questions": len(rows),
            "mode": "recorded" if recorded else "new_run",
            "source_predictions_sha256": sha256_file(path),
            "summary_sha256": sha256_file(root / "06_evaluation/summary.json"),
            "reference_metrics_match": identical,
            "api_calls": 0,
        },
    )
    return summary
