from __future__ import annotations

import math
import statistics
from pathlib import Path
from typing import Any

from .common import (
    make_sample_id,
    normalize_answer_format,
    question_path,
    read_jsonl,
    selected_pairs,
    write_csv,
    write_json,
)


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(str(value).replace(",", "").replace("$", "").strip())
    except ValueError:
        return None


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "yes", "1"}:
        return True
    if normalized in {"false", "no", "0"}:
        return False
    return None


def _direction(value: float, prior: float) -> str:
    if value > prior:
        return "up"
    if value < prior:
        return "down"
    return "flat"


def _score_numeric_record(
    record: dict[str, Any], relative_error_threshold: float
) -> None:
    gold = record["gold_number"]
    prior = record["prior_number"]
    prediction = record.get("prediction_number")
    record["actual_direction"] = _direction(gold, prior)

    if prediction is None:
        record["prediction_direction"] = None
        record["direction_correct"] = False
        record["relative_error"] = None
        record["within_relative_error_threshold"] = False
        record["numeric_success"] = False
        record["numeric_failure_reason"] = "missing_or_invalid_prediction"
        return

    record["prediction_direction"] = _direction(prediction, prior)
    record["direction_correct"] = (
        record["prediction_direction"] == record["actual_direction"]
    )
    record["absolute_error"] = abs(prediction - gold)
    if gold == 0:
        record["relative_error"] = 0.0 if prediction == 0 else None
        record["within_relative_error_threshold"] = prediction == 0
    else:
        record["relative_error"] = record["absolute_error"] / abs(gold)
        record["within_relative_error_threshold"] = (
            record["relative_error"] <= relative_error_threshold
        )
    record["numeric_success"] = bool(
        record["direction_correct"]
        and record["within_relative_error_threshold"]
    )
    if record["numeric_success"]:
        record["numeric_failure_reason"] = None
    elif not record["direction_correct"]:
        record["numeric_failure_reason"] = "wrong_direction"
    else:
        record["numeric_failure_reason"] = "relative_error_over_threshold"


def _numeric_metrics(
    rows: list[dict[str, Any]], relative_error_threshold: float
) -> dict[str, Any]:
    valid = [row for row in rows if row.get("prediction_number") is not None]
    total = len(rows)
    direction_correct_n = sum(bool(row.get("direction_correct")) for row in rows)
    within_threshold_n = sum(
        bool(row.get("within_relative_error_threshold")) for row in rows
    )
    joint_success_n = sum(bool(row.get("numeric_success")) for row in rows)
    result: dict[str, Any] = {
        "n": total,
        "valid_prediction_n": len(valid),
        "coverage": len(valid) / total if total else 0,
        "relative_error_threshold": relative_error_threshold,
        "direction_correct_n": direction_correct_n,
        "direction_accuracy": direction_correct_n / total if total else 0,
        "direction_accuracy_on_valid_predictions": (
            direction_correct_n / len(valid) if valid else 0
        ),
        "within_relative_error_threshold_n": within_threshold_n,
        "within_relative_error_threshold_rate": (
            within_threshold_n / total if total else 0
        ),
        "joint_success_n": joint_success_n,
        "joint_success_rate": joint_success_n / total if total else 0,
    }
    if not valid:
        return result
    errors = [row["prediction_number"] - row["gold_number"] for row in valid]
    absolute = [abs(value) for value in errors]
    ape = [
        abs(row["prediction_number"] - row["gold_number"])
        / abs(row["gold_number"])
        for row in valid
        if row["gold_number"] != 0
    ]
    smape = [
        2
        * abs(row["prediction_number"] - row["gold_number"])
        / (abs(row["prediction_number"]) + abs(row["gold_number"]))
        for row in valid
        if abs(row["prediction_number"]) + abs(row["gold_number"]) > 0
    ]
    result.update(
        {
            "mae": statistics.fmean(absolute),
            "rmse": math.sqrt(statistics.fmean(value * value for value in errors)),
            "median_absolute_error": statistics.median(absolute),
            "mape": statistics.fmean(ape) if ape else None,
            "smape": statistics.fmean(smape) if smape else None,
        }
    )
    return result


def _boolean_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in rows if row.get("prediction_bool") is not None]
    if not valid:
        return {"n": 0}
    tp = sum(row["prediction_bool"] and row["gold_bool"] for row in valid)
    tn = sum(not row["prediction_bool"] and not row["gold_bool"] for row in valid)
    fp = sum(row["prediction_bool"] and not row["gold_bool"] for row in valid)
    fn = sum(not row["prediction_bool"] and row["gold_bool"] for row in valid)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    probabilities = [row for row in valid if row.get("probability_true") is not None]
    return {
        "n": len(valid),
        "coverage": len(valid) / len(rows) if rows else 0,
        "accuracy": (tp + tn) / len(valid),
        "precision": precision,
        "recall": recall,
        "f1": (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        ),
        "balanced_accuracy": (recall + specificity) / 2,
        "brier_score": (
            statistics.fmean(
                (float(row["probability_true"]) - float(row["gold_bool"])) ** 2
                for row in probabilities
            )
            if probabilities
            else None
        ),
    }


def evaluate(cfg: dict[str, Any]) -> dict[str, Any]:
    output_root = Path(cfg["project"]["output_root"])
    prediction_path = output_root / str(
        cfg["evaluation"]["prediction_relative"]
    )
    prediction_rows = read_jsonl(prediction_path)
    predictions = {row["sample_id"]: row for row in prediction_rows}
    if len(predictions) != len(prediction_rows):
        raise ValueError("Prediction sample_id values are not unique")
    relative_error_threshold = float(
        cfg.get("evaluation", {}).get("numeric_relative_error_threshold", 0.10)
    )
    if not 0 <= relative_error_threshold <= 1:
        raise ValueError("numeric_relative_error_threshold must be between 0 and 1")

    gold_rows: list[dict[str, Any]] = []
    for company, quarter in selected_pairs(cfg):
        path = question_path(cfg, company, quarter, evaluation=True)
        for row in read_jsonl(path):
            gold_rows.append({**row, "_company": company, "_source_quarter": quarter})

    per_question: list[dict[str, Any]] = []
    for gold in gold_rows:
        sample_id = make_sample_id(
            gold["_company"], gold["_source_quarter"], gold["question"]
        )
        prediction = predictions.get(sample_id, {})
        answer_format, _ = normalize_answer_format(gold)
        task_type = "numeric" if answer_format.lower() == "number" else "boolean"
        record: dict[str, Any] = {
            "sample_id": sample_id,
            "company": gold["_company"],
            "source_quarter": gold["_source_quarter"],
            "question": gold["question"],
            "category": gold.get("category"),
            "task_type": task_type,
            "parse_status": prediction.get("parse_status", "MISSING_PREDICTION"),
        }
        if task_type == "numeric":
            record["gold_number"] = _as_number(gold.get("gold"))
            record["prior_number"] = _as_number(gold.get("prior_value"))
            record["prior_value_source"] = gold.get("prior_value_source")
            record["prior_value_source_ref"] = gold.get("prior_value_source_ref")
            record["prediction_number"] = _as_number(prediction.get("answer"))
            missing_label_fields = [
                field
                for field in ("gold_number", "prior_number")
                if record[field] is None
            ]
            if missing_label_fields:
                raise ValueError(
                    f"Numeric label {sample_id} is missing valid fields: "
                    f"{missing_label_fields}"
                )
            _score_numeric_record(record, relative_error_threshold)
        else:
            record["gold_bool"] = _as_bool(gold.get("gold", gold.get("label")))
            record["prediction_bool"] = _as_bool(prediction.get("answer"))
            record["probability_true"] = _as_number(
                prediction.get("probability_true")
            )
            if (
                record["gold_bool"] is not None
                and record["prediction_bool"] is not None
            ):
                record["correct"] = (
                    record["gold_bool"] == record["prediction_bool"]
                )
        per_question.append(record)

    numeric_rows = [row for row in per_question if row["task_type"] == "numeric"]
    boolean_rows = [row for row in per_question if row["task_type"] == "boolean"]
    metrics = {
        "questions": len(per_question),
        "predictions_found": sum(
            row["sample_id"] in predictions for row in per_question
        ),
        "numeric": _numeric_metrics(numeric_rows, relative_error_threshold),
        "boolean": _boolean_metrics(boolean_rows),
    }
    write_csv(
        output_root / str(cfg["evaluation"]["per_question_relative"]),
        per_question,
    )
    write_json(
        output_root / str(cfg["evaluation"]["summary_relative"]),
        metrics,
    )
    return metrics
