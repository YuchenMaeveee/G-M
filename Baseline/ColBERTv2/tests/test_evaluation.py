from colbertv2_baseline.evaluation import _numeric_metrics, _score_numeric_record


def _scored(gold: float, prior: float, prediction: float | None) -> dict:
    row = {
        "gold_number": gold,
        "prior_number": prior,
        "prediction_number": prediction,
    }
    _score_numeric_record(row, 0.10)
    return row


def test_numeric_success_requires_direction_and_error_threshold() -> None:
    success = _scored(gold=110, prior=100, prediction=105)
    wrong_direction = _scored(gold=105, prior=100, prediction=98)
    excessive_error = _scored(gold=110, prior=100, prediction=125)

    assert success["direction_correct"] is True
    assert success["within_relative_error_threshold"] is True
    assert success["numeric_success"] is True
    assert wrong_direction["within_relative_error_threshold"] is True
    assert wrong_direction["numeric_success"] is False
    assert excessive_error["direction_correct"] is True
    assert excessive_error["numeric_success"] is False


def test_ten_percent_boundary_is_inclusive() -> None:
    row = _scored(gold=100, prior=80, prediction=90)
    assert row["relative_error"] == 0.10
    assert row["within_relative_error_threshold"] is True
    assert row["numeric_success"] is True


def test_missing_prediction_counts_as_failure_in_total_denominator() -> None:
    rows = [
        _scored(gold=110, prior=100, prediction=105),
        _scored(gold=90, prior=100, prediction=None),
    ]
    metrics = _numeric_metrics(rows, 0.10)

    assert metrics["n"] == 2
    assert metrics["valid_prediction_n"] == 1
    assert metrics["coverage"] == 0.5
    assert metrics["joint_success_n"] == 1
    assert metrics["joint_success_rate"] == 0.5


def test_flat_direction_must_also_be_predicted_flat() -> None:
    exact = _scored(gold=100, prior=100, prediction=100)
    moved = _scored(gold=100, prior=100, prediction=101)

    assert exact["actual_direction"] == "flat"
    assert exact["numeric_success"] is True
    assert moved["direction_correct"] is False
    assert moved["numeric_success"] is False
