from qwen3_embedding_baseline.evaluation import _score_numeric_record


def test_numeric_success_requires_direction_and_ten_percent_error() -> None:
    success = {"gold_number": 110.0, "prior_number": 100.0, "prediction_number": 105.0}
    _score_numeric_record(success, 0.10)
    assert success["direction_correct"] is True
    assert success["within_relative_error_threshold"] is True
    assert success["numeric_success"] is True

    wrong_direction = {
        "gold_number": 110.0,
        "prior_number": 100.0,
        "prediction_number": 95.0,
    }
    _score_numeric_record(wrong_direction, 0.10)
    assert wrong_direction["direction_correct"] is False
    assert wrong_direction["within_relative_error_threshold"] is False
    assert wrong_direction["numeric_success"] is False

    too_far = {"gold_number": 110.0, "prior_number": 100.0, "prediction_number": 130.0}
    _score_numeric_record(too_far, 0.10)
    assert too_far["direction_correct"] is True
    assert too_far["within_relative_error_threshold"] is False
    assert too_far["numeric_success"] is False
