from bm25_baseline.common import is_available_by, make_sample_id, normalize_answer_format, tokenize


def test_date_only_cutoff_includes_same_day_timestamp() -> None:
    assert is_available_by("2025-05-02 17:30:00", "2025-05-02")


def test_cutoff_excludes_following_day() -> None:
    assert not is_available_by("2025-05-03 00:00:00", "2025-05-02")


def test_financial_tokenizer_preserves_numbers_and_percentages() -> None:
    tokens = tokenize("Apple revenue was $36,269.5 million, up 4.5% YoY.")
    assert "apple" in tokens
    assert "$36,269.5" in tokens
    assert "4.5%" in tokens


def test_sample_id_is_question_based_and_stable() -> None:
    first = make_sample_id("Apple", "FY2025_Q2", "What is cash?")
    second = make_sample_id("Apple", "FY2025_Q2", "  WHAT   IS CASH? ")
    assert first == second


def test_missing_answer_format_is_logged_as_repair() -> None:
    value, repaired = normalize_answer_format({"id": "Q1", "category": "event"})
    assert value == "TRUE/FALSE"
    assert repaired is True

