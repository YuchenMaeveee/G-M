from colbertv2_baseline.common import (
    is_available_by,
    make_sample_id,
    normalize_answer_format,
    selected_pairs,
)


def test_date_only_cutoff_includes_same_day_timestamp() -> None:
    assert is_available_by("2025-05-02 17:30:00", "2025-05-02")


def test_cutoff_excludes_following_day() -> None:
    assert not is_available_by("2025-05-03 00:00:00", "2025-05-02")


def test_sample_id_is_question_based_and_stable() -> None:
    first = make_sample_id("Apple", "FY2025_Q2", "What is cash?")
    second = make_sample_id("Apple", "FY2025_Q2", "  WHAT   IS CASH? ")
    assert first == second


def test_missing_answer_format_is_logged_as_repair() -> None:
    value, repaired = normalize_answer_format({"id": "Q1", "category": "event"})
    assert value == "TRUE/FALSE"
    assert repaired is True


def test_pair_filter_is_case_insensitive() -> None:
    cfg = {"companies": [{"name": "Apple"}], "quarters": ["FY2025_Q2"]}
    assert selected_pairs(cfg, "apple", "fy2025_q2") == [("Apple", "FY2025_Q2")]

