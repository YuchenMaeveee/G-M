from qwen3_embedding_baseline.common import is_available_by, make_sample_id, selected_pairs
from qwen3_embedding_baseline.encoding import format_query


def test_same_day_information_is_available() -> None:
    assert is_available_by("2025-05-02 17:30:00", "2025-05-02")


def test_following_day_information_is_not_available() -> None:
    assert not is_available_by("2025-05-03 00:00:00", "2025-05-02")


def test_sample_id_is_stable() -> None:
    assert make_sample_id("Apple", "FY2025_Q2", "What is cash?") == make_sample_id(
        "Apple", "FY2025_Q2", "  WHAT   IS CASH? "
    )


def test_query_instruction_format() -> None:
    assert format_query("Retrieve evidence.", "What changed?") == (
        "Instruct: Retrieve evidence.\nQuery: What changed?"
    )


def test_pair_filter_is_case_insensitive() -> None:
    cfg = {"companies": [{"name": "Apple"}], "quarters": ["FY2025_Q2"]}
    assert selected_pairs(cfg, "apple", "fy2025_q2") == [("Apple", "FY2025_Q2")]
