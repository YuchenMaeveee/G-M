from raptor_baseline.common import forbidden_keys, is_available_by, selected_pairs


def test_same_day_document_is_available() -> None:
    assert is_available_by("2025-04-25T00:00:00Z", "2025-04-25T23:59:59Z")


def test_post_cutoff_document_is_rejected() -> None:
    assert not is_available_by("2025-04-26T00:00:00Z", "2025-04-25T23:59:59Z")


def test_labels_and_prior_values_are_forbidden() -> None:
    assert forbidden_keys({"gold": 1, "prior_value": 2}) == ["gold", "prior_value"]


def test_pair_count() -> None:
    cfg = {"companies": ["A", "B"], "quarters": ["Q1", "Q2"]}
    assert selected_pairs(cfg) == [("A", "Q1"), ("A", "Q2"), ("B", "Q1"), ("B", "Q2")]

