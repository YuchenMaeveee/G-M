import numpy as np

from raptor_baseline.common import make_sample_id
from raptor_baseline.retrieval import select_collapsed_nodes


def test_collapsed_tree_ranks_by_score() -> None:
    selected = select_collapsed_nodes(
        np.array([0.2, 0.9, 0.5], dtype=np.float32),
        ["A", "B", "C"],
        [10, 10, 10],
        top_k=2,
        max_tokens=100,
    )
    assert selected == [1, 2]


def test_collapsed_tree_stops_at_budget_like_official_code() -> None:
    selected = select_collapsed_nodes(
        np.array([0.9, 0.8, 0.7], dtype=np.float32),
        ["A", "B", "C"],
        [60, 50, 10],
        top_k=3,
        max_tokens=100,
    )
    assert selected == [0]


def test_sample_id_is_stable_under_whitespace_and_case() -> None:
    assert make_sample_id("Alphabet", "FY2025_Q1", "Revenue UP?") == make_sample_id(
        "Alphabet", "FY2025_Q1", "  revenue   up? "
    )
