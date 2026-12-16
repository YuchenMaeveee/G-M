import numpy as np

from qwen3_embedding_baseline.retrieval import top_k_indices


def test_top_k_indices_are_descending() -> None:
    scores = np.asarray([0.2, 0.9, 0.1, 0.7], dtype=np.float32)
    assert top_k_indices(scores, 2).tolist() == [1, 3]


def test_top_k_rejects_invalid_k() -> None:
    scores = np.asarray([0.2, 0.9], dtype=np.float32)
    try:
        top_k_indices(scores, 3)
    except ValueError:
        return
    raise AssertionError("Expected ValueError")
