import numpy as np

from raptor_baseline.tree_building import _cluster_context, _tree_config_fingerprint


def test_cluster_context_preserves_node_order() -> None:
    rows = [
        {"node_id": "L0", "text": "Revenue rose.\nMargin held."},
        {"node_id": "L1", "text": "Cash declined."},
    ]
    context, children = _cluster_context(rows, [1, 0])
    assert children == ["L1", "L0"]
    assert context == "Cash declined.\n\nRevenue rose. Margin held.\n\n"


def test_tree_fingerprint_changes_with_summary_model() -> None:
    cfg = {
        "raptor": {
            "implementation": "official_adapted",
            "official_commit": "abc",
            "tokenizer": "cl100k_base",
            "max_tree_layers": 5,
            "clustering": "umap_soft_gmm",
            "reduction_dimension": 10,
            "soft_membership_threshold": 0.1,
            "max_cluster_tokens": 3500,
            "random_seed": 224,
            "summary_max_output_tokens": 150,
        },
        "embedding": {"model_id": "embed", "revision": "rev"},
        "summarization_model": {"model_id": "model-a"},
    }
    first = _tree_config_fingerprint(cfg)
    cfg["summarization_model"]["model_id"] = "model-b"
    assert _tree_config_fingerprint(cfg) != first


def test_numpy_is_available_for_tree_stage() -> None:
    assert np.zeros((1, 768), dtype=np.float32).shape == (1, 768)
