from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import _bootstrap  # noqa: F401
from raptor_baseline.common import load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create 100-token RAPTOR leaves and local SBERT embeddings"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    cfg = load_config(args.config)
    gm_root = Path(cfg["project"]["gm_root"])
    hf_root = gm_root / "model_cache" / "huggingface"
    os.environ["HF_HOME"] = str(hf_root)
    os.environ["HF_HUB_CACHE"] = str(hf_root / "hub")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from raptor_baseline.leaves import prepare_leaves_and_embeddings

    result = prepare_leaves_and_embeddings(cfg, limit=args.limit)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
