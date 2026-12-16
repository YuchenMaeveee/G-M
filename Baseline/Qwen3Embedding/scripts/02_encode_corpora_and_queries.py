from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from qwen3_embedding_baseline.common import load_config
from qwen3_embedding_baseline.encoding import encode_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode corpora and questions with Qwen3-Embedding")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--company")
    parser.add_argument("--quarter")
    args = parser.parse_args()
    cfg = load_config(args.config)
    rows = encode_all(cfg, args.company, args.quarter)
    print(
        f"Encoded {len(rows)} company-quarter collections with "
        f"{cfg['qwen3_embedding']['model_id']}."
    )


if __name__ == "__main__":
    main()
