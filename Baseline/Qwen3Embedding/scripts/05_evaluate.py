from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from qwen3_embedding_baseline.common import load_config
from qwen3_embedding_baseline.evaluation import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Qwen3-Embedding-8B RAG predictions")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    print(evaluate(load_config(args.config)))


if __name__ == "__main__":
    main()
