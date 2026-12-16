from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from colbertv2_baseline.common import load_config
from colbertv2_baseline.evaluation import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen ColBERTv2-RAG predictions")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    print(evaluate(load_config(args.config)))


if __name__ == "__main__":
    main()

