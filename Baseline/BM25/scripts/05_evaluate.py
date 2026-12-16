from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from bm25_baseline.common import load_config
from bm25_baseline.evaluation import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen predictions against future labels")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    print(evaluate(load_config(args.config)))


if __name__ == "__main__":
    main()

