from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from graphrag_ms_baseline.common import load_config
from graphrag_ms_baseline.evaluation import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate GraphRAGMS-Local predictions")
    parser.add_argument("--config", default="config_local.yaml")
    args = parser.parse_args()
    print(json.dumps(evaluate(load_config(args.config)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
