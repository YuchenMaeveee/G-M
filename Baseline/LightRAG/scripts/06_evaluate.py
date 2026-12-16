from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from lightrag_baseline.common import load_config
from lightrag_baseline.evaluation import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LightRAG predictions")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    result = evaluate(load_config(args.config))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
