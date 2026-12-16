from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from graphrag_ms_baseline.common import load_config
from graphrag_ms_baseline.materialize import materialize_predictions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Materialize GraphRAG Global Search checkpoint as predictions"
    )
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    print(
        json.dumps(
            materialize_predictions(load_config(args.config)),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
