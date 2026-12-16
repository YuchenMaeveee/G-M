from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from graphrag_ms_baseline.common import load_config
from graphrag_ms_baseline.input_prep import prepare_inputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit and prepare Microsoft GraphRAG JSONL inputs"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--company")
    parser.add_argument("--quarter")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    result = prepare_inputs(
        load_config(args.config),
        company=args.company,
        quarter=args.quarter,
        limit=args.limit,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
