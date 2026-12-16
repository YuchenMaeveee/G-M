from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from lightrag_baseline.common import load_config
from lightrag_baseline.input_prep import prepare_inputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare frozen LightRAG inputs")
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
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
