from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from graphrag_ms_baseline.common import load_config
from graphrag_ms_baseline.index_build import build_indexes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Microsoft GraphRAG indexes sequentially with resume checks"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument(
        "--start-index",
        type=int,
        default=1,
        help="One-based company-quarter position; use 2 to start after Alphabet FY2025_Q1",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()
    result = build_indexes(
        load_config(args.config),
        start_index=args.start_index,
        limit=args.limit,
        dry_run=args.dry_run,
        use_cache=not args.no_cache,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
