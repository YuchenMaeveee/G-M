from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from graphrag_ms_baseline.common import load_config
from graphrag_ms_baseline.global_query import run_global_queries
from graphrag_ms_baseline.materialize import materialize_predictions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Microsoft GraphRAG Global Search with checkpoint/resume"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Process at most this many new queries")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--retry-parse-failures",
        action="store_true",
        help="Remove failed JSON rows from the active checkpoint and rerun only them",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    result = run_global_queries(
        cfg,
        limit=args.limit,
        start_index=args.start_index,
        dry_run=args.dry_run,
        retry_parse_failures=args.retry_parse_failures,
    )
    if not args.dry_run:
        result["predictions"] = materialize_predictions(cfg)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
