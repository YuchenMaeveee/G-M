from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from graphrag_ms_baseline.common import load_config
from graphrag_ms_baseline.local_query import (
    materialize_local_predictions,
    run_local_queries,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Microsoft GraphRAG Local Search with checkpoint/resume"
    )
    parser.add_argument("--config", default="config_local.yaml")
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Process at most this many new queries")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retry-parse-failures", action="store_true")
    parser.add_argument("--retry-empty-context", action="store_true")
    parser.add_argument(
        "--force-retry",
        action="store_true",
        help="Rerun the bounded --start-index/--limit range even if completed",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    result = run_local_queries(
        cfg,
        limit=args.limit,
        start_index=args.start_index,
        dry_run=args.dry_run,
        retry_parse_failures=args.retry_parse_failures,
        retry_empty_context=args.retry_empty_context,
        force_retry=args.force_retry,
    )
    if not args.dry_run:
        result["predictions"] = materialize_local_predictions(cfg)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
