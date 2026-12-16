from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from graphrag_ms_baseline.common import load_config
from graphrag_ms_baseline.vector_repair import repair_vector_indexes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Repair the three named GraphRAG embedding indexes"
    )
    parser.add_argument("--config", default="config_local.yaml")
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = repair_vector_indexes(
        load_config(args.config),
        start_index=args.start_index,
        limit=args.limit,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
