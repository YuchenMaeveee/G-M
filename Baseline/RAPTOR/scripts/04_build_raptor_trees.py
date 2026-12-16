from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from raptor_baseline.common import load_config
from raptor_baseline.tree_building import build_trees


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build recursive RAPTOR summary trees with resumable API calls"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--max-new-summaries",
        type=int,
        help="Stop cleanly after this many new paid summary API calls",
    )
    args = parser.parse_args()
    result = build_trees(
        load_config(args.config),
        limit=args.limit,
        max_new_summaries=args.max_new_summaries,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
