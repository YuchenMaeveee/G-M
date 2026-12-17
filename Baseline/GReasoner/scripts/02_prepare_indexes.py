from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from greasoner_baseline.adapter import prepare_indexes
from greasoner_baseline.common import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Adapt accepted QuadGraphs to official G-Reasoner stage1 files")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = prepare_indexes(load_config(args.config), limit=args.limit, force=args.force)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

