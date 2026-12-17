from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from greasoner_baseline.common import load_config
from greasoner_baseline.retrieval import run_retrieval


def main() -> None:
    parser = argparse.ArgumentParser(description="Run official G-reasoner-34M retrieval")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = run_retrieval(load_config(args.config), limit=args.limit, dry_run=args.dry_run)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

