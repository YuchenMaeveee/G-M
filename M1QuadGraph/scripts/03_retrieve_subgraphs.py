"""Stage 03: retrieval."""

import _bootstrap
import argparse
import json
from m1_quadgraph.common import load_config
from m1_quadgraph.retrieval import run_retrieval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    result = run_retrieval(
        load_config(args.config), limit=args.limit, workers=args.workers
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get("status") == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
