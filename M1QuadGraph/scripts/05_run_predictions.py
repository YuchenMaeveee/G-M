"""Stage 05: run or resume numeric/event answers; real requests incur API fees."""

import _bootstrap
import argparse
import json
from m1_quadgraph.common import load_config
from m1_quadgraph.prediction import run_answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--task", choices=["numeric", "event"])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--limit", type=int)
    group.add_argument("--through", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retry-invalid", action="store_true")
    args = parser.parse_args()
    result = run_answers(
        load_config(args.config),
        task_type=args.task,
        limit=args.limit,
        through=args.through,
        dry_run=args.dry_run,
        retry_invalid=args.retry_invalid,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] == "INTERRUPTED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
