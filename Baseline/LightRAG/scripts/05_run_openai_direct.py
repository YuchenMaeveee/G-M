from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from lightrag_baseline.common import load_config
from lightrag_baseline.generation import run_answers


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer LightRAG contexts with OpenAI")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retry-parse-failures", action="store_true")
    args = parser.parse_args()
    result = run_answers(
        load_config(args.config),
        limit=args.limit,
        dry_run=args.dry_run,
        retry_parse_failures=args.retry_parse_failures,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(1 if result["status"] == "FAILED" else 0)


if __name__ == "__main__":
    main()
