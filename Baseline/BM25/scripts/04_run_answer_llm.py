from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from bm25_baseline.common import load_config
from bm25_baseline.generation import run_generation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build prompts and optionally run the configured answer LLM"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--company")
    parser.add_argument("--quarter")
    parser.add_argument("--build-prompts-only", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    retrieval_dir = Path(cfg["project"]["output_root"]) / "03_retrieval"
    if args.company or args.quarter:
        retrieval_path = retrieval_dir / f"retrieval_results_{args.company or 'ALL'}_{args.quarter or 'ALL'}.jsonl"
    else:
        retrieval_path = retrieval_dir / "retrieval_results.jsonl"
    result = run_generation(cfg, retrieval_path, args.build_prompts_only)
    print(result)


if __name__ == "__main__":
    main()

