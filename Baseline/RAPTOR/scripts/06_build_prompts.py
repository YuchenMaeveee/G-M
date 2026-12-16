from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from raptor_baseline.common import load_config
from raptor_baseline.generation import build_and_write_prompts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build RAPTOR answer prompts without calling the answer API"
    )
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    retrieval_path = (
        Path(cfg["project"]["output_root"])
        / "04_retrieval"
        / "retrieval_results.jsonl"
    )
    result = build_and_write_prompts(cfg, retrieval_path)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
