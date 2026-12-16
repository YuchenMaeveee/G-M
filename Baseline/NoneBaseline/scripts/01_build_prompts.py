from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from none_baseline.common import load_config
from none_baseline.prompts import build_prompts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build no-retrieval prompts")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    prompts = build_prompts(load_config(args.config))
    print(json.dumps({"status": "PROMPTS_BUILT_ONLY", "prompts": len(prompts)}, indent=2))


if __name__ == "__main__":
    main()

