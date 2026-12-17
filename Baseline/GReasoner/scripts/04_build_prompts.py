from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from greasoner_baseline.common import load_config
from greasoner_baseline.prompts import build_prompts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build frozen G-Reasoner answer prompts")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    print(json.dumps(build_prompts(load_config(args.config)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

