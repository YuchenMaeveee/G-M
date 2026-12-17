from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from greasoner_baseline.answer import run_answers
from greasoner_baseline.common import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run G-Reasoner prompts with the OpenAI Responses API")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(json.dumps(run_answers(load_config(args.config), limit=args.limit), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

