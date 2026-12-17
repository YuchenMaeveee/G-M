from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from greasoner_baseline.common import load_config
from greasoner_baseline.validation import validate_inputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate 40 QuadGraphs and 1,200 questions")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    result = validate_inputs(load_config(args.config))
    summary = {key: value for key, value in result.items() if key != "collections_detail"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()

