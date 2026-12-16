"""Stage 06: evaluation; --recorded reproduces bundled results without API calls."""

import _bootstrap
import argparse
import json
from m1_quadgraph.common import load_config
from m1_quadgraph.evaluation import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--recorded", action="store_true")
    args = parser.parse_args()
    result = evaluate(load_config(args.config), recorded=args.recorded)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get("status") == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
