"""Stage 00: environment."""

import _bootstrap
import argparse
import json
from m1_quadgraph.common import load_config
from m1_quadgraph.environment import check_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")

    args = parser.parse_args()
    result = check_environment(load_config(args.config))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get("status") == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
