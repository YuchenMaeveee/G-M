from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from raptor_baseline.common import load_config
from raptor_baseline.input_prep import prepare_inputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit and freeze the 40 RAPTOR input corpora"
    )
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    print(json.dumps(prepare_inputs(load_config(args.config)), indent=2))


if __name__ == "__main__":
    main()

