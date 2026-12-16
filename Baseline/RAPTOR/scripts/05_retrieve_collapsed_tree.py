from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from raptor_baseline.common import load_config
from raptor_baseline.retrieval import retrieve_all


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retrieve RAPTOR evidence from the collapsed tree"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--company")
    parser.add_argument("--quarter")
    args = parser.parse_args()
    rows = retrieve_all(load_config(args.config), args.company, args.quarter)
    print(f"Retrieved collapsed-tree evidence for {len(rows)} questions.")


if __name__ == "__main__":
    main()
