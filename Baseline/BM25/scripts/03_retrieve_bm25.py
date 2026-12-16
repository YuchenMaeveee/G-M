from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from bm25_baseline.common import load_config
from bm25_baseline.retrieval import retrieve_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve Top-K evidence with BM25")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--company")
    parser.add_argument("--quarter")
    args = parser.parse_args()
    results = retrieve_all(load_config(args.config), args.company, args.quarter)
    print(f"Retrieved evidence for {len(results)} questions.")


if __name__ == "__main__":
    main()

