from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from bm25_baseline.common import load_config
from bm25_baseline.retrieval import build_indexes


def main() -> None:
    parser = argparse.ArgumentParser(description="Build one BM25 index per company-quarter")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--company")
    parser.add_argument("--quarter")
    args = parser.parse_args()
    manifests = build_indexes(load_config(args.config), args.company, args.quarter)
    print(f"Built {len(manifests)} BM25 indexes.")


if __name__ == "__main__":
    main()

