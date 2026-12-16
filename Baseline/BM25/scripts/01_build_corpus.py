from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from bm25_baseline.common import load_config
from bm25_baseline.corpus import build_corpora


def main() -> None:
    parser = argparse.ArgumentParser(description="Build time-safe BM25 corpora")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--company")
    parser.add_argument("--quarter")
    args = parser.parse_args()
    audits = build_corpora(load_config(args.config), args.company, args.quarter)
    print(f"Built {len(audits)} corpora; kept {sum(x['counts'].get('kept_units', 0) for x in audits)} chunks.")


if __name__ == "__main__":
    main()

