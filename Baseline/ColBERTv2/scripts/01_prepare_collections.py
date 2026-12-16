from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from colbertv2_baseline.collection import prepare_collections
from colbertv2_baseline.common import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare frozen ColBERTv2 collections")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--company")
    parser.add_argument("--quarter")
    args = parser.parse_args()
    manifests = prepare_collections(load_config(args.config), args.company, args.quarter)
    passages = sum(int(row["passages"]) for row in manifests)
    print(f"Prepared {len(manifests)} collections; kept {passages} passages.")


if __name__ == "__main__":
    main()

