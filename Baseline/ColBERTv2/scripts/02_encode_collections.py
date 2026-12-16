from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from colbertv2_baseline.common import load_config
from colbertv2_baseline.encoding import encode_collections


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode collections with frozen ColBERTv2")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--company")
    parser.add_argument("--quarter")
    args = parser.parse_args()
    manifests = encode_collections(load_config(args.config), args.company, args.quarter)
    print(f"Encoded {len(manifests)} company-quarter collections.")


if __name__ == "__main__":
    main()

