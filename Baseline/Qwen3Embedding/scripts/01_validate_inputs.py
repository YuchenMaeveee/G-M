from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from qwen3_embedding_baseline.common import load_config
from qwen3_embedding_baseline.corpus import validate_inputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate frozen corpora and model-input questions")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--company")
    parser.add_argument("--quarter")
    args = parser.parse_args()
    rows = validate_inputs(load_config(args.config), args.company, args.quarter)
    print(
        f"Validated {len(rows)} company-quarter inputs; "
        f"{sum(row['units'] for row in rows)} units and "
        f"{sum(row['questions'] for row in rows)} questions."
    )


if __name__ == "__main__":
    main()
