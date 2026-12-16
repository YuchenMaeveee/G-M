from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from lightrag_baseline.audit import audit_results
from lightrag_baseline.common import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit completed LightRAG baseline")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    result = audit_results(load_config(args.config))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
