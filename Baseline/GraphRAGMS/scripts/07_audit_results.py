from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from graphrag_ms_baseline.audit import audit
from graphrag_ms_baseline.common import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit all GraphRAGMS artifacts")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    report = audit(load_config(args.config))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
