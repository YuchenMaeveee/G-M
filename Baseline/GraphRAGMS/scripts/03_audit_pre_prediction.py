from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from graphrag_ms_baseline.common import load_config
from graphrag_ms_baseline.preflight_audit import audit_pre_prediction


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Local Search inputs for pre-prediction leakage")
    parser.add_argument("--config", default="config_local.yaml")
    args = parser.parse_args()
    report = audit_pre_prediction(load_config(args.config))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
