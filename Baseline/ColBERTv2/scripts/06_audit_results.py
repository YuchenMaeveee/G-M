from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from colbertv2_baseline.audit import audit
from colbertv2_baseline.common import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ColBERTv2 baseline artifacts")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    report = audit(load_config(args.config))
    print(report)
    raise SystemExit(0 if report["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()

