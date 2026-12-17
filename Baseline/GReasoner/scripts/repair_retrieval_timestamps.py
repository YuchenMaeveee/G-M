from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from greasoner_baseline.common import load_config
from greasoner_baseline.temporal_metadata import export_source_times, repair_retrieval_times


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export source node times or repair completed retrieval metadata"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=("export", "apply"), required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    result = export_source_times(cfg) if args.mode == "export" else repair_retrieval_times(cfg)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
