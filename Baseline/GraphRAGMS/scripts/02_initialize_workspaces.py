from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
from graphrag_ms_baseline.common import load_config
from graphrag_ms_baseline.workspace import initialize_workspaces


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Initialize isolated Microsoft GraphRAG workspaces"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--company")
    parser.add_argument("--quarter")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--refresh-config-only",
        action="store_true",
        help="Update settings and manifests without running graphrag init",
    )
    args = parser.parse_args()
    result = initialize_workspaces(
        load_config(args.config),
        company=args.company,
        quarter=args.quarter,
        limit=args.limit,
        force=args.force,
        refresh_config_only=args.refresh_config_only,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
