from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import lightrag
import openai

from lightrag_baseline.common import load_config


def main() -> None:
    cfg = load_config("config.yaml")
    output_root = Path(cfg["project"]["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    key_env = str(cfg["llm"]["api_key_env"])
    python_supported = sys.version_info >= (3, 10)
    version_matches = lightrag.__version__ == str(cfg["lightrag"]["official_version"])
    result = {
        "status": "PASS" if python_supported and version_matches else "FAIL",
        "project_root": str(Path.cwd()),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "python_supported": python_supported,
        "lightrag_version": lightrag.__version__,
        "expected_lightrag_version": cfg["lightrag"]["official_version"],
        "official_commit": cfg["lightrag"]["official_commit"],
        "openai_sdk_version": openai.__version__,
        "output_root": str(output_root),
        "output_root_exists": output_root.exists(),
        "api_key_env": key_env,
        "api_key": "SET" if os.getenv(key_env) else "MISSING",
        "api_calls": 0,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
