from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_OUTPUT_ROOT = Path("F:/G-M/outputs/Baselines/GraphRAGMS")


def main() -> None:
    python_supported = (3, 10) <= sys.version_info[:2] <= (3, 12)
    try:
        graphrag_version = importlib.metadata.version("graphrag")
    except importlib.metadata.PackageNotFoundError:
        graphrag_version = None

    openai_key_set = bool(os.getenv("OPENAI_API_KEY"))
    graphrag_key_set = bool(os.getenv("GRAPHRAG_API_KEY"))
    result = {
        "status": "PASS"
        if python_supported
        and graphrag_version == "3.3.0"
        and EXPECTED_OUTPUT_ROOT.is_dir()
        else "FAIL",
        "project_root": str(PROJECT_ROOT),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "python_supported": python_supported,
        "graphrag_version": graphrag_version,
        "expected_graphrag_version": "3.3.0",
        "output_root": str(EXPECTED_OUTPUT_ROOT),
        "output_root_exists": EXPECTED_OUTPUT_ROOT.is_dir(),
        "openai_api_key": "SET" if openai_key_set else "MISSING",
        "graphrag_api_key": "SET" if graphrag_key_set else "MISSING",
        "api_key_ready": openai_key_set or graphrag_key_set,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
