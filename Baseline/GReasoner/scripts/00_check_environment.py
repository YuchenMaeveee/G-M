from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
from greasoner_baseline.common import load_config


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Check G-Reasoner baseline framework and runtime")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    output_root = Path(cfg["project"]["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)

    torch_version = package_version("torch")
    cuda_available = False
    visible_gpus = 0
    if torch_version:
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            visible_gpus = int(torch.cuda.device_count())
        except Exception:
            pass

    gfmrag_version = package_version("gfmrag")
    python_supported = sys.version_info[:2] == (3, 12)
    framework_paths = {
        "quadgraph_root": Path(cfg["project"]["quadgraph_root"]),
        "questions_root": Path(cfg["project"]["questions_root"]),
        "output_root": output_root,
        "hf_cache_root": Path(cfg["project"]["hf_cache_root"]),
        "colbert_model_path": Path(cfg["project"]["colbert_model_path"]),
    }
    framework_ready = python_supported and all(
        path.exists() for key, path in framework_paths.items() if key != "output_root"
    )
    runtime_ready = (
        framework_ready
        and gfmrag_version == str(cfg["official"]["version"])
        and cuda_available
    )
    result = {
        "status": "RUNTIME_READY" if runtime_ready else ("FRAMEWORK_READY" if framework_ready else "FAIL"),
        "project_root": str(Path.cwd()),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "python_supported": python_supported,
        "platform": platform.platform(),
        "official_version_expected": cfg["official"]["version"],
        "official_commit": cfg["official"]["commit"],
        "checkpoint": cfg["official"]["checkpoint"],
        "checkpoint_revision": cfg["official"]["checkpoint_revision"],
        "gfmrag_version_installed": gfmrag_version,
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "visible_gpus": visible_gpus,
        "framework_ready": framework_ready,
        "official_runtime_ready": runtime_ready,
        "paths": {
            key: {"path": str(path), "exists": path.exists()}
            for key, path in framework_paths.items()
        },
        "openai_api_key": "SET" if os.getenv(cfg["answer"]["api_key_env"]) else "MISSING",
        "api_calls": 0,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["status"] != "FAIL" else 1)


if __name__ == "__main__":
    main()

