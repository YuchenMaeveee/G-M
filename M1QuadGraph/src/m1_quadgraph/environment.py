"""Read-only environment and bundled input checks; never contacts OpenAI."""

import importlib.metadata
import os
import platform
import sys
from .common import (
    PROJECT_ROOT,
    ensure_output_layout,
    read_json,
    sha256_file,
    write_json,
)


def check_environment(cfg):
    manifest = read_json(PROJECT_ROOT / "data/manifest.json")
    errors = []
    checked = 0
    for row in manifest["files"]:
        if row["kind"] == "label":
            continue  # Evaluation labels are read only in stage 06.
        path = PROJECT_ROOT / row["path"]
        if not path.is_file() or sha256_file(path) != row["sha256"]:
            errors.append(row["path"])
        checked += 1
    packages = {}
    for name in ("numpy", "scikit-learn", "PyYAML", "openai"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            errors.append("Missing package: " + name)
    if sys.version_info[:2] != (3, 12):
        errors.append("The verified environment requires Python 3.12")
    report = {
        "status": "PASS" if not errors else "FAIL",
        "python": platform.python_version(),
        "execution_device": "cpu",
        "packages": packages,
        "input_files_verified": checked,
        "evaluation_labels_read": False,
        "api_key_ready": bool(os.getenv(cfg["answer"]["api_key_env"])),
        "api_calls": 0,
        "errors": errors,
    }
    write_json(ensure_output_layout(cfg) / "00_config/environment.json", report)
    return report
