"""Apply a narrow, auditable PyTorch 2.8 header workaround for CUDA JIT.

Run without --apply to inspect the target. The only changed source line is
List<T>::operator[]'s vector iterator difference type. The original header is
copied to the experiment's 00_config/build_patches directory before editing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from _bootstrap import PROJECT_ROOT  # noqa: F401

from greasoner_baseline.common import load_config


OLD = (
    "return {impl_->list.begin() + "
    "static_cast<typename decltype(impl_->list)::difference_type>(pos)};"
)
NEW = "return {impl_->list.begin() + static_cast<std::ptrdiff_t>(pos)};"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config_server.yaml")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    import torch

    expected_env = Path("/data/yuchen/G-M/GReasoner/.venv").resolve()
    actual_env = Path(sys.prefix).resolve()
    if actual_env != expected_env:
        raise RuntimeError(f"Wrong environment: {actual_env}; expected {expected_env}")
    if torch.__version__ != "2.8.0+cu128":
        raise RuntimeError(f"Expected torch 2.8.0+cu128, got {torch.__version__}")

    header = (
        actual_env
        / "lib"
        / "python3.12"
        / "site-packages"
        / "torch"
        / "include"
        / "ATen"
        / "core"
        / "List_inl.h"
    )
    cfg = load_config(args.config)
    audit_root = (
        Path(cfg["project"]["output_root"])
        / "00_config"
        / "build_patches"
    )
    original_copy = audit_root / "List_inl.h.torch-2.8.0.original"
    manifest_path = audit_root / "List_inl.h.patch_manifest.json"

    before = header.read_bytes()
    old = OLD.encode("utf-8")
    new = NEW.encode("utf-8")
    if before.count(new) == 1 and before.count(old) == 0:
        status = "ALREADY_PATCHED"
    elif before.count(old) == 1 and before.count(new) == 0:
        status = "READY_TO_PATCH"
    else:
        raise RuntimeError("Header content differs from expected PyTorch 2.8.0 source")

    result = {
        "status": status,
        "torch_version": torch.__version__,
        "header": str(header),
        "header_sha256": _sha256(before),
        "backup": str(original_copy),
        "change": {"old": OLD, "new": NEW},
    }
    if not args.apply or status == "ALREADY_PATCHED":
        print(json.dumps(result, indent=2))
        return

    audit_root.mkdir(parents=True, exist_ok=True)
    if original_copy.exists():
        if original_copy.read_bytes() != before:
            raise RuntimeError("Existing backup differs from current original header")
    else:
        shutil.copy2(header, original_copy)
    if original_copy.read_bytes() != before:
        raise RuntimeError("Original header backup verification failed")

    after = before.replace(old, new, 1)
    header.write_bytes(after)
    if header.read_bytes() != after:
        raise RuntimeError("Patched header verification failed")

    manifest = {
        **result,
        "status": "PATCHED",
        "original_sha256": _sha256(before),
        "patched_sha256": _sha256(after),
        "scope": "PyTorch header in the isolated GReasoner conda environment",
        "reason": "CUDA 12.8 JIT rejects a dependent vector difference type in PyTorch 2.8.0",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
