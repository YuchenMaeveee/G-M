from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
from qwen3_embedding_baseline.common import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Qwen3-Embedding-8B runtime requirements")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    import torch

    retriever_name = str(cfg["qwen3_embedding"]["model_id"])
    output_root = Path(cfg["project"]["output_root"])
    disk_root = output_root.anchor or str(output_root)
    disk = shutil.disk_usage(disk_root)
    print(f"Python: {sys.executable}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA device count: {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            print(f"GPU {index}: {props.name}; VRAM {props.total_memory / 2**30:.1f} GiB")
    print(f"Output disk free: {disk.free / 2**30:.1f} GiB")
    if cfg["qwen3_embedding"].get("require_cuda", True) and not torch.cuda.is_available():
        print(f"STATUS: INPUT_VALIDATION_ONLY - {retriever_name} must run on a CUDA machine")
    else:
        print(f"STATUS: READY_FOR_ENCODING - {retriever_name}")


if __name__ == "__main__":
    main()
