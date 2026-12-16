from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import _bootstrap  # noqa: F401
from raptor_baseline.common import load_config, sha256_file, write_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and verify RAPTOR's pinned SBERT embedding model"
    )
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    gm_root = Path(cfg["project"]["gm_root"])
    model_dir = Path(cfg["project"]["embedding_model_path"])
    cache_dir = gm_root / "model_cache" / "huggingface" / "hub"
    model_id = str(cfg["embedding"]["model_id"])
    revision = str(cfg["embedding"]["revision"])

    cache_dir.mkdir(parents=True, exist_ok=True)
    model_dir.parent.mkdir(parents=True, exist_ok=True)

    # Keep both the snapshot and transient cache on D:.
    os.environ["HF_HOME"] = str(gm_root / "model_cache" / "huggingface")
    os.environ["HF_HUB_CACHE"] = str(cache_dir)
    os.environ["TRANSFORMERS_CACHE"] = str(cache_dir)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from huggingface_hub import snapshot_download

    resolved_path = snapshot_download(
        repo_id=model_id,
        revision=revision,
        cache_dir=cache_dir,
        local_dir=model_dir,
        token=False,
    )

    # Prove that later stages can load the checkpoint without network access.
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        str(model_dir),
        device=str(cfg["embedding"]["device"]),
        local_files_only=True,
    )
    vectors = model.encode(
        ["quarterly revenue increased", "cash flow declined"],
        normalize_embeddings=bool(cfg["embedding"]["normalize_embeddings"]),
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    if vectors.shape != (2, 768):
        raise RuntimeError(f"Unexpected embedding shape: {vectors.shape}")

    files = sorted(path for path in model_dir.rglob("*") if path.is_file())
    manifest = {
        "status": "MODEL_READY",
        "model_id": model_id,
        "pinned_revision": revision,
        "local_path": str(model_dir),
        "resolved_path": str(resolved_path),
        "device": str(cfg["embedding"]["device"]),
        "embedding_dimension": int(vectors.shape[1]),
        "files": len(files),
        "total_bytes": sum(path.stat().st_size for path in files),
        "config_sha256": sha256_file(model_dir / "config.json"),
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = model_dir.parent / f"{model_dir.name}.manifest.json"
    write_json(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
