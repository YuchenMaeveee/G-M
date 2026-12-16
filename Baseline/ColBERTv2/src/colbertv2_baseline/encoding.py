from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .common import model_reference, read_jsonl, selected_pairs, sha256_file, write_json


def load_colbert_model(cfg: dict[str, Any]):
    model_cfg = cfg["colbertv2"]
    cache_root = Path(cfg["project"]["hf_cache_root"])
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_root)
    if bool(model_cfg.get("local_files_only", True)):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from pylate import models

    return models.ColBERT(
        model_name_or_path=model_reference(model_cfg, "ColBERTv2"),
        device=str(model_cfg.get("device", "cpu")),
        revision=str(model_cfg.get("revision") or "") or None,
        local_files_only=bool(model_cfg.get("local_files_only", True)),
        query_length=int(model_cfg.get("query_length", 32)),
        document_length=int(model_cfg.get("document_length", 180)),
    )


def encode_one_collection(
    cfg: dict[str, Any], model: Any, company: str, quarter: str
) -> dict[str, Any]:
    import torch

    input_path = (
        Path(cfg["project"]["output_root"])
        / "01_collections"
        / company
        / quarter
        / "collection.jsonl"
    )
    if not input_path.exists():
        raise FileNotFoundError(f"Run stage 01 first: {input_path}")
    rows = read_jsonl(input_path)
    passage_ids = [str(row["passage_id"]) for row in rows]
    texts = [str(row["search_text"]) for row in rows]
    embeddings = model.encode(
        texts,
        batch_size=int(cfg["colbertv2"]["document_batch_size"]),
        is_query=False,
        show_progress_bar=True,
    )
    if len(embeddings) != len(rows):
        raise RuntimeError(
            f"Embedding count mismatch for {company} {quarter}: "
            f"{len(embeddings)} != {len(rows)}"
        )

    output_dir = Path(cfg["project"]["output_root"]) / "02_embeddings" / company / quarter
    output_dir.mkdir(parents=True, exist_ok=True)
    embedding_path = output_dir / "documents.pt"
    torch.save(
        {
            "passage_ids": passage_ids,
            "embeddings": embeddings,
            "model_id": cfg["colbertv2"]["model_id"],
            "scoring": cfg["colbertv2"]["scoring"],
        },
        embedding_path,
    )
    manifest = {
        "company": company,
        "quarter": quarter,
        "passages": len(rows),
        "model_id": cfg["colbertv2"]["model_id"],
        "implementation": cfg["colbertv2"]["implementation"],
        "device": cfg["colbertv2"]["device"],
        "scoring": cfg["colbertv2"]["scoring"],
        "collection_sha256": sha256_file(input_path),
        "embedding_path": str(embedding_path),
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def encode_collections(
    cfg: dict[str, Any], company: str | None = None, quarter: str | None = None
) -> list[dict[str, Any]]:
    model = load_colbert_model(cfg)
    manifests = [
        encode_one_collection(cfg, model, company_name, quarter_name)
        for company_name, quarter_name in selected_pairs(cfg, company, quarter)
    ]
    write_json(
        Path(cfg["project"]["output_root"]) / "02_embeddings" / "manifest.json",
        {
            "collections": len(manifests),
            "passages": sum(int(row["passages"]) for row in manifests),
            "model_id": cfg["colbertv2"]["model_id"],
            "scoring": cfg["colbertv2"]["scoring"],
        },
    )
    return manifests

