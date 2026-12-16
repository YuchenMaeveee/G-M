from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken

from .common import read_jsonl, selected_pairs, sha256_file, write_json, write_jsonl


def split_to_leaf_texts(text: str, *, max_tokens: int) -> list[tuple[str, int]]:
    """Split text into sentence-preserving leaves with a strict token ceiling."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    tokenizer = tiktoken.get_encoding("cl100k_base")
    pieces = [
        piece.strip()
        for piece in re.split(r"(?<=[.!?])\s+|\n+", text)
        if piece.strip()
    ]
    chunks: list[tuple[str, int]] = []
    current: list[str] = []
    current_tokens = 0

    def flush() -> None:
        nonlocal current, current_tokens
        if current:
            joined = " ".join(current).strip()
            encoded = tokenizer.encode(joined)
            chunks.append((joined, len(encoded)))
            current = []
            current_tokens = 0

    for piece in pieces:
        token_ids = tokenizer.encode(piece)
        if len(token_ids) > max_tokens:
            flush()
            start = 0
            while start < len(token_ids):
                end = min(start + max_tokens, len(token_ids))
                decoded = tokenizer.decode(token_ids[start:end]).strip()
                # A slice can end inside a multi-byte Unicode sequence. In that
                # rare case decode/re-encode may gain one token, so contract the
                # window until the persisted text is within the hard ceiling.
                while end > start and len(tokenizer.encode(decoded)) > max_tokens:
                    end -= 1
                    decoded = tokenizer.decode(token_ids[start:end]).strip()
                if end == start:
                    raise RuntimeError("Unable to create a bounded token window")
                if decoded:
                    chunks.append((decoded, len(tokenizer.encode(decoded))))
                start = end
            continue
        separator_tokens = 1 if current else 0
        if current_tokens + separator_tokens + len(token_ids) > max_tokens:
            flush()
        current.append(piece)
        current_tokens = len(tokenizer.encode(" ".join(current)))
    flush()

    if any(token_count > max_tokens for _, token_count in chunks):
        raise RuntimeError("Leaf splitter exceeded the configured token ceiling")
    return chunks


def _config_fingerprint(cfg: dict[str, Any]) -> str:
    contract = {
        "tokenizer": cfg["raptor"]["tokenizer"],
        "leaf_max_tokens": cfg["raptor"]["leaf_max_tokens"],
        "embedding": cfg["embedding"],
    }
    return hashlib.sha256(
        json.dumps(contract, sort_keys=True).encode("utf-8")
    ).hexdigest()


def prepare_leaves_and_embeddings(
    cfg: dict[str, Any],
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    gm_root = Path(cfg["project"]["gm_root"])
    os_cache = gm_root / "model_cache" / "huggingface"
    # Imports are delayed until cache environment variables are set by caller.
    from sentence_transformers import SentenceTransformer

    model_path = Path(cfg["project"]["embedding_model_path"])
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(
            f"Embedding model is not ready: {model_path}. Run stage 02 first."
        )
    model = SentenceTransformer(
        str(model_path),
        device=str(cfg["embedding"]["device"]),
        local_files_only=True,
    )

    input_root = Path(cfg["project"]["output_root"]) / "01_input"
    output_root = Path(cfg["project"]["output_root"]) / "02_leaves"
    pairs = selected_pairs(cfg)
    if limit is not None:
        pairs = pairs[:limit]
    fingerprint = _config_fingerprint(cfg)
    total_leaves = 0
    completed = 0
    skipped = 0

    for ordinal, (company, quarter) in enumerate(pairs, start=1):
        source_path = input_root / company / quarter / "documents.jsonl"
        destination = output_root / company / quarter
        leaves_path = destination / "leaves.jsonl"
        embeddings_path = destination / "embeddings.npy"
        manifest_path = destination / "manifest.json"
        source_sha = sha256_file(source_path)

        if manifest_path.is_file() and leaves_path.is_file() and embeddings_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                existing.get("status") == "LEAVES_EMBEDDED"
                and existing.get("source_sha256") == source_sha
                and existing.get("config_fingerprint") == fingerprint
                and existing.get("leaves_sha256") == sha256_file(leaves_path)
                and existing.get("embeddings_sha256") == sha256_file(embeddings_path)
            ):
                count = int(existing["leaves"])
                total_leaves += count
                skipped += 1
                print(f"[{ordinal}/{len(pairs)}] {company} {quarter}: SKIP ({count} leaves)", flush=True)
                continue

        leaves: list[dict[str, Any]] = []
        for document in read_jsonl(source_path):
            split_texts = split_to_leaf_texts(
                str(document["text"]),
                max_tokens=int(cfg["raptor"]["leaf_max_tokens"]),
            )
            for piece_index, (leaf_text, token_count) in enumerate(split_texts):
                leaf_index = len(leaves)
                leaves.append(
                    {
                        "leaf_id": f"L{leaf_index:06d}",
                        "leaf_index": leaf_index,
                        "company": company,
                        "quarter": quarter,
                        "text": leaf_text,
                        "token_count": token_count,
                        "source_index": document["source_index"],
                        "source_piece_index": piece_index,
                        "unit_id": document["unit_id"],
                        "source_document_id": document["source_document_id"],
                        "available_time": document["available_time"],
                        "graph_as_of": document["graph_as_of"],
                        "document_type": document.get("document_type"),
                        "title": document.get("title"),
                        "provenance_locator": document.get("provenance_locator"),
                    }
                )
        if not leaves:
            raise RuntimeError(f"No leaves generated for {company} {quarter}")

        vectors = model.encode(
            [leaf["text"] for leaf in leaves],
            batch_size=32,
            normalize_embeddings=bool(cfg["embedding"]["normalize_embeddings"]),
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32, copy=False)
        if vectors.shape != (len(leaves), 768) or not np.isfinite(vectors).all():
            raise RuntimeError(
                f"Invalid embedding matrix for {company} {quarter}: {vectors.shape}"
            )

        destination.mkdir(parents=True, exist_ok=True)
        write_jsonl(leaves_path, leaves)
        temporary_embeddings = embeddings_path.with_suffix(".npy.tmp")
        with temporary_embeddings.open("wb") as handle:
            np.save(handle, vectors, allow_pickle=False)
        temporary_embeddings.replace(embeddings_path)
        manifest = {
            "status": "LEAVES_EMBEDDED",
            "company": company,
            "quarter": quarter,
            "source_documents": len({leaf["source_index"] for leaf in leaves}),
            "source_sha256": source_sha,
            "config_fingerprint": fingerprint,
            "leaves": len(leaves),
            "maximum_leaf_tokens": max(leaf["token_count"] for leaf in leaves),
            "embedding_model": cfg["embedding"]["model_id"],
            "embedding_revision": cfg["embedding"]["revision"],
            "embedding_dimension": int(vectors.shape[1]),
            "normalized": bool(cfg["embedding"]["normalize_embeddings"]),
            "leaves_sha256": sha256_file(leaves_path),
            "embeddings_sha256": sha256_file(embeddings_path),
        }
        write_json(manifest_path, manifest)
        total_leaves += len(leaves)
        completed += 1
        print(f"[{ordinal}/{len(pairs)}] {company} {quarter}: OK ({len(leaves)} leaves)", flush=True)

    summary = {
        "status": "LEAVES_EMBEDDED",
        "company_quarters": len(pairs),
        "completed": completed,
        "skipped": skipped,
        "leaves": total_leaves,
        "output_root": str(output_root),
        "cache_root": str(os_cache),
    }
    write_json(output_root / "manifest.json", summary)
    return summary
