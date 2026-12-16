from __future__ import annotations

import re
import os
from pathlib import Path
from typing import Any

from .common import (
    assert_no_forbidden_keys,
    is_available_by,
    model_reference,
    read_jsonl,
    selected_pairs,
    sha256_file,
    sha256_text,
    write_json,
    write_jsonl,
)


def clean_tsv_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _source_path(cfg: dict[str, Any], company: str, quarter: str) -> Path:
    return (
        Path(cfg["project"]["shared_corpus_root"])
        / company
        / quarter
        / cfg["corpus"]["chunks_filename"]
    )


def split_text_to_passages(
    tokenizer: Any,
    text: str,
    max_content_tokens: int,
    overlap_tokens: int,
) -> list[dict[str, Any]]:
    if max_content_tokens <= 0:
        raise ValueError("passage_content_tokens must be positive")
    if overlap_tokens < 0 or overlap_tokens >= max_content_tokens:
        raise ValueError("passage_overlap_tokens must be in [0, passage_content_tokens)")
    token_ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
    if not token_ids:
        return []
    step = max_content_tokens - overlap_tokens
    passages: list[dict[str, Any]] = []
    start = 0
    while start < len(token_ids):
        window_ids = token_ids[start : start + max_content_tokens]
        passage_text = tokenizer.decode(
            window_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        ).strip()
        if passage_text:
            passages.append(
                {
                    "text": passage_text,
                    "token_start": start,
                    "token_end": start + len(window_ids),
                    "token_count": len(window_ids),
                }
            )
        if start + max_content_tokens >= len(token_ids):
            break
        start += step
    return passages


def _unit(chunk: dict[str, Any], company: str, quarter: str) -> dict[str, Any]:
    unit_id = str(chunk.get("unit_id") or "").strip()
    text = str(chunk.get("search_text") or "").strip()
    if not unit_id:
        raise ValueError(f"Missing unit_id in {company} {quarter}")
    if not text:
        raise ValueError(f"Missing search_text for {unit_id}")
    if str(chunk.get("company")) != company or str(chunk.get("quarter")) != quarter:
        raise ValueError(f"Corpus scope mismatch for {unit_id}: expected {company} {quarter}")
    graph_as_of = chunk.get("graph_as_of")
    available_time = chunk.get("available_time")
    if not graph_as_of or not available_time:
        raise ValueError(f"Missing temporal fields for {unit_id}")
    if not is_available_by(available_time, graph_as_of):
        raise ValueError(f"Future passage found in frozen corpus: {unit_id}")
    return {
        "unit_id": unit_id,
        "company": company,
        "quarter": quarter,
        "graph_as_of": graph_as_of,
        "available_time": available_time,
        "document_type": chunk.get("document_type"),
        "source_document_id": chunk.get("source_document_id"),
        "title": chunk.get("title", ""),
        "provenance_locator": chunk.get("provenance_locator", ""),
        "content": chunk.get("content", ""),
        "search_text": text,
        "content_sha256": chunk.get("content_sha256", ""),
    }


def _load_tokenizer(cfg: dict[str, Any]):
    model_cfg = cfg["colbertv2"]
    if bool(model_cfg.get("local_files_only", True)):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        model_reference(model_cfg, "ColBERTv2 tokenizer"),
        local_files_only=bool(model_cfg.get("local_files_only", True)),
        revision=str(model_cfg.get("revision") or "") or None,
    )


def prepare_one_collection(
    cfg: dict[str, Any], tokenizer: Any, company: str, quarter: str
) -> dict[str, Any]:
    source = _source_path(cfg, company, quarter)
    if not source.exists():
        raise FileNotFoundError(f"Frozen BM25 corpus is missing: {source}")
    chunks = read_jsonl(source)
    units: list[dict[str, Any]] = []
    passages: list[dict[str, Any]] = []
    seen_units: set[str] = set()
    max_tokens = int(cfg["corpus"]["passage_content_tokens"])
    overlap_tokens = int(cfg["corpus"]["passage_overlap_tokens"])
    for chunk in chunks:
        assert_no_forbidden_keys(chunk, str(source))
        unit = _unit(chunk, company, quarter)
        unit_id = unit["unit_id"]
        if unit_id in seen_units:
            raise ValueError(f"Duplicate unit_id in {source}: {unit_id}")
        seen_units.add(unit_id)
        windows = split_text_to_passages(
            tokenizer,
            unit["search_text"],
            max_content_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )
        if not windows:
            raise ValueError(f"Tokenizer produced no passages for {unit_id}")
        unit["passage_count"] = len(windows)
        units.append(unit)
        for passage_index, window in enumerate(windows, start=1):
            passage_text = window["text"]
            passages.append(
                {
                    "passage_id": f"{unit_id}::p{passage_index:03d}",
                    "unit_id": unit_id,
                    "company": company,
                    "quarter": quarter,
                    "graph_as_of": unit["graph_as_of"],
                    "available_time": unit["available_time"],
                    "document_type": unit.get("document_type"),
                    "source_document_id": unit.get("source_document_id"),
                    "passage_index": passage_index,
                    "passage_count": len(windows),
                    "token_start": window["token_start"],
                    "token_end": window["token_end"],
                    "token_count": window["token_count"],
                    "search_text": passage_text,
                    "passage_sha256": sha256_text(passage_text),
                }
            )
    units.sort(key=lambda row: row["unit_id"])
    passages.sort(key=lambda row: row["passage_id"])

    output_dir = Path(cfg["project"]["output_root"]) / "01_collections" / company / quarter
    units_path = output_dir / "units.jsonl"
    collection_path = output_dir / "collection.jsonl"
    tsv_path = output_dir / "collection.tsv"
    write_jsonl(units_path, units)
    write_jsonl(collection_path, passages)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tsv_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in passages:
            handle.write(f"{row['passage_id']}\t{clean_tsv_text(row['search_text'])}\n")

    manifest = {
        "company": company,
        "quarter": quarter,
        "source_units": len(units),
        "passages": len(passages),
        "passage_content_tokens": max_tokens,
        "passage_overlap_tokens": overlap_tokens,
        "source_corpus_path": str(source),
        "source_corpus_sha256": sha256_file(source),
        "units_path": str(units_path),
        "units_sha256": sha256_file(units_path),
        "collection_path": str(collection_path),
        "collection_sha256": sha256_file(collection_path),
        "collection_tsv_path": str(tsv_path),
        "contract": cfg["experiment"]["corpus_contract"],
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def prepare_collections(
    cfg: dict[str, Any], company: str | None = None, quarter: str | None = None
) -> list[dict[str, Any]]:
    tokenizer = _load_tokenizer(cfg)
    manifests = [
        prepare_one_collection(cfg, tokenizer, company_name, quarter_name)
        for company_name, quarter_name in selected_pairs(cfg, company, quarter)
    ]
    expected = int(cfg["experiment"]["expected_company_quarters"])
    if company is None and quarter is None and len(manifests) != expected:
        raise ValueError(f"Expected {expected} collections, created {len(manifests)}")
    write_json(
        Path(cfg["project"]["output_root"]) / "01_collections" / "manifest.json",
        {
            "collections": len(manifests),
            "source_units": sum(row["source_units"] for row in manifests),
            "passages": sum(row["passages"] for row in manifests),
        },
    )
    return manifests

