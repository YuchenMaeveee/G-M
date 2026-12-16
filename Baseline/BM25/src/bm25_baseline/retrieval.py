from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from .common import (
    assert_no_forbidden_keys,
    make_sample_id,
    normalize_answer_format,
    read_jsonl,
    selected_pairs,
    sha256_file,
    tokenize,
    write_json,
    write_jsonl,
)


def _corpus_dir(cfg: dict[str, Any], company: str, quarter: str) -> Path:
    return Path(cfg["project"]["output_root"]) / "01_corpus" / company / quarter


def _index_dir(cfg: dict[str, Any], company: str, quarter: str) -> Path:
    return Path(cfg["project"]["output_root"]) / "02_indexes" / company / quarter


def build_one_index(cfg: dict[str, Any], company: str, quarter: str) -> dict[str, Any]:
    chunks_path = _corpus_dir(cfg, company, quarter) / "chunks.jsonl"
    if not chunks_path.exists():
        raise FileNotFoundError(f"Build corpus first: {chunks_path}")
    chunks = read_jsonl(chunks_path)
    tokenized = [tokenize(row["search_text"]) for row in chunks]
    bm25_cfg = cfg["bm25"]
    model = BM25Okapi(tokenized, k1=float(bm25_cfg["k1"]), b=float(bm25_cfg["b"]))
    payload = {
        "model": model,
        "chunks": chunks,
        "tokenizer_version": bm25_cfg["tokenizer_version"],
        "k1": float(bm25_cfg["k1"]),
        "b": float(bm25_cfg["b"]),
        "source_chunks_sha256": sha256_file(chunks_path),
    }
    output_dir = _index_dir(cfg, company, quarter)
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "bm25_index.pkl"
    with index_path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
    manifest = {
        "company": company,
        "quarter": quarter,
        "chunk_count": len(chunks),
        "index_path": str(index_path),
        "index_sha256": sha256_file(index_path),
        "source_chunks_sha256": payload["source_chunks_sha256"],
        "k1": payload["k1"],
        "b": payload["b"],
        "tokenizer_version": payload["tokenizer_version"],
    }
    write_json(output_dir / "index_manifest.json", manifest)
    return manifest


def build_indexes(
    cfg: dict[str, Any], company: str | None = None, quarter: str | None = None
) -> list[dict[str, Any]]:
    manifests = [
        build_one_index(cfg, company_cfg["name"], q)
        for company_cfg, q in selected_pairs(cfg, company, quarter)
    ]
    write_json(Path(cfg["project"]["output_root"]) / "02_indexes" / "index_summary.json", manifests)
    return manifests


def _question_path(cfg: dict[str, Any], company: str, quarter: str) -> Path:
    return (
        Path(cfg["project"]["questions_root"])
        / quarter.replace("_", "")
        / company
        / cfg["questions"]["model_input_relative"]
    )


def _load_index(cfg: dict[str, Any], company: str, quarter: str) -> dict[str, Any]:
    path = _index_dir(cfg, company, quarter) / "bm25_index.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Build BM25 index first: {path}")
    with path.open("rb") as handle:
        return pickle.load(handle)


def retrieve_one_pair(cfg: dict[str, Any], company: str, quarter: str) -> list[dict[str, Any]]:
    question_path = _question_path(cfg, company, quarter)
    if not question_path.exists():
        raise FileNotFoundError(f"Question file not found: {question_path}")
    questions = read_jsonl(question_path)
    payload = _load_index(cfg, company, quarter)
    model: BM25Okapi = payload["model"]
    chunks: list[dict[str, Any]] = payload["chunks"]
    bm25_cfg = cfg["bm25"]
    top_k = int(bm25_cfg["top_k"])
    min_score = float(bm25_cfg["min_score_exclusive"])
    results: list[dict[str, Any]] = []

    for question in questions:
        assert_no_forbidden_keys(question, str(question_path))
        answer_format, repaired = normalize_answer_format(question)
        query = str(question["question"])
        scores = model.get_scores(tokenize(query))
        ranked = sorted(
            range(len(chunks)),
            key=lambda index: (-float(scores[index]), str(chunks[index]["unit_id"])),
        )
        selected = [index for index in ranked if float(scores[index]) > min_score][:top_k]
        retrieved = []
        for rank, index in enumerate(selected, start=1):
            chunk = chunks[index]
            retrieved.append(
                {
                    "rank": rank,
                    "unit_id": chunk["unit_id"],
                    "bm25_score": float(scores[index]),
                    "document_type": chunk.get("document_type"),
                    "available_time": chunk.get("available_time"),
                    "source_document_id": chunk.get("source_document_id"),
                    "title": chunk.get("title"),
                    "provenance_locator": chunk.get("provenance_locator"),
                    "content": chunk.get("content"),
                }
            )
        results.append(
            {
                "sample_id": make_sample_id(company, quarter, query),
                "question_id": question.get("id"),
                "company": company,
                "source_quarter": quarter,
                "information_cutoff": chunks[0]["graph_as_of"] if chunks else None,
                "question": query,
                "category": question.get("category"),
                "answer_format": answer_format,
                "answer_format_repaired": repaired,
                "unit": question.get("unit", ""),
                "target_start": question.get("target_start"),
                "target_end": question.get("target_end"),
                "target_as_of_date": question.get("as_of_date"),
                "resolution_rule": question.get("resolution_rule", ""),
                "query": query,
                "retrieved": retrieved,
            }
        )
    return results


def retrieve_all(
    cfg: dict[str, Any], company: str | None = None, quarter: str | None = None
) -> list[dict[str, Any]]:
    all_results: list[dict[str, Any]] = []
    for company_cfg, q in selected_pairs(cfg, company, quarter):
        all_results.extend(retrieve_one_pair(cfg, company_cfg["name"], q))
    output_dir = Path(cfg["project"]["output_root"]) / "03_retrieval"
    output_path = output_dir / "retrieval_results.jsonl"
    if company or quarter:
        suffix = f"_{company or 'ALL'}_{quarter or 'ALL'}"
        output_path = output_dir / f"retrieval_results{suffix}.jsonl"
    write_jsonl(output_path, all_results)
    summary = {
        "output_path": str(output_path),
        "questions": len(all_results),
        "retrieved_chunks": sum(len(row["retrieved"]) for row in all_results),
        "answer_format_repairs": sum(bool(row["answer_format_repaired"]) for row in all_results),
        "top_k": int(cfg["bm25"]["top_k"]),
    }
    write_json(output_path.with_suffix(".summary.json"), summary)
    return all_results

