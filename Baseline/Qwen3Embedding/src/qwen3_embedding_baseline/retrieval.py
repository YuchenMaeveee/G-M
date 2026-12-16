from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .common import make_sample_id, read_jsonl, selected_pairs, write_json, write_jsonl


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if scores.ndim != 1:
        raise ValueError("scores must be one-dimensional")
    if not 0 < k <= len(scores):
        raise ValueError("top_k must be between 1 and the corpus size")
    candidates = np.argpartition(scores, -k)[-k:]
    return candidates[np.argsort(scores[candidates])[::-1]]


def retrieve_pair(cfg: dict[str, Any], company: str, quarter: str) -> list[dict[str, Any]]:
    root = Path(cfg["project"]["output_root"]) / "02_embeddings" / company / quarter
    documents = read_jsonl(root / "documents.jsonl")
    queries = read_jsonl(root / "queries.jsonl")
    document_embeddings = np.load(root / "document_embeddings.npy", allow_pickle=False)
    query_embeddings = np.load(root / "query_embeddings.npy", allow_pickle=False)
    if document_embeddings.shape[0] != len(documents):
        raise ValueError(f"Document embedding count mismatch for {company} {quarter}")
    if query_embeddings.shape[0] != len(queries):
        raise ValueError(f"Query embedding count mismatch for {company} {quarter}")
    if document_embeddings.shape[1] != query_embeddings.shape[1]:
        raise ValueError(f"Embedding dimension mismatch for {company} {quarter}")

    top_k = int(cfg["qwen3_embedding"]["top_k"])
    retrieval_method = str(
        cfg["qwen3_embedding"].get("retrieval_method")
        or cfg["qwen3_embedding"]["model_id"].split("/")[-1]
    )
    results: list[dict[str, Any]] = []
    for query_index, query in enumerate(queries):
        scores = np.asarray(query_embeddings[query_index], dtype=np.float32) @ np.asarray(
            document_embeddings, dtype=np.float32
        ).T
        indices = top_k_indices(scores, top_k)
        retrieved: list[dict[str, Any]] = []
        for rank, document_index in enumerate(indices.tolist(), start=1):
            unit = documents[document_index]
            retrieved.append(
                {
                    "rank": rank,
                    "unit_id": unit["unit_id"],
                    "qwen3_embedding_score": float(scores[document_index]),
                    "document_type": unit.get("document_type"),
                    "available_time": unit.get("available_time"),
                    "source_document_id": unit.get("source_document_id"),
                    "title": unit.get("title"),
                    "provenance_locator": unit.get("provenance_locator"),
                    "content": unit.get("content"),
                }
            )
        question = str(query["question"])
        results.append(
            {
                "sample_id": make_sample_id(company, quarter, question),
                "question_id": query.get("question_id"),
                "company": company,
                "source_quarter": quarter,
                "information_cutoff": documents[0].get("graph_as_of") if documents else None,
                "question": question,
                "category": query.get("category"),
                "answer_format": query["answer_format"],
                "answer_format_repaired": query.get("answer_format_repaired", False),
                "unit": query.get("unit", ""),
                "target_start": query.get("target_start"),
                "target_end": query.get("target_end"),
                "target_as_of_date": query.get("as_of_date"),
                "resolution_rule": query.get("resolution_rule", ""),
                "retrieval_method": retrieval_method,
                "scoring": cfg["qwen3_embedding"]["scoring"],
                "query": question,
                "retrieved": retrieved,
            }
        )
    return results


def retrieve_all(
    cfg: dict[str, Any], company: str | None = None, quarter: str | None = None
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for company_name, quarter_name in selected_pairs(cfg, company, quarter):
        rows.extend(retrieve_pair(cfg, company_name, quarter_name))
    output = Path(cfg["project"]["output_root"]) / "03_retrieval"
    if company or quarter:
        path = output / f"retrieval_results_{company or 'ALL'}_{quarter or 'ALL'}.jsonl"
    else:
        path = output / "retrieval_results.jsonl"
    write_jsonl(path, rows)
    retrieval_method = str(
        cfg["qwen3_embedding"].get("retrieval_method")
        or cfg["qwen3_embedding"]["model_id"].split("/")[-1]
    )
    write_json(
        path.with_suffix(".summary.json"),
        {
            "output_path": str(path),
            "questions": len(rows),
            "retrieved_units": sum(len(row["retrieved"]) for row in rows),
            "top_k": int(cfg["qwen3_embedding"]["top_k"]),
            "retrieval_method": retrieval_method,
            "scoring": cfg["qwen3_embedding"]["scoring"],
        },
    )
    return rows
