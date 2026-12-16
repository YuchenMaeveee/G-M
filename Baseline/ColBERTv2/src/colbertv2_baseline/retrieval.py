from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import (
    assert_no_forbidden_keys,
    make_sample_id,
    normalize_answer_format,
    question_path,
    read_jsonl,
    selected_pairs,
    write_json,
    write_jsonl,
)
from .encoding import load_colbert_model


def _rank_one_query(
    query: str,
    model: Any,
    passage_ids: list[str],
    document_embeddings: Any,
    query_batch_size: int,
) -> list[dict[str, Any]]:
    from pylate import rank

    query_embeddings = model.encode(
        [query],
        batch_size=query_batch_size,
        is_query=True,
        show_progress_bar=False,
    )
    ranked = rank.rerank(
        documents_ids=[passage_ids],
        queries_embeddings=query_embeddings,
        documents_embeddings=[document_embeddings],
    )
    if len(ranked) != 1:
        raise RuntimeError(f"Expected one ranking, received {len(ranked)}")
    normalized = [
        {"id": str(item["id"]), "score": float(item["score"])} for item in ranked[0]
    ]
    return sorted(normalized, key=lambda item: (-item["score"], item["id"]))


def retrieve_one_pair(
    cfg: dict[str, Any], model: Any, company: str, quarter: str
) -> list[dict[str, Any]]:
    import torch

    output_root = Path(cfg["project"]["output_root"])
    collection_path = output_root / "01_collections" / company / quarter / "collection.jsonl"
    units_path = output_root / "01_collections" / company / quarter / "units.jsonl"
    embedding_path = output_root / "02_embeddings" / company / quarter / "documents.pt"
    if not collection_path.exists() or not units_path.exists() or not embedding_path.exists():
        raise FileNotFoundError(f"Run stages 01 and 02 first for {company} {quarter}")
    collection = read_jsonl(collection_path)
    collection_map = {str(row["passage_id"]): row for row in collection}
    unit_map = {str(row["unit_id"]): row for row in read_jsonl(units_path)}
    payload = torch.load(embedding_path, map_location="cpu", weights_only=False)
    passage_ids = [str(value) for value in payload["passage_ids"]]
    if passage_ids != [str(row["passage_id"]) for row in collection]:
        raise ValueError(f"Embedding/collection order mismatch for {company} {quarter}")

    questions_file = question_path(cfg, company, quarter, evaluation=False)
    questions = read_jsonl(questions_file)
    expected = int(cfg["experiment"]["expected_questions_per_company_quarter"])
    if len(questions) != expected:
        raise ValueError(f"Expected {expected} questions at {questions_file}, got {len(questions)}")

    top_k = int(cfg["colbertv2"]["top_k"])
    query_batch_size = int(cfg["colbertv2"]["query_batch_size"])
    results: list[dict[str, Any]] = []
    for question in questions:
        assert_no_forbidden_keys(question, str(questions_file))
        query = str(question["question"])
        answer_format, repaired = normalize_answer_format(question)
        passage_ranking = _rank_one_query(
            query,
            model,
            passage_ids,
            payload["embeddings"],
            query_batch_size,
        )
        ranking: list[dict[str, Any]] = []
        seen_units: set[str] = set()
        for item in passage_ranking:
            passage = collection_map[item["id"]]
            unit_id = str(passage["unit_id"])
            if unit_id in seen_units:
                continue
            seen_units.add(unit_id)
            ranking.append(item)
            if len(ranking) == top_k:
                break
        retrieved: list[dict[str, Any]] = []
        for position, item in enumerate(ranking, start=1):
            passage = collection_map[item["id"]]
            unit = unit_map[str(passage["unit_id"])]
            retrieved.append(
                {
                    "rank": position,
                    "unit_id": unit["unit_id"],
                    "passage_id": passage["passage_id"],
                    "matched_passage_text": passage["search_text"],
                    "colbertv2_score": item["score"],
                    "document_type": unit.get("document_type"),
                    "available_time": unit.get("available_time"),
                    "source_document_id": unit.get("source_document_id"),
                    "title": unit.get("title"),
                    "provenance_locator": unit.get("provenance_locator"),
                    "content": unit.get("content"),
                }
            )
        results.append(
            {
                "sample_id": make_sample_id(company, quarter, query),
                "question_id": question.get("id"),
                "company": company,
                "source_quarter": quarter,
                "information_cutoff": collection[0]["graph_as_of"] if collection else None,
                "question": query,
                "category": question.get("category"),
                "answer_format": answer_format,
                "answer_format_repaired": repaired,
                "unit": question.get("unit", ""),
                "target_start": question.get("target_start"),
                "target_end": question.get("target_end"),
                "target_as_of_date": question.get("as_of_date"),
                "resolution_rule": question.get("resolution_rule", ""),
                "retrieval_method": "ColBERTv2",
                "scoring": cfg["colbertv2"]["scoring"],
                "query": query,
                "retrieved": retrieved,
            }
        )
    return results


def retrieve_all(
    cfg: dict[str, Any], company: str | None = None, quarter: str | None = None
) -> list[dict[str, Any]]:
    model = load_colbert_model(cfg)
    all_results: list[dict[str, Any]] = []
    for company_name, quarter_name in selected_pairs(cfg, company, quarter):
        all_results.extend(retrieve_one_pair(cfg, model, company_name, quarter_name))
    output_dir = Path(cfg["project"]["output_root"]) / "03_retrieval"
    if company or quarter:
        output_path = output_dir / f"retrieval_results_{company or 'ALL'}_{quarter or 'ALL'}.jsonl"
    else:
        output_path = output_dir / "retrieval_results.jsonl"
    write_jsonl(output_path, all_results)
    summary = {
        "output_path": str(output_path),
        "questions": len(all_results),
        "retrieved_passages": sum(len(row["retrieved"]) for row in all_results),
        "answer_format_repairs": sum(bool(row["answer_format_repaired"]) for row in all_results),
        "top_k": int(cfg["colbertv2"]["top_k"]),
        "retrieval_method": "ColBERTv2",
        "scoring": cfg["colbertv2"]["scoring"],
    }
    write_json(output_path.with_suffix(".summary.json"), summary)
    return all_results

