from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import tiktoken

from .common import (
    assert_no_forbidden_keys,
    filtered_pairs,
    make_sample_id,
    normalize_answer_format,
    question_path,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)


def select_collapsed_nodes(
    scores: np.ndarray,
    node_ids: list[str],
    token_counts: list[int],
    *,
    top_k: int,
    max_tokens: int,
) -> list[int]:
    """Match official RAPTOR collapsed-tree ordering and token cutoff."""
    if scores.shape != (len(node_ids),):
        raise ValueError("Score/node shape mismatch")
    if len(token_counts) != len(node_ids):
        raise ValueError("Token/node count mismatch")
    if top_k < 1 or max_tokens < 1:
        raise ValueError("top_k and max_tokens must be positive")
    order = sorted(range(len(node_ids)), key=lambda i: (-float(scores[i]), node_ids[i]))
    selected: list[int] = []
    total_tokens = 0
    for index in order[:top_k]:
        node_tokens = int(token_counts[index])
        if total_tokens + node_tokens > max_tokens:
            break
        selected.append(index)
        total_tokens += node_tokens
    return selected


def _load_tree_nodes(
    cfg: dict[str, Any], company: str, quarter: str
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    output_root = Path(cfg["project"]["output_root"])
    tree_dir = output_root / "03_trees" / company / quarter
    manifest_path = tree_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Build the RAPTOR tree first: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "TREE_BUILT":
        raise RuntimeError(f"Tree is incomplete: {manifest_path}")

    leaf_dir = output_root / "02_leaves" / company / quarter
    leaf_rows = read_jsonl(leaf_dir / "leaves.jsonl")
    leaf_vectors = np.load(leaf_dir / "embeddings.npy", allow_pickle=False)
    nodes: list[dict[str, Any]] = []
    tokenizer = tiktoken.get_encoding(str(cfg["raptor"]["tokenizer"]))
    for row in leaf_rows:
        nodes.append(
            {
                "node_id": str(row["leaf_id"]),
                "node_type": "leaf",
                "layer": 0,
                "text": str(row["text"]),
                "token_count": int(row["token_count"]),
                "children": [],
                "unit_id": row.get("unit_id"),
                "document_type": row.get("document_type"),
                "available_time": row.get("available_time"),
                "source_document_id": row.get("source_document_id"),
                "title": row.get("title"),
                "provenance_locator": row.get("provenance_locator"),
            }
        )
    matrices = [leaf_vectors.astype(np.float32, copy=False)]

    for layer_number in range(1, int(manifest["summary_layers"]) + 1):
        layer_dir = tree_dir / f"layer_{layer_number:02d}"
        layer_rows = read_jsonl(layer_dir / "nodes.jsonl")
        layer_vectors = np.load(layer_dir / "embeddings.npy", allow_pickle=False)
        if layer_vectors.shape != (len(layer_rows), 768):
            raise RuntimeError(f"Invalid embedding shape in {layer_dir}")
        for row in layer_rows:
            text = str(row["text"])
            nodes.append(
                {
                    "node_id": str(row["node_id"]),
                    "node_type": "summary",
                    "layer": int(row["layer"]),
                    "text": text,
                    "token_count": int(
                        row.get("token_count") or len(tokenizer.encode(text))
                    ),
                    "children": [str(value) for value in row.get("children", [])],
                    "unit_id": None,
                    "document_type": "raptor_summary",
                    "available_time": None,
                    "source_document_id": None,
                    "title": f"RAPTOR layer {layer_number} summary",
                    "provenance_locator": None,
                }
            )
        matrices.append(layer_vectors.astype(np.float32, copy=False))

    embeddings = np.concatenate(matrices, axis=0)
    if embeddings.shape != (len(nodes), 768) or not np.isfinite(embeddings).all():
        raise RuntimeError(
            f"Invalid collapsed tree matrix for {company} {quarter}: {embeddings.shape}"
        )
    return nodes, embeddings, manifest


def _load_embedding_model(cfg: dict[str, Any]) -> Any:
    gm_root = Path(cfg["project"]["gm_root"])
    hf_root = gm_root / "model_cache" / "huggingface"
    os.environ["HF_HOME"] = str(hf_root)
    os.environ["HF_HUB_CACHE"] = str(hf_root / "hub")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        str(cfg["project"]["embedding_model_path"]),
        device=str(cfg["embedding"]["device"]),
        local_files_only=True,
    )


def retrieve_one_pair(
    cfg: dict[str, Any], model: Any, company: str, quarter: str
) -> list[dict[str, Any]]:
    questions_file = question_path(cfg, company, quarter)
    if not questions_file.is_file():
        raise FileNotFoundError(f"Question file not found: {questions_file}")
    questions = read_jsonl(questions_file)
    expected = int(cfg["experiment"]["expected_questions_per_company_quarter"])
    if len(questions) != expected:
        raise ValueError(
            f"Expected {expected} questions at {questions_file}, got {len(questions)}"
        )
    for question in questions:
        assert_no_forbidden_keys(question, str(questions_file))

    nodes, node_embeddings, tree_manifest = _load_tree_nodes(cfg, company, quarter)
    queries = [str(row["question"]) for row in questions]
    query_embeddings = model.encode(
        queries,
        batch_size=32,
        normalize_embeddings=bool(cfg["embedding"]["normalize_embeddings"]),
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32, copy=False)
    if query_embeddings.shape != (len(questions), 768):
        raise RuntimeError(f"Invalid query embedding shape: {query_embeddings.shape}")

    node_ids = [str(node["node_id"]) for node in nodes]
    token_counts = [int(node["token_count"]) for node in nodes]
    top_k = int(cfg["raptor"]["retrieval_approximate_top_k"])
    max_tokens = int(cfg["raptor"]["retrieval_max_tokens"])
    scores = query_embeddings @ node_embeddings.T

    input_manifest_path = (
        Path(cfg["project"]["output_root"])
        / "01_input"
        / company
        / quarter
        / "manifest.json"
    )
    input_manifest = json.loads(input_manifest_path.read_text(encoding="utf-8"))
    results: list[dict[str, Any]] = []
    for question_index, question in enumerate(questions):
        query = str(question["question"])
        selected = select_collapsed_nodes(
            scores[question_index],
            node_ids,
            token_counts,
            top_k=top_k,
            max_tokens=max_tokens,
        )
        retrieved: list[dict[str, Any]] = []
        for rank, node_index in enumerate(selected, start=1):
            node = nodes[node_index]
            retrieved.append(
                {
                    "rank": rank,
                    "node_id": node["node_id"],
                    "node_type": node["node_type"],
                    "layer": node["layer"],
                    "raptor_score": float(scores[question_index, node_index]),
                    "token_count": node["token_count"],
                    "children": node["children"],
                    "unit_id": node["unit_id"],
                    "document_type": node["document_type"],
                    "available_time": node["available_time"],
                    "source_document_id": node["source_document_id"],
                    "title": node["title"],
                    "provenance_locator": node["provenance_locator"],
                    "content": node["text"],
                }
            )
        answer_format, repaired = normalize_answer_format(question)
        results.append(
            {
                "sample_id": make_sample_id(company, quarter, query),
                "question_id": question.get("id"),
                "company": company,
                "source_quarter": quarter,
                "information_cutoff": input_manifest.get("graph_as_of"),
                "question": query,
                "category": question.get("category"),
                "answer_format": answer_format,
                "answer_format_repaired": repaired,
                "unit": question.get("unit", ""),
                "target_start": question.get("target_start"),
                "target_end": question.get("target_end"),
                "target_as_of_date": question.get("as_of_date"),
                "resolution_rule": question.get("resolution_rule", ""),
                "retrieval_method": "RAPTOR_collapsed_tree",
                "query": query,
                "tree_layers": int(tree_manifest["summary_layers"]),
                "candidate_nodes": len(nodes),
                "retrieval_max_tokens": max_tokens,
                "retrieval_top_k": top_k,
                "retrieved_tokens": sum(item["token_count"] for item in retrieved),
                "retrieved": retrieved,
            }
        )
    return results


def retrieve_all(
    cfg: dict[str, Any],
    company: str | None = None,
    quarter: str | None = None,
) -> list[dict[str, Any]]:
    model = _load_embedding_model(cfg)
    all_results: list[dict[str, Any]] = []
    pairs = filtered_pairs(cfg, company, quarter)
    for ordinal, (company_name, quarter_name) in enumerate(pairs, start=1):
        rows = retrieve_one_pair(cfg, model, company_name, quarter_name)
        all_results.extend(rows)
        print(
            f"[{ordinal}/{len(pairs)}] {company_name} {quarter_name}: "
            f"retrieved {len(rows)} questions",
            flush=True,
        )

    output_dir = Path(cfg["project"]["output_root"]) / "04_retrieval"
    if company or quarter:
        output_path = output_dir / (
            f"retrieval_results_{company or 'ALL'}_{quarter or 'ALL'}.jsonl"
        )
    else:
        output_path = output_dir / "retrieval_results.jsonl"
    write_jsonl(output_path, all_results)
    summary = {
        "status": "RETRIEVAL_COMPLETED",
        "output_path": str(output_path),
        "questions": len(all_results),
        "retrieved_nodes": sum(len(row["retrieved"]) for row in all_results),
        "retrieved_tokens": sum(row["retrieved_tokens"] for row in all_results),
        "leaf_nodes": sum(
            item["node_type"] == "leaf"
            for row in all_results
            for item in row["retrieved"]
        ),
        "summary_nodes": sum(
            item["node_type"] == "summary"
            for row in all_results
            for item in row["retrieved"]
        ),
        "answer_format_repairs": sum(
            bool(row["answer_format_repaired"]) for row in all_results
        ),
        "top_k": int(cfg["raptor"]["retrieval_approximate_top_k"]),
        "max_tokens": int(cfg["raptor"]["retrieval_max_tokens"]),
        "retrieval_method": "RAPTOR_collapsed_tree",
        "embedding_model": cfg["embedding"]["model_id"],
        "embedding_revision": cfg["embedding"]["revision"],
        "source_tree_summary_sha256": sha256_file(
            Path(cfg["project"]["output_root"]) / "03_trees" / "manifest.json"
        ),
    }
    write_json(output_path.with_suffix(".summary.json"), summary)
    return all_results
