from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .common import (
    assert_no_forbidden_keys,
    model_reference,
    normalize_answer_format,
    question_path,
    read_jsonl,
    selected_pairs,
    sha256_file,
    write_json,
    write_jsonl,
)
from .corpus import corpus_path


def format_query(instruction: str, question: str) -> str:
    return f"Instruct: {instruction.strip()}\nQuery: {question.strip()}"


def _check_device(cfg: dict[str, Any]) -> str:
    import torch

    model_cfg = cfg["qwen3_embedding"]
    device = str(model_cfg.get("device") or "cuda")
    if bool(model_cfg.get("require_cuda", True)) and not torch.cuda.is_available():
        raise RuntimeError(
            "Exact Qwen3-Embedding-8B encoding requires a CUDA GPU in this project. "
            "No model was downloaded. Run scripts/01_validate_inputs.py locally, then "
            "run the encoding stage on a CUDA server or cloud GPU."
        )
    return device


def load_embedding_model(cfg: dict[str, Any]):
    model_cfg = cfg["qwen3_embedding"]
    device = _check_device(cfg)
    offline = bool(model_cfg.get("local_files_only", False))
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        model_reference(model_cfg, "Qwen3 embedding model"),
        revision=str(model_cfg.get("revision") or "") or None,
        device=device,
        cache_folder=str(cfg["project"].get("hf_cache_root") or "") or None,
        local_files_only=offline,
        trust_remote_code=False,
    )
    model.max_seq_length = int(model_cfg["max_seq_length"])
    return model


def _storage_dtype(name: str):
    if name == "float16":
        return np.float16
    if name == "float32":
        return np.float32
    raise ValueError("storage_dtype must be float16 or float32")


def encode_pair(
    cfg: dict[str, Any], model: Any, company: str, quarter: str
) -> dict[str, Any]:
    model_cfg = cfg["qwen3_embedding"]
    source = corpus_path(cfg, company, quarter)
    documents = read_jsonl(source)
    questions_file = question_path(cfg, company, quarter, evaluation=False)
    questions = read_jsonl(questions_file)
    for row in documents:
        assert_no_forbidden_keys(row, str(source))
    for row in questions:
        assert_no_forbidden_keys(row, str(questions_file))

    text_field = str(cfg["corpus"]["text_field"])
    document_texts = [str(row[text_field]) for row in documents]
    instruction = str(model_cfg["query_instruction"])
    query_texts = [format_query(instruction, str(row["question"])) for row in questions]
    normalize = bool(model_cfg.get("normalize_embeddings", True))

    document_embeddings = model.encode(
        document_texts,
        batch_size=int(model_cfg["document_batch_size"]),
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    )
    query_embeddings = model.encode(
        query_texts,
        batch_size=int(model_cfg["query_batch_size"]),
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    )
    dtype = _storage_dtype(str(model_cfg["storage_dtype"]))
    document_embeddings = np.asarray(document_embeddings, dtype=dtype)
    query_embeddings = np.asarray(query_embeddings, dtype=dtype)

    output = Path(cfg["project"]["output_root"]) / "02_embeddings" / company / quarter
    output.mkdir(parents=True, exist_ok=True)
    documents_path = output / "documents.jsonl"
    queries_path = output / "queries.jsonl"
    document_embeddings_path = output / "document_embeddings.npy"
    query_embeddings_path = output / "query_embeddings.npy"
    write_jsonl(documents_path, documents)

    query_rows: list[dict[str, Any]] = []
    for index, row in enumerate(questions):
        answer_format, repaired = normalize_answer_format(row)
        query_rows.append(
            {
                "embedding_row": index,
                "question_id": row.get("id"),
                "question": row["question"],
                "category": row.get("category"),
                "answer_format": answer_format,
                "answer_format_repaired": repaired,
                "unit": row.get("unit", ""),
                "target_start": row.get("target_start"),
                "target_end": row.get("target_end"),
                "as_of_date": row.get("as_of_date"),
                "resolution_rule": row.get("resolution_rule", ""),
            }
        )
    write_jsonl(queries_path, query_rows)
    np.save(document_embeddings_path, document_embeddings, allow_pickle=False)
    np.save(query_embeddings_path, query_embeddings, allow_pickle=False)

    manifest = {
        "company": company,
        "quarter": quarter,
        "model_id": model_cfg["model_id"],
        "model_revision": model_cfg.get("revision"),
        "documents": len(documents),
        "queries": len(questions),
        "embedding_dimension": int(document_embeddings.shape[1]),
        "storage_dtype": str(document_embeddings.dtype),
        "normalized": normalize,
        "max_seq_length": int(model_cfg["max_seq_length"]),
        "query_instruction": instruction,
        "source_corpus_sha256": sha256_file(source),
        "questions_sha256": sha256_file(questions_file),
        "documents_sha256": sha256_file(documents_path),
        "queries_sha256": sha256_file(queries_path),
        "document_embeddings_sha256": sha256_file(document_embeddings_path),
        "query_embeddings_sha256": sha256_file(query_embeddings_path),
    }
    write_json(output / "manifest.json", manifest)
    return manifest


def encode_all(
    cfg: dict[str, Any], company: str | None = None, quarter: str | None = None
) -> list[dict[str, Any]]:
    pairs = selected_pairs(cfg, company, quarter)
    resume = bool(cfg["experiment"].get("resume_existing", False))
    rows: list[dict[str, Any]] = []
    pending: list[tuple[str, str]] = []
    output_root = Path(cfg["project"]["output_root"]) / "02_embeddings"
    model_cfg = cfg["qwen3_embedding"]

    for company_name, quarter_name in pairs:
        pair_root = output_root / company_name / quarter_name
        manifest_path = pair_root / "manifest.json"
        required = [
            pair_root / "documents.jsonl",
            pair_root / "queries.jsonl",
            pair_root / "document_embeddings.npy",
            pair_root / "query_embeddings.npy",
        ]
        existing: dict[str, Any] | None = None
        if resume and manifest_path.exists() and all(path.exists() for path in required):
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            source = corpus_path(cfg, company_name, quarter_name)
            questions_file = question_path(cfg, company_name, quarter_name, evaluation=False)
            valid = (
                existing.get("model_id") == model_cfg["model_id"]
                and existing.get("model_revision") == model_cfg.get("revision")
                and existing.get("source_corpus_sha256") == sha256_file(source)
                and existing.get("questions_sha256") == sha256_file(questions_file)
            )
            if valid:
                documents_array = np.load(required[2], mmap_mode="r", allow_pickle=False)
                queries_array = np.load(required[3], mmap_mode="r", allow_pickle=False)
                valid = (
                    documents_array.ndim == 2
                    and queries_array.ndim == 2
                    and documents_array.shape[0] == int(existing.get("documents", -1))
                    and queries_array.shape[0] == int(existing.get("queries", -1))
                    and documents_array.shape[1] == queries_array.shape[1]
                    and documents_array.shape[1] == int(existing.get("embedding_dimension", -1))
                )
        if existing is not None and valid:
            rows.append({**existing, "run_status": "REUSED"})
        else:
            pending.append((company_name, quarter_name))

    if pending:
        model = load_embedding_model(cfg)
        for company_name, quarter_name in pending:
            rows.append(
                {
                    **encode_pair(cfg, model, company_name, quarter_name),
                    "run_status": "ENCODED",
                }
            )
    order = {pair: index for index, pair in enumerate(pairs)}
    rows.sort(key=lambda row: order[(str(row["company"]), str(row["quarter"]))])
    write_json(
        output_root / "manifest.json",
        {
            "company_quarters": len(rows),
            "documents": sum(int(row["documents"]) for row in rows),
            "queries": sum(int(row["queries"]) for row in rows),
            "model_id": cfg["qwen3_embedding"]["model_id"],
            "encoded_this_run": sum(row["run_status"] == "ENCODED" for row in rows),
            "reused_this_run": sum(row["run_status"] == "REUSED" for row in rows),
        },
    )
    return rows
