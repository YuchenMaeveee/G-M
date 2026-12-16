from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import (
    forbidden_keys,
    is_available_by,
    read_jsonl,
    selected_pairs,
    sha256_file,
    write_json,
    write_jsonl,
)


def prepare_inputs(cfg: dict[str, Any]) -> dict[str, Any]:
    source_root = Path(cfg["project"]["shared_corpus_root"])
    output_root = Path(cfg["project"]["output_root"]) / "01_input"
    text_field = str(cfg["input"]["text_field"])
    pair_manifests: list[dict[str, Any]] = []
    total_documents = 0

    for company, quarter in selected_pairs(cfg):
        source_dir = source_root / company / quarter
        chunks_path = source_dir / str(cfg["input"]["chunks_filename"])
        audit_path = source_dir / str(cfg["input"]["corpus_audit_filename"])
        if not chunks_path.exists() or not audit_path.exists():
            raise FileNotFoundError(f"Missing frozen corpus files in {source_dir}")

        audit = __import__("json").loads(audit_path.read_text(encoding="utf-8-sig"))
        graph_as_of = audit.get("graph_as_of")
        if not graph_as_of:
            raise ValueError(f"Missing graph_as_of in {audit_path}")

        source_rows = read_jsonl(chunks_path)
        prepared: list[dict[str, Any]] = []
        for source_index, row in enumerate(source_rows):
            blocked = forbidden_keys(row)
            if blocked:
                raise ValueError(f"Forbidden keys in {chunks_path}: {blocked}")
            text = str(row.get(text_field) or "").strip()
            if not text:
                raise ValueError(f"Empty {text_field} at {chunks_path}:{source_index + 1}")
            if not is_available_by(row.get("available_time"), graph_as_of):
                raise ValueError(
                    f"Temporal leakage at {chunks_path}:{source_index + 1}"
                )
            prepared.append(
                {
                    "source_index": source_index,
                    "company": company,
                    "quarter": quarter,
                    "graph_as_of": graph_as_of,
                    "unit_id": row.get("unit_id"),
                    "source_document_id": row.get("source_document_id"),
                    "document_type": row.get("document_type"),
                    "available_time": row.get("available_time"),
                    "title": row.get("title"),
                    "provenance_locator": row.get("provenance_locator"),
                    "text": text,
                }
            )

        pair_dir = output_root / company / quarter
        documents_path = pair_dir / "documents.jsonl"
        write_jsonl(documents_path, prepared)
        manifest = {
            "company": company,
            "quarter": quarter,
            "graph_as_of": graph_as_of,
            "documents": len(prepared),
            "source_chunks_path": str(chunks_path),
            "source_chunks_sha256": sha256_file(chunks_path),
            "prepared_documents_path": str(documents_path),
            "prepared_documents_sha256": sha256_file(documents_path),
            "temporal_leakage_failures": 0,
            "forbidden_key_failures": 0,
        }
        write_json(pair_dir / "manifest.json", manifest)
        pair_manifests.append(manifest)
        total_documents += len(prepared)

    result = {
        "status": "INPUTS_PREPARED",
        "method": "RAPTOR",
        "company_quarters": len(pair_manifests),
        "documents": total_documents,
        "expected_company_quarters": int(
            cfg["experiment"]["expected_company_quarters"]
        ),
        "official_repository": cfg["raptor"]["official_repository"],
        "official_commit": cfg["raptor"]["official_commit"],
        "summarization_model": cfg["summarization_model"]["model_id"],
        "original_paper_summarization_model": cfg["summarization_model"][
            "original_paper_model"
        ],
        "model_substitution_reason": cfg["summarization_model"][
            "substitution_reason"
        ],
    }
    if len(pair_manifests) != result["expected_company_quarters"]:
        raise ValueError(
            f"Expected {result['expected_company_quarters']} corpora, "
            f"found {len(pair_manifests)}"
        )
    write_json(output_root / "manifest.json", result)
    return result

