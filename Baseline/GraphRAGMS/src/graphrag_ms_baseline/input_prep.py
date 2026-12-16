from __future__ import annotations

import json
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


def prepare_inputs(
    cfg: dict[str, Any],
    *,
    company: str | None = None,
    quarter: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    if limit is not None and limit < 1:
        raise ValueError("--limit must be at least 1")

    source_root = Path(cfg["project"]["shared_corpus_root"])
    output_root = Path(cfg["project"]["output_root"]) / "01_input"
    text_field = str(cfg["input"]["text_field"])
    pairs = selected_pairs(cfg, company=company, quarter=quarter)
    if limit is not None:
        pairs = pairs[:limit]

    pair_manifests: list[dict[str, Any]] = []
    total_documents = 0

    for pair_index, (pair_company, pair_quarter) in enumerate(pairs, start=1):
        source_dir = source_root / pair_company / pair_quarter
        chunks_path = source_dir / str(cfg["input"]["chunks_filename"])
        audit_path = source_dir / str(cfg["input"]["corpus_audit_filename"])
        if not chunks_path.exists() or not audit_path.exists():
            raise FileNotFoundError(f"Missing frozen corpus files in {source_dir}")

        audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))
        graph_as_of = audit.get("graph_as_of")
        if not graph_as_of:
            raise ValueError(f"Missing graph_as_of in {audit_path}")

        prepared: list[dict[str, Any]] = []
        for source_index, row in enumerate(read_jsonl(chunks_path)):
            blocked = forbidden_keys(row)
            if blocked:
                raise ValueError(f"Forbidden keys in {chunks_path}: {blocked}")
            text = str(row.get(text_field) or "").strip()
            if not text:
                raise ValueError(
                    f"Empty {text_field} at {chunks_path}:{source_index + 1}"
                )
            if not is_available_by(row.get("available_time"), graph_as_of):
                raise ValueError(
                    f"Temporal leakage at {chunks_path}:{source_index + 1}"
                )

            unit_id = str(row.get("unit_id") or "").strip()
            if not unit_id:
                raise ValueError(f"Missing unit_id at {chunks_path}:{source_index + 1}")
            prepared.append(
                {
                    "id": unit_id,
                    "title": str(row.get("title") or unit_id),
                    "text": text,
                    "creation_date": row.get("available_time"),
                    "company": pair_company,
                    "quarter": pair_quarter,
                    "graph_as_of": graph_as_of,
                    "document_type": row.get("document_type"),
                    "source_document_id": row.get("source_document_id"),
                    "provenance_locator": row.get("provenance_locator"),
                    "source_index": source_index,
                }
            )

        pair_dir = output_root / pair_company / pair_quarter
        documents_path = pair_dir / "input" / "documents.jsonl"
        write_jsonl(documents_path, prepared)
        manifest = {
            "company": pair_company,
            "quarter": pair_quarter,
            "graph_as_of": graph_as_of,
            "documents": len(prepared),
            "graphrag_input_type": "jsonl",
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
        print(
            f"[{pair_index}/{len(pairs)}] {pair_company} {pair_quarter}: "
            f"OK ({len(prepared)} documents)"
        )

    expected = int(cfg["experiment"]["expected_company_quarters"])
    result = {
        "status": "INPUTS_PREPARED" if len(pair_manifests) == expected else "PARTIAL",
        "method": "GraphRAGMS",
        "implementation": cfg["graphrag"]["implementation"],
        "graphrag_version": cfg["graphrag"]["package_version"],
        "company_quarters": len(pair_manifests),
        "documents": total_documents,
        "expected_company_quarters": expected,
        "api_calls": 0,
    }
    if company is None and quarter is None and limit is None:
        if len(pair_manifests) != expected:
            raise ValueError(
                f"Expected {expected} corpora, found {len(pair_manifests)}"
            )
        write_json(output_root / "manifest.json", result)
    return result
