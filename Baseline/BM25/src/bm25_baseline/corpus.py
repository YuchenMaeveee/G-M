from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .common import (
    is_available_by,
    read_jsonl,
    selected_pairs,
    sha256_file,
    sha256_text,
    write_json,
    write_jsonl,
)


def _graph_dir(cfg: dict[str, Any], company_cfg: dict[str, str], quarter: str) -> Path:
    return Path(cfg["project"]["quadgraph_root"]) / company_cfg["graph_folder"] / quarter


def _search_text(unit: dict[str, Any], document: dict[str, Any]) -> str:
    fields = [
        document.get("title"),
        unit.get("section_title"),
        unit.get("subsection_title"),
        unit.get("speaker_name"),
        unit.get("speaker_role"),
        unit.get("content"),
    ]
    return "\n".join(str(value).strip() for value in fields if value and str(value).strip())


def build_one_corpus(
    cfg: dict[str, Any], company_cfg: dict[str, str], quarter: str
) -> dict[str, Any]:
    company = company_cfg["name"]
    graph_dir = _graph_dir(cfg, company_cfg, quarter)
    corpus_cfg = cfg["corpus"]
    units_path = graph_dir / corpus_cfg["extraction_units_relative"]
    docs_path = graph_dir / corpus_cfg["document_nodes_relative"]
    if not units_path.exists() or not docs_path.exists():
        raise FileNotFoundError(f"Missing document layer for {company} {quarter}: {graph_dir}")

    units = sorted(read_jsonl(units_path), key=lambda row: str(row.get("unit_id", "")))
    documents = read_jsonl(docs_path)
    document_map = {str(row.get("node_id")): row for row in documents}
    cutoffs = sorted({str(row.get("graph_as_of")) for row in units if row.get("graph_as_of")})
    if len(cutoffs) != 1:
        raise ValueError(f"Expected one graph_as_of for {company} {quarter}, got {cutoffs}")
    graph_as_of = cutoffs[0]

    counters: Counter[str] = Counter()
    seen_unit_ids: set[str] = set()
    seen_hashes: set[str] = set()
    kept: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []

    for unit in units:
        counters["input_units"] += 1
        unit_id = str(unit.get("unit_id") or "")
        content = str(unit.get("content") or "").strip()
        available_time = unit.get("available_time")
        source_document_id = str(unit.get("source_document_id") or "")
        document = document_map.get(source_document_id, {})

        reason = None
        if not unit_id or unit_id in seen_unit_ids:
            reason = "MISSING_OR_DUPLICATE_UNIT_ID"
        elif not content:
            reason = "EMPTY_CONTENT"
        elif corpus_cfg.get("require_available_time", True) and not available_time:
            reason = "MISSING_AVAILABLE_TIME"
        elif available_time and not is_available_by(available_time, graph_as_of):
            reason = "AFTER_GRAPH_CUTOFF"
        elif document.get("eligible_for_quarter_training") is False:
            reason = "DOCUMENT_NOT_ELIGIBLE"

        content_hash = str(unit.get("content_sha256") or sha256_text(content))
        if (
            not reason
            and corpus_cfg.get("deduplicate_exact_content", True)
            and content_hash in seen_hashes
        ):
            reason = "EXACT_CONTENT_DUPLICATE"

        if reason:
            counters[f"excluded_{reason}"] += 1
            exclusions.append({"unit_id": unit_id, "reason": reason})
            continue

        seen_unit_ids.add(unit_id)
        seen_hashes.add(content_hash)
        search_text = _search_text(unit, document)
        record = {
            "unit_id": unit_id,
            "company": company,
            "quarter": quarter,
            "graph_as_of": graph_as_of,
            "available_time": available_time,
            "document_type": unit.get("document_type"),
            "source_document_id": source_document_id,
            "title": document.get("title", ""),
            "section_title": unit.get("section_title", ""),
            "subsection_title": unit.get("subsection_title", ""),
            "speaker_name": unit.get("speaker_name", ""),
            "speaker_role": unit.get("speaker_role", ""),
            "provenance_locator": unit.get("provenance_locator", ""),
            "content": content,
            "search_text": search_text,
            "content_sha256": content_hash,
        }
        kept.append(record)
        counters["kept_units"] += 1

    output_dir = Path(cfg["project"]["output_root"]) / "01_corpus" / company / quarter
    chunks_path = output_dir / "chunks.jsonl"
    write_jsonl(chunks_path, kept)
    write_jsonl(output_dir / "exclusions.jsonl", exclusions)
    audit = {
        "company": company,
        "quarter": quarter,
        "graph_as_of": graph_as_of,
        "source_units_path": str(units_path),
        "source_units_sha256": sha256_file(units_path),
        "source_documents_path": str(docs_path),
        "source_documents_sha256": sha256_file(docs_path),
        "output_chunks_path": str(chunks_path),
        "output_chunks_sha256": sha256_file(chunks_path),
        "counts": dict(sorted(counters.items())),
        "kept_by_document_type": dict(
            sorted(Counter(str(row.get("document_type")) for row in kept).items())
        ),
    }
    write_json(output_dir / "corpus_audit.json", audit)
    return audit


def build_corpora(
    cfg: dict[str, Any], company: str | None = None, quarter: str | None = None
) -> list[dict[str, Any]]:
    audits = [build_one_corpus(cfg, company_cfg, q) for company_cfg, q in selected_pairs(cfg, company, quarter)]
    summary_path = Path(cfg["project"]["output_root"]) / "01_corpus" / "corpus_summary.json"
    write_json(summary_path, audits)
    return audits

