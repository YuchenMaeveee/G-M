from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import (
    assert_no_forbidden_keys,
    is_available_by,
    question_path,
    read_jsonl,
    selected_pairs,
    sha256_file,
    write_json,
)


def corpus_path(cfg: dict[str, Any], company: str, quarter: str) -> Path:
    return (
        Path(cfg["project"]["shared_corpus_root"])
        / company
        / quarter
        / cfg["corpus"]["chunks_filename"]
    )


def validate_pair(cfg: dict[str, Any], company: str, quarter: str) -> dict[str, Any]:
    path = corpus_path(cfg, company, quarter)
    if not path.exists():
        raise FileNotFoundError(f"Frozen corpus is missing: {path}")
    chunks = read_jsonl(path)
    if not chunks:
        raise ValueError(f"Frozen corpus is empty: {path}")

    seen: set[str] = set()
    document_types: dict[str, int] = {}
    for row in chunks:
        assert_no_forbidden_keys(row, str(path))
        unit_id = str(row.get("unit_id") or "").strip()
        text = str(row.get(cfg["corpus"]["text_field"]) or "").strip()
        if not unit_id or not text:
            raise ValueError(f"Missing unit_id/search_text in {path}")
        if unit_id in seen:
            raise ValueError(f"Duplicate unit_id in {path}: {unit_id}")
        seen.add(unit_id)
        if str(row.get("company")) != company or str(row.get("quarter")) != quarter:
            raise ValueError(f"Corpus scope mismatch for {unit_id}")
        if not is_available_by(row.get("available_time"), row.get("graph_as_of")):
            raise ValueError(f"Future information found in frozen corpus: {unit_id}")
        kind = str(row.get("document_type") or "UNKNOWN")
        document_types[kind] = document_types.get(kind, 0) + 1

    questions_file = question_path(cfg, company, quarter, evaluation=False)
    if not questions_file.exists():
        raise FileNotFoundError(f"Model-input questions are missing: {questions_file}")
    questions = read_jsonl(questions_file)
    expected = int(cfg["experiment"]["expected_questions_per_company_quarter"])
    if len(questions) != expected:
        raise ValueError(f"Expected {expected} questions in {questions_file}, found {len(questions)}")
    for row in questions:
        assert_no_forbidden_keys(row, str(questions_file))

    return {
        "company": company,
        "quarter": quarter,
        "corpus_path": str(path),
        "corpus_sha256": sha256_file(path),
        "units": len(chunks),
        "document_types": document_types,
        "questions_path": str(questions_file),
        "questions_sha256": sha256_file(questions_file),
        "questions": len(questions),
        "contract": cfg["experiment"]["corpus_contract"],
    }


def validate_inputs(
    cfg: dict[str, Any], company: str | None = None, quarter: str | None = None
) -> list[dict[str, Any]]:
    rows = [
        validate_pair(cfg, company_name, quarter_name)
        for company_name, quarter_name in selected_pairs(cfg, company, quarter)
    ]
    output = Path(cfg["project"]["output_root"]) / "01_input_audit"
    for row in rows:
        write_json(output / row["company"] / row["quarter"] / "manifest.json", row)
    summary = {
        "company_quarters": len(rows),
        "units": sum(int(row["units"]) for row in rows),
        "questions": sum(int(row["questions"]) for row in rows),
        "contract": cfg["experiment"]["corpus_contract"],
    }
    write_json(output / "manifest.json", summary)
    return rows
