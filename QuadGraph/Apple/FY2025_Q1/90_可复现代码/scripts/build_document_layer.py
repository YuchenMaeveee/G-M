from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import docx
import pypdf
from docx import Document
from pypdf import PdfReader


PROJECT_ROOT = Path(r"D:\G-M\outputs\Apple_QuadGraph\FY2025_Q1")
DEFAULT_CONFIG = PROJECT_ROOT / "00_配置与说明" / "document_layer_config.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "04_统一文档层"


CSV_FIELDS = [
    "node_id",
    "layer",
    "node_type",
    "company_id",
    "ticker",
    "company_name",
    "quarter_id",
    "fiscal_year",
    "fiscal_quarter",
    "document_type",
    "title",
    "document_date",
    "publication_datetime",
    "period_start",
    "period_end",
    "available_time",
    "graph_as_of",
    "source_name",
    "source_domain",
    "source_format",
    "source_path",
    "source_url",
    "source_record_id",
    "filing_accession",
    "transcript_id",
    "temporal_role",
    "primary_fiscal_quarter",
    "eligible_for_quarter_training",
    "news_temporal_scope",
    "content_char_count",
    "content_sha256",
    "source_file_sha256",
    "extraction_method",
    "provenance_locator",
    "review_status",
    "dataset_version",
    "text_preview",
]


SPEAKER_NAMES = sorted(
    [
        "Sreekrishnan Sankarnarayanan",
        "Suhasini Chandramouli",
        "Benjamin Reitzes",
        "Richard Kramer",
        "Samik Chatterjee",
        "Aaron Rakers",
        "Timothy Cook",
        "Kevan Parekh",
        "Erik Woodring",
        "Michael Ng",
        "Amit Daryanani",
        "Wamsi Mohan",
        "David Vogt",
        "Operator",
    ],
    key=len,
    reverse=True,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def clean_multiline(value: str) -> str:
    value = value.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in value.split("\n")]
    output: list[str] = []
    blank = False
    for line in lines:
        if line:
            output.append(line)
            blank = False
        elif output and not blank:
            output.append("")
            blank = True
    return "\n".join(output).strip()


def compact_preview(value: str, limit: int = 260) -> str:
    return re.sub(r"\s+", " ", value).strip()[:limit]


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    temp.replace(path)
    return count


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            output = {field: row.get(field, "") for field in CSV_FIELDS}
            writer.writerow(output)
            count += 1
    temp.replace(path)
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
    return rows


def split_text_offsets(
    text: str,
    *,
    target_chars: int,
    max_chars: int,
    overlap_chars: int,
    minimum_chars: int,
) -> list[tuple[int, int, str]]:
    if target_chars <= 0 or max_chars < target_chars:
        raise ValueError("Chunk sizes must satisfy 0 < target_chars <= max_chars")
    if overlap_chars < 0 or overlap_chars >= target_chars:
        raise ValueError("overlap_chars must be non-negative and below target_chars")
    text_length = len(text)
    if not text.strip():
        return []
    chunks: list[tuple[int, int, str]] = []
    start = 0
    while start < text_length:
        while start < text_length and text[start].isspace():
            start += 1
        if start >= text_length:
            break
        if text_length - start <= max_chars:
            end = text_length
        else:
            soft_end = min(text_length, start + target_chars)
            hard_end = min(text_length, start + max_chars)
            forward = text[soft_end:hard_end]
            match = re.search(r"(?:\n\n|(?<=[.!?])\s+|\n)", forward)
            if match:
                end = soft_end + match.end()
            else:
                backward = text[start + minimum_chars : soft_end]
                matches = list(re.finditer(r"(?:\n\n|(?<=[.!?])\s+|\n|\s+)", backward))
                end = start + minimum_chars + matches[-1].end() if matches else hard_end
        raw = text[start:end]
        left_trim = len(raw) - len(raw.lstrip())
        right_trimmed = raw.rstrip()
        actual_start = start + left_trim
        actual_end = start + len(right_trimmed)
        chunk = text[actual_start:actual_end]
        if len(chunk) >= minimum_chars or not chunks:
            chunks.append((actual_start, actual_end, chunk))
        if end >= text_length:
            break
        next_start = max(start + 1, end - overlap_chars)
        whitespace = re.search(r"\s+", text[next_start : min(end + 1, text_length)])
        if whitespace:
            next_start += whitespace.end()
        start = next_start
    return chunks


def common_metadata(config: dict[str, Any]) -> dict[str, Any]:
    company = config["company"]
    quarter = config["quarter"]
    return {
        "layer": "DOCUMENT",
        "company_id": company["company_id"],
        "ticker": company["ticker"],
        "company_name": company["name"],
        "quarter_id": quarter["quarter_id"],
        "fiscal_year": quarter["fiscal_year"],
        "fiscal_quarter": quarter["fiscal_quarter"],
        "period_start": quarter["period_start"],
        "period_end": quarter["period_end"],
        "graph_as_of": quarter["graph_as_of"],
        "dataset_version": config["dataset_version"],
    }


def build_content(blocks: list[tuple[str, str]]) -> tuple[str, dict[str, tuple[int, int]]]:
    parts: list[str] = []
    offsets: dict[str, tuple[int, int]] = {}
    cursor = 0
    for index, (key, block) in enumerate(blocks):
        if index:
            parts.append("\n\n")
            cursor += 2
        start = cursor
        parts.append(block)
        cursor += len(block)
        offsets[key] = (start, cursor)
    return "".join(parts), offsets


def sec_section(page_number: int, text: str) -> str:
    if page_number <= 2:
        return "Cover and filing information"
    if page_number == 3:
        return "Table of contents"
    if 4 <= page_number <= 8:
        return "Part I Item 1 Financial statements"
    if 9 <= page_number <= 15:
        return "Part I Item 1 Notes to financial statements"
    if 16 <= page_number <= 21:
        return "Part I Item 2 Management discussion and analysis"
    if page_number == 22:
        return "Part I Items 2 to 4"
    if page_number == 23:
        return "Part II Item 1 Legal proceedings"
    if 24 <= page_number <= 25:
        return "Part II Item 1A Risk factors"
    if 26 <= page_number <= 27:
        return "Part II Items 2 to 6"
    return "Signature"


def first_subsection(text: str) -> str:
    for line in (line.strip() for line in text.splitlines()):
        if not line or line.startswith("Apple Inc. |"):
            continue
        if len(line) <= 150:
            return line
    return ""


def unit_base(node: dict[str, Any]) -> dict[str, Any]:
    return {
        "artifact_type": "EXTRACTION_UNIT",
        "is_graph_node": False,
        "source_document_id": node["node_id"],
        "company_id": node["company_id"],
        "quarter_id": node["quarter_id"],
        "document_type": node["document_type"],
        "available_time": node["available_time"],
        "graph_as_of": node["graph_as_of"],
        "dataset_version": node["dataset_version"],
    }


def build_sec_document(
    config: dict[str, Any], source_hash: str
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    source = config["sources"]["sec_10q"]
    path = Path(source["path"])
    reader = PdfReader(str(path))
    page_blocks: list[tuple[str, str]] = []
    page_texts: dict[int, str] = {}
    blank_pages: list[int] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = clean_multiline(page.extract_text() or "")
        page_texts[page_number] = text
        if not text:
            blank_pages.append(page_number)
            block = f"[PDF_PAGE_{page_number:03d}]\n[BLANK PAGE]"
        else:
            block = f"[PDF_PAGE_{page_number:03d}]\n{text}"
        page_blocks.append((f"page:{page_number}", block))
    content, page_offsets = build_content(page_blocks)
    common = common_metadata(config)
    form_type = source["form_type"]
    sec_document_type = "SEC_10K" if form_type == "10-K" else "SEC_10Q"
    period_label = "fiscal year" if form_type == "10-K" else "fiscal quarter"
    unit_form = "10K" if form_type == "10-K" else "10Q"
    node = {
        **common,
        "node_id": source["document_id"],
        "node_type": "SECReport",
        "document_type": sec_document_type,
        "title": f"Apple Inc. Form {form_type} for the {period_label} ended {config['quarter']['period_end']}",
        "document_date": source["filing_date"],
        "publication_datetime": source["filing_date"],
        "available_time": source["filing_date"],
        "source_name": "U.S. Securities and Exchange Commission filing",
        "source_domain": "sec.gov",
        "source_format": "PDF",
        "source_path": str(path),
        "source_url": "",
        "source_record_id": source["accession_number"],
        "filing_accession": source["accession_number"],
        "transcript_id": "",
        "temporal_role": "EARNINGS_DISCLOSURE",
        "content": content,
        "content_char_count": len(content),
        "content_sha256": sha256_text(content),
        "source_file_sha256": source_hash,
        "extraction_method": f"pypdf {pypdf.__version__} page text extraction",
        "provenance_locator": f"PDF pages 1-{len(reader.pages)}",
        "review_status": "SOURCE_AND_PERIOD_VERIFIED",
        "text_preview": compact_preview(content),
        "source_metadata": {
            "form_type": source["form_type"],
            "filing_date": source["filing_date"],
            "period_end": config["quarter"]["period_end"],
            "page_count": len(reader.pages),
            "blank_pages": blank_pages,
        },
    }
    chunk_cfg = config["chunking"]["sec_10q"]
    units: list[dict[str, Any]] = []
    unit_index = 0
    for page_number, page_text in page_texts.items():
        if not page_text:
            continue
        page_block_start = page_offsets[f"page:{page_number}"][0]
        marker_length = len(f"[PDF_PAGE_{page_number:03d}]\n")
        for local_index, (start, end, chunk) in enumerate(
            split_text_offsets(page_text, **chunk_cfg), start=1
        ):
            unit_index += 1
            unit_id = f"UNIT:AAPL:FY2025Q1:{unit_form}:P{page_number:03d}:C{local_index:03d}"
            units.append(
                {
                    **unit_base(node),
                    "unit_id": unit_id,
                    "unit_index": unit_index,
                    "chunk_method": "PDF_PAGE_TEXT_WINDOW",
                    "section_title": sec_section(page_number, page_text),
                    "subsection_title": first_subsection(page_text),
                    "speaker_name": "",
                    "speaker_role": "",
                    "speaker_group": "",
                    "qa_round": "",
                    "page_start": page_number,
                    "page_end": page_number,
                    "paragraph_start": "",
                    "paragraph_end": "",
                    "document_char_start": page_block_start + marker_length + start,
                    "document_char_end": page_block_start + marker_length + end,
                    "source_local_char_start": start,
                    "source_local_char_end": end,
                    "content": chunk,
                    "content_char_count": len(chunk),
                    "content_sha256": sha256_text(chunk),
                    "provenance_locator": (
                        f"PDF page {page_number}; page-text characters {start}-{end}"
                    ),
                }
            )
    details = {"page_count": len(reader.pages), "blank_pages": blank_pages}
    return node, units, details


def parse_speaker_turn(text: str) -> tuple[str, str, str, str]:
    text = clean_multiline(text)
    for name in SPEAKER_NAMES:
        if text.startswith(name + " ") or text.startswith(name + "\n") or text == name:
            remainder = text[len(name) :].strip()
            if name == "Operator":
                return name, "Conference call operator", "Operator", remainder
            group = ""
            role = ""
            body = remainder
            match = re.match(r"(.+?)\s+(Executives|Analysts)\s+(.*)", remainder, flags=re.DOTALL)
            if match:
                role, group, body = match.groups()
            return name, role.strip(), group.strip(), body.strip()
    return "", "", "", text


def build_ecc_document(
    config: dict[str, Any], source_hash: str
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    source = config["sources"]["ecc"]
    path = Path(source["path"])
    document = Document(str(path))
    paragraph_texts = [clean_multiline(p.text) for p in document.paragraphs]
    try:
        start_index = paragraph_texts.index(source["target_heading"])
    except ValueError as exc:
        raise ValueError(f"ECC target heading not found: {source['target_heading']}") from exc
    if source.get("next_heading"):
        try:
            end_index = paragraph_texts.index(source["next_heading"], start_index + 1)
        except ValueError as exc:
            raise ValueError(f"ECC next heading not found: {source['next_heading']}") from exc
    else:
        end_index = len(paragraph_texts)
    selected: list[tuple[str, str]] = []
    for index in range(start_index, end_index):
        text = paragraph_texts[index]
        if text:
            selected.append((f"paragraph:{index}", text))
    content, offsets = build_content(selected)
    metadata_text = "\n".join(
        paragraph_texts[index] for index in range(start_index, min(end_index, start_index + 4))
    )
    for required_value in (
        source["transcript_id"],
        source["keydev_id"],
        source["event_time_utc"].replace("T", " ").replace(":00Z", ""),
        source["transcript_created_utc"].replace("T", " ").replace("Z", ""),
    ):
        if required_value not in metadata_text:
            raise ValueError(f"ECC metadata mismatch; missing {required_value!r}")
    common = common_metadata(config)
    node = {
        **common,
        "node_id": source["document_id"],
        "node_type": "EarningsCall",
        "document_type": "EARNINGS_CALL",
        "title": f"{config['company']['name']} {config['quarter']['fiscal_quarter']} FY{config['quarter']['fiscal_year']} earnings conference call",
        "document_date": source["event_time_utc"][:10],
        "publication_datetime": source["event_time_utc"],
        "available_time": source["transcript_created_utc"],
        "source_name": "Existing ECC transcript corpus",
        "source_domain": "",
        "source_format": "DOCX",
        "source_path": str(path),
        "source_url": "",
        "source_record_id": source["transcript_id"],
        "filing_accession": "",
        "transcript_id": source["transcript_id"],
        "temporal_role": "EARNINGS_DISCLOSURE",
        "content": content,
        "content_char_count": len(content),
        "content_sha256": sha256_text(content),
        "source_file_sha256": source_hash,
        "extraction_method": f"python-docx {docx.__version__} paragraph extraction",
        "provenance_locator": f"DOCX paragraphs {start_index}-{end_index - 1}",
        "review_status": "SOURCE_AND_PERIOD_VERIFIED",
        "text_preview": compact_preview(content),
        "source_metadata": {
            "event_time_utc": source["event_time_utc"],
            "transcript_created_utc": source["transcript_created_utc"],
            "available_time_basis": config["policy"]["ecc_available_time_basis"],
            "transcript_id": source["transcript_id"],
            "keydev_id": source["keydev_id"],
            "source_paragraph_start": start_index,
            "source_paragraph_end": end_index - 1,
        },
    }
    chunk_cfg = config["chunking"]["ecc"]
    units: list[dict[str, Any]] = []
    phase = ""
    qa_round = 0
    unit_index = 0
    for paragraph_index in range(start_index, end_index):
        paragraph = document.paragraphs[paragraph_index]
        text = paragraph_texts[paragraph_index]
        if not text:
            continue
        if paragraph.style.name.startswith("Heading 2"):
            phase = text
            continue
        if paragraph.style.name != "Transcript Body":
            continue
        speaker, role, group, body = parse_speaker_turn(text)
        if phase == "Questions and Answers" and speaker == "Operator" and re.search(
            r"\b(first|next|last) question\b", body, flags=re.IGNORECASE
        ):
            qa_round += 1
        paragraph_start = offsets[f"paragraph:{paragraph_index}"][0]
        body_offset = text.find(body) if body else 0
        body_offset = max(body_offset, 0)
        for local_index, (start, end, chunk) in enumerate(
            split_text_offsets(body or text, **chunk_cfg), start=1
        ):
            unit_index += 1
            unit_id = (
                f"UNIT:AAPL:FY2025Q1:ECC:P{paragraph_index:04d}:C{local_index:03d}"
            )
            units.append(
                {
                    **unit_base(node),
                    "unit_id": unit_id,
                    "unit_index": unit_index,
                    "chunk_method": "DOCX_SPEAKER_TURN_WINDOW",
                    "section_title": phase,
                    "subsection_title": "",
                    "speaker_name": speaker,
                    "speaker_role": role,
                    "speaker_group": group,
                    "qa_round": qa_round if phase == "Questions and Answers" else "",
                    "page_start": "",
                    "page_end": "",
                    "paragraph_start": paragraph_index,
                    "paragraph_end": paragraph_index,
                    "document_char_start": paragraph_start + body_offset + start,
                    "document_char_end": paragraph_start + body_offset + end,
                    "source_local_char_start": start,
                    "source_local_char_end": end,
                    "content": chunk,
                    "content_char_count": len(chunk),
                    "content_sha256": sha256_text(chunk),
                    "provenance_locator": (
                        f"DOCX paragraph {paragraph_index}; {phase}; "
                        f"speaker {speaker or 'unparsed'}; characters {start}-{end}"
                    ),
                }
            )
    details = {
        "source_paragraph_start": start_index,
        "source_paragraph_end": end_index - 1,
        "selected_nonempty_paragraphs": len(selected),
        "qa_rounds": qa_round,
    }
    return node, units, details


def build_news_documents(
    config: dict[str, Any], source_hash: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    source = config["sources"]["news"]
    path = Path(source["path"])
    rows = read_jsonl(path)
    expected = int(source["expected_nodes"])
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} final news rows, found {len(rows)}")
    common = common_metadata(config)
    chunk_cfg = config["chunking"]["news"]
    nodes: list[dict[str, Any]] = []
    units: list[dict[str, Any]] = []
    for row in rows:
        if row.get("selection_status") not in {"FINAL_KEEP", "FINAL_KEEP_HIGH_PRECISION"}:
            raise ValueError(f"News node is not an accepted final record: {row.get('node_id')}")
        content = clean_multiline(str(row.get("content", "")))
        if not content:
            raise ValueError(f"News node has no content: {row.get('node_id')}")
        node = {
            **common,
            "node_id": row["node_id"],
            "node_type": "NewsDocument",
            "document_type": "NEWS",
            "title": row["title"],
            "document_date": row["publication_date"],
            "publication_datetime": row["publication_datetime"],
            "available_time": row["available_time"],
            "source_name": row.get("source", ""),
            "source_domain": row.get("source_domain", ""),
            "source_format": "JSONL_RECORD",
            "source_path": str(path),
            "source_url": row.get("url", ""),
            "source_record_id": row.get("raw_news_id", ""),
            "filing_accession": "",
            "transcript_id": "",
            "temporal_role": row.get("temporal_role", ""),
            "primary_fiscal_quarter": row.get("primary_fiscal_quarter", ""),
            "eligible_for_quarter_training": row.get("eligible_for_quarter_training", ""),
            "news_temporal_scope": row.get("news_temporal_scope", ""),
            "content": content,
            "content_char_count": len(content),
            "content_sha256": sha256_text(content),
            "source_file_sha256": source_hash,
            "extraction_method": "Retained full text from finalized news JSONL",
            "provenance_locator": f"JSONL node_id {row['node_id']}",
            "review_status": row.get("review_status", ""),
            "text_preview": compact_preview(content),
            "source_metadata": {
                "raw_news_id": row.get("raw_news_id", ""),
                "original_row_number": row.get("original_row_number", ""),
                "candidate_route": row.get("candidate_route", ""),
                "candidate_event_types": row.get("candidate_event_types", []),
                "source_class": row.get("source_class", ""),
                "relevance_tier": row.get("relevance_tier", ""),
                "fact_verification_required": row.get("fact_verification_required", False),
                "upstream_text_sha256": row.get("text_sha256", ""),
                "description": row.get("description", ""),
            },
        }
        nodes.append(node)
        for local_index, (start, end, chunk) in enumerate(
            split_text_offsets(content, **chunk_cfg), start=1
        ):
            units.append(
                {
                    **unit_base(node),
                    "unit_id": f"UNIT:{row['node_id']}:C{local_index:03d}",
                    "unit_index": local_index,
                    "chunk_method": "NEWS_ARTICLE_TEXT_WINDOW",
                    "section_title": "Article body",
                    "subsection_title": "",
                    "speaker_name": "",
                    "speaker_role": "",
                    "speaker_group": "",
                    "qa_round": "",
                    "page_start": "",
                    "page_end": "",
                    "paragraph_start": "",
                    "paragraph_end": "",
                    "document_char_start": start,
                    "document_char_end": end,
                    "source_local_char_start": start,
                    "source_local_char_end": end,
                    "content": chunk,
                    "content_char_count": len(chunk),
                    "content_sha256": sha256_text(chunk),
                    "provenance_locator": (
                        f"JSONL node_id {row['node_id']}; article characters {start}-{end}"
                    ),
                }
            )
    details = {
        "news_nodes": len(nodes),
        "temporal_role_counts": dict(Counter(node["temporal_role"] for node in nodes)),
    }
    return nodes, units, details


def validate(
    config: dict[str, Any],
    nodes: list[dict[str, Any]],
    units: list[dict[str, Any]],
    sec_details: dict[str, Any],
    ecc_details: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    expected_documents = int(config["sources"]["news"]["expected_nodes"]) + 2
    node_ids = [str(node.get("node_id", "")) for node in nodes]
    unit_ids = [str(unit.get("unit_id", "")) for unit in units]
    node_types = Counter(str(node.get("document_type", "")) for node in nodes)
    if len(nodes) != expected_documents:
        errors.append(f"Expected {expected_documents} document nodes, found {len(nodes)}")
    if len(set(node_ids)) != len(node_ids) or not all(node_ids):
        errors.append("Document node IDs are blank or non-unique")
    if len(set(unit_ids)) != len(unit_ids) or not all(unit_ids):
        errors.append("Extraction unit IDs are blank or non-unique")
    expected_news = int(config["sources"]["news"]["expected_nodes"])
    expected_sec_type = "SEC_10K" if config["sources"]["sec_10q"]["form_type"] == "10-K" else "SEC_10Q"
    if node_types != Counter({"NEWS": expected_news, expected_sec_type: 1, "EARNINGS_CALL": 1}):
        errors.append(f"Unexpected document type counts: {dict(node_types)}")
    if any(node.get("layer") != "DOCUMENT" for node in nodes):
        errors.append("At least one document does not belong to the DOCUMENT layer")
    if any(not node.get("content") for node in nodes):
        errors.append("At least one document has empty content")
    if any(unit.get("is_graph_node") is not False for unit in units):
        errors.append("At least one extraction unit is incorrectly marked as a graph node")
    valid_node_ids = set(node_ids)
    if any(unit.get("source_document_id") not in valid_node_ids for unit in units):
        errors.append("At least one extraction unit references an unknown document")
    unit_sources = Counter(str(unit.get("source_document_id", "")) for unit in units)
    missing_units = sorted(node_id for node_id in node_ids if unit_sources[node_id] == 0)
    if missing_units:
        errors.append(f"Documents without extraction units: {missing_units}")
    graph_as_of = config["quarter"]["graph_as_of"]
    future_nodes = [
        node["node_id"]
        for node in nodes
        if str(node.get("available_time", ""))[:10] > graph_as_of
    ]
    if future_nodes:
        errors.append(f"Documents available after graph_as_of: {future_nodes}")
    expected_pages = int(config["sources"]["sec_10q"].get("expected_page_count", 0))
    if expected_pages and sec_details.get("page_count") != expected_pages:
        errors.append(f"Expected {expected_pages} SEC PDF pages, found {sec_details.get('page_count')}")
    if sec_details.get("blank_pages"):
        warnings.append(
            "SEC PDF contains visually verified blank pages: "
            + ", ".join(map(str, sec_details["blank_pages"]))
        )
    expected_heading = int(config["sources"]["ecc"].get("expected_heading_paragraph", -1))
    if expected_heading >= 0 and ecc_details.get("source_paragraph_start") != expected_heading:
        warnings.append(
            "ECC Q3 heading paragraph differs from the current source baseline: "
            f"{ecc_details.get('source_paragraph_start')}"
        )
    max_chars = {
        kind: int(config["chunking"][kind]["max_chars"])
        for kind in ("sec_10q", "ecc", "news")
    }
    doc_to_limit = {
        expected_sec_type: max_chars["sec_10q"],
        "EARNINGS_CALL": max_chars["ecc"],
        "NEWS": max_chars["news"],
    }
    oversized = [
        unit["unit_id"]
        for unit in units
        if int(unit["content_char_count"]) > doc_to_limit[unit["document_type"]]
    ]
    if oversized:
        errors.append(f"Extraction units exceed configured maximum: {oversized[:10]}")
    return {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "warnings": warnings,
        "checks": {
            "expected_document_nodes": expected_documents,
            "actual_document_nodes": len(nodes),
            "unique_document_node_ids": len(set(node_ids)),
            "document_type_counts": dict(sorted(node_types.items())),
            "extraction_units": len(units),
            "unique_extraction_unit_ids": len(set(unit_ids)),
            "documents_with_units": len(unit_sources),
            "future_nodes_after_graph_as_of": len(future_nodes),
            "chunks_are_graph_nodes": False,
            "sec_pdf_pages": sec_details.get("page_count"),
            "sec_blank_pages": sec_details.get("blank_pages"),
            "ecc_source_paragraph_range": [
                ecc_details.get("source_paragraph_start"),
                ecc_details.get("source_paragraph_end"),
            ],
            "ecc_qa_rounds": ecc_details.get("qa_rounds"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Apple FY2025 Q1 Document layer")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    source_paths = {
        name: Path(details["path"])
        for name, details in config["sources"].items()
    }
    missing = [str(path) for path in source_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing source files: {missing}")
    source_hashes = {name: sha256_file(path) for name, path in source_paths.items()}

    sec_node, sec_units, sec_details = build_sec_document(config, source_hashes["sec_10q"])
    ecc_node, ecc_units, ecc_details = build_ecc_document(config, source_hashes["ecc"])
    news_nodes, news_units, news_details = build_news_documents(
        config, source_hashes["news"]
    )
    nodes = [sec_node, ecc_node, *news_nodes]
    nodes.sort(key=lambda row: (row["document_date"], row["document_type"], row["node_id"]))
    units = [*sec_units, *ecc_units, *news_units]
    units.sort(key=lambda row: (row["source_document_id"], int(row["unit_index"])))

    quality = validate(config, nodes, units, sec_details, ecc_details)
    if quality["status"] != "PASS":
        raise ValueError("Stage 1 validation failed: " + "; ".join(quality["errors"]))

    nodes_jsonl = output / "document_nodes.jsonl"
    nodes_csv = output / "document_nodes.csv"
    units_jsonl = output / "extraction_units.jsonl"
    quality_path = output / "stage1_quality_report.json"
    manifest_path = output / "source_manifest.json"
    readme_path = output / "README.md"

    jsonl_count = write_jsonl(nodes_jsonl, nodes)
    csv_count = write_csv(nodes_csv, nodes)
    units_count = write_jsonl(units_jsonl, units)
    if jsonl_count != csv_count or jsonl_count != len(nodes) or units_count != len(units):
        raise ValueError("Written output row counts do not match in-memory data")

    completed_at = datetime.now(timezone.utc).isoformat()
    quality.update(
        {
            "schema_version": "1.0.0",
            "dataset_version": config["dataset_version"],
            "completed_at_utc": completed_at,
            "graph_as_of": config["quarter"]["graph_as_of"],
            "news_details": news_details,
        }
    )
    write_json(quality_path, quality)

    expected_news = int(config["sources"]["news"]["expected_nodes"])
    expected_documents = expected_news + 2
    form_type = config["sources"]["sec_10q"]["form_type"]
    quarter_label = f"FY{config['quarter']['fiscal_year']} {config['quarter']['fiscal_quarter']}"
    readme = f"""# Apple {quarter_label} 统一文档层

本目录是QuadGraph第一阶段的正式交付。图中的文档节点共有{expected_documents}个：1份{form_type}、1份{quarter_label}电话会记录和{expected_news}条高相关正式新闻。

## 文件

- `document_nodes.csv`：{expected_documents}个文档节点的元数据视图，不保存完整正文。
- `document_nodes.jsonl`：{expected_documents}个文档节点的权威版本，包含完整正文。
- `extraction_units.jsonl`：仅供后续实体、事件、关系和属性抽取使用的文本单元。它们不是图节点。
- `source_manifest.json`：输入文件、输出文件和SHA256校验值。
- `stage1_quality_report.json`：第一阶段质量检查结果。

## 时间边界

- 财务季度：{config['quarter']['period_start']}至{config['quarter']['period_end']}。
- 新闻筛选范围截至{config['quarter']['graph_as_of']}；季度截止日后的新闻仅作为披露语境，不用于本季度标签训练。
- 图谱截止日：{config['quarter']['graph_as_of']}。
- ECC节点的`available_time`采用转录文本生成时间{config['sources']['ecc']['transcript_created_utc']}，而不是电话会开始时间。
- 文档层保留原始新闻库的时间覆盖限制，不把缺失新闻视为不存在的事件。

## 使用规则

后续构图读取`document_nodes.jsonl`作为Document Layer输入。`extraction_units.jsonl`只能作为处理输入，通过`source_document_id`回连文档节点，不得作为QuadGraph节点导入。
"""
    readme_path.write_text(readme, encoding="utf-8")

    output_files = [nodes_csv, nodes_jsonl, units_jsonl, quality_path, readme_path]
    manifest = {
        "schema_version": "1.0.0",
        "dataset_version": config["dataset_version"],
        "completed_at_utc": completed_at,
        "raw_sources_immutable": True,
        "sources": {
            name: {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": source_hashes[name],
            }
            for name, path in source_paths.items()
        },
        "outputs": [
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in output_files
        ],
        "counts": {
            "document_nodes": len(nodes),
            "extraction_units": len(units),
            "document_type_counts": dict(
                sorted(Counter(node["document_type"] for node in nodes).items())
            ),
        },
    }
    write_json(manifest_path, manifest)

    print(
        json.dumps(
            {
                "status": quality["status"],
                "document_nodes": len(nodes),
                "extraction_units": len(units),
                "document_type_counts": quality["checks"]["document_type_counts"],
                "output": str(output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
