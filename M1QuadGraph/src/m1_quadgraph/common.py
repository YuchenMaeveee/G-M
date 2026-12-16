from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from datetime import datetime, time, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml


try:
    csv.field_size_limit(sys.maxsize)
except OverflowError:
    csv.field_size_limit(2**31 - 1)


FORBIDDEN_PRE_PREDICTION_KEYS = {
    "gold",
    "label",
    "prior_value",
    "prior_value_source",
    "prior_value_source_ref",
    "answer_source_quarter",
    "source_refs",
    "q2_pattern",
    "q2_review",
    "q2_short",
    "leakage_audit",
}


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["_config_path"] = str(path.resolve())
    for key in ("quadgraph_root", "questions_root", "output_root"):
        value = Path(cfg["project"][key])
        cfg["project"][key] = str(
            value if value.is_absolute() else (PROJECT_ROOT / value).resolve()
        )
    return cfg


def graph_root(cfg: dict[str, Any], company: str, quarter: str) -> Path:
    return Path(cfg["project"]["quadgraph_root"]) / company / quarter


def graph_paths(cfg: dict[str, Any], company: str, quarter: str) -> dict[str, Path]:
    root = graph_root(cfg, company, quarter)
    return {
        "root": root,
        "nodes": root / "nodes.csv",
        "edges": root / "edges.csv",
        "search": root / "node_search_index.csv",
        "documents": root / "documents.csv",
        "acceptance": root / "acceptance.json",
    }


def portable(value: Any) -> Any:
    if isinstance(value, dict):
        return {portable(k): portable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [portable(v) for v in value]
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str):
        candidate = Path(value)
        if candidate.is_absolute() and candidate.is_relative_to(PROJECT_ROOT):
            return candidate.relative_to(PROJECT_ROOT).as_posix()
    return value


def ensure_output_layout(cfg: dict[str, Any]) -> Path:
    root = Path(cfg["project"]["output_root"])
    for name in (
        "00_config",
        "01_inputs",
        "02_indexes",
        "03_retrieval",
        "04_prompts",
        "05_predictions",
        "06_evaluation",
        "07_logs",
    ):
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at {path}:{line_number}: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(portable(value), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(destination)


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(
                json.dumps(portable(row), ensure_ascii=False, sort_keys=True) + "\n"
            )
    temporary.replace(destination)


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(
            json.dumps(portable(row), ensure_ascii=False, sort_keys=True) + "\n"
        )
        handle.flush()


def write_csv(
    path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = sorted({key for row in rows for key in row})
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_question(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def make_sample_id(company: str, quarter: str, question: str) -> str:
    question_hash = sha256_text(normalize_question(question))[:20]
    return f"{company}|{quarter}|{question_hash}"


def selected_pairs(
    cfg: dict[str, Any], company: str | None = None, quarter: str | None = None
) -> list[tuple[str, str]]:
    companies = [str(value) for value in cfg["companies"]]
    quarters = [str(value) for value in cfg["quarters"]]
    if company:
        companies = [
            value for value in companies if value.casefold() == company.casefold()
        ]
        if not companies:
            raise ValueError(f"Unknown company: {company}")
    if quarter:
        quarters = [
            value for value in quarters if value.casefold() == quarter.casefold()
        ]
        if not quarters:
            raise ValueError(f"Unknown quarter: {quarter}")
    return [
        (company_name, quarter_name)
        for company_name in companies
        for quarter_name in quarters
    ]


def question_path(
    cfg: dict[str, Any], company: str, quarter: str, *, evaluation: bool = False
) -> Path:
    relative = (
        cfg["questions"]["evaluation_relative"]
        if evaluation
        else cfg["questions"]["model_input_relative"]
    )
    return (
        Path(cfg["project"]["questions_root"])
        / quarter.replace("_", "")
        / company
        / str(relative)
    )


def parse_timestamp(value: Any, *, cutoff_end_of_day: bool = False) -> datetime:
    if value is None or not str(value).strip():
        raise ValueError("Timestamp is missing")
    raw = str(value).strip().replace("/", "-")
    date_only = bool(re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", raw))
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    parsed = datetime.fromisoformat(raw)
    if date_only and cutoff_end_of_day:
        parsed = datetime.combine(parsed.date(), time.max)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def is_available_by(available_time: Any, graph_as_of: Any) -> bool:
    return parse_timestamp(available_time) <= parse_timestamp(
        graph_as_of, cutoff_end_of_day=True
    )


def canonical_available_time(row: dict[str, Any]) -> tuple[str, str]:
    """Read the QuadGraph search index's declared effective availability."""
    for field in ("effective_available_time", "available_time"):
        value = str(row.get(field) or "").strip()
        if value:
            parse_timestamp(value)
            return value, field
    raise ValueError(
        f"Node {row.get('node_id')} has no effective availability timestamp"
    )


def normalize_answer_format(row: dict[str, Any]) -> tuple[str, bool]:
    value = str(row.get("answer_format") or "").strip()
    if value:
        return value, False
    category = str(row.get("category") or "").lower()
    if category in {"numeric", "corporate_recurrent"}:
        return "number", True
    if category in {"event", "boolean", "corporate_non_recurrent"}:
        return "TRUE/FALSE", True
    raise ValueError(f"Cannot infer answer_format for question {row.get('id')}")


def assert_no_forbidden_keys(row: dict[str, Any], source: str) -> None:
    present = sorted(FORBIDDEN_PRE_PREDICTION_KEYS.intersection(row))
    if present:
        raise ValueError(f"Forbidden pre-prediction keys in {source}: {present}")
