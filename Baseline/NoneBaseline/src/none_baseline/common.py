from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, time, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml


FORBIDDEN_PRE_PREDICTION_KEYS = {
    "gold",
    "gold_number",
    "label",
    "evidence",
    "prior_value",
    "prior_value_quote",
    "prior_value_locator",
    "prior_value_source",
    "prior_value_source_ref",
    "source_refs",
    "q2_pattern",
    "q2_review",
    "q2_short",
    "leakage_audit",
}


def load_config(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).resolve()
    with resolved.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["_config_path"] = str(resolved)
    return cfg


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(destination)


def write_json(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(destination)


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        destination.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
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


def _is_date_only(value: str) -> bool:
    return bool(re.fullmatch(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", value.strip()))


def parse_timestamp(value: Any, *, cutoff_end_of_day: bool = False) -> datetime:
    if value is None or str(value).strip() == "":
        raise ValueError("Timestamp is missing")
    raw = str(value).strip()
    date_only = _is_date_only(raw)
    normalized = raw.replace("/", "-")
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    parsed = datetime.fromisoformat(normalized)
    if date_only and cutoff_end_of_day:
        parsed = datetime.combine(parsed.date(), time.max)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def is_available_by(available_time: Any, graph_as_of: Any) -> bool:
    available = parse_timestamp(available_time)
    cutoff = parse_timestamp(graph_as_of, cutoff_end_of_day=True)
    return available <= cutoff


def selected_pairs(
    cfg: dict[str, Any], company: str | None = None, quarter: str | None = None
) -> list[tuple[str, str]]:
    companies = [str(row["name"]) for row in cfg["companies"]]
    quarters = [str(value) for value in cfg["quarters"]]
    if company:
        companies = [value for value in companies if value.lower() == company.lower()]
        if not companies:
            raise ValueError(f"Unknown company: {company}")
    if quarter:
        quarters = [value for value in quarters if value.lower() == quarter.lower()]
        if not quarters:
            raise ValueError(f"Unknown quarter: {quarter}")
    return [(company_name, quarter_name) for company_name in companies for quarter_name in quarters]


def question_path(cfg: dict[str, Any], company: str, quarter: str, *, evaluation: bool) -> Path:
    relative = (
        cfg["questions"]["evaluation_relative"]
        if evaluation
        else cfg["questions"]["model_input_relative"]
    )
    return Path(cfg["project"]["questions_root"]) / quarter.replace("_", "") / company / relative


def normalize_answer_format(row: dict[str, Any]) -> tuple[str, bool]:
    value = str(row.get("answer_format") or "").strip()
    if value:
        return value, False
    category = str(row.get("category") or "").lower()
    if category in {"numeric", "corporate_recurrent"}:
        return "number", True
    if category in {"event", "corporate_non_recurrent"}:
        return "TRUE/FALSE", True
    raise ValueError(f"Cannot infer answer_format for question {row.get('id')}")


def assert_no_forbidden_keys(row: dict[str, Any], source: str) -> None:
    present = sorted(FORBIDDEN_PRE_PREDICTION_KEYS.intersection(row))
    if present:
        raise ValueError(f"Forbidden pre-prediction keys in {source}: {present}")


def model_reference(model_cfg: dict[str, Any], purpose: str) -> str:
    local_path = str(model_cfg.get("local_model_path") or "").strip()
    if local_path:
        path = Path(local_path)
        if not path.exists():
            raise FileNotFoundError(f"Configured {purpose} model path does not exist: {path}")
        return str(path)
    if bool(model_cfg.get("local_files_only", True)):
        raise ValueError(
            f"{purpose} is configured for offline use but local_model_path is empty. "
            "Download/freeze the model first, then record its local path in config.yaml."
        )
    return str(model_cfg["model_id"])

