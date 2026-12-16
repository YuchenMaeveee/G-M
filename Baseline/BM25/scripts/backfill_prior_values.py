from __future__ import annotations

import argparse
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401
from bm25_baseline.common import (
    load_config,
    normalize_answer_format,
    normalize_question,
    read_jsonl,
    selected_pairs,
    sha256_file,
    write_json,
    write_jsonl,
)


TARGET_QUARTER_RE = re.compile(r"\bfy\d{4}q[1-4]\b", flags=re.IGNORECASE)
TARGET_DATE_RE = re.compile(
    r"\bon\s+[a-z]+\s+\d{1,2},\s+\d{4}\b",
    flags=re.IGNORECASE,
)


def _as_number(value: Any) -> float | int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(str(value).replace(",", "").replace("$", "").strip())
    except ValueError:
        return None
    return int(number) if number.is_integer() else number


def _metric_key(question: str) -> str:
    """Remove only the target quarter/date so adjacent-quarter questions match."""
    value = TARGET_QUARTER_RE.sub("<quarter>", str(question))
    value = TARGET_DATE_RE.sub("on <date>", value)
    return normalize_question(value)


def _quarter_number(quarter: str) -> int:
    match = re.fullmatch(r"FY\d{4}_Q([1-4])", quarter, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Unsupported quarter format: {quarter}")
    return int(match.group(1))


def _label_path(cfg: dict[str, Any], company: str, quarter: str) -> Path:
    return (
        Path(cfg["project"]["questions_root"])
        / quarter.replace("_", "")
        / company
        / cfg["questions"]["evaluation_relative"]
    )


def _numeric_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if normalize_answer_format(row)[0].lower() == "number"]


def build_backfill_plan(cfg: dict[str, Any]) -> tuple[dict[Path, list[dict[str, Any]]], list[dict[str, Any]]]:
    loaded: dict[tuple[str, str], tuple[Path, list[dict[str, Any]]]] = {}
    for company_cfg, quarter in selected_pairs(cfg):
        company = company_cfg["name"]
        path = _label_path(cfg, company, quarter)
        loaded[(company, quarter)] = (path, read_jsonl(path))

    changed_files: dict[Path, list[dict[str, Any]]] = {}
    audit_rows: list[dict[str, Any]] = []

    for company_cfg, quarter in selected_pairs(cfg):
        company = company_cfg["name"]
        path, rows = loaded[(company, quarter)]
        quarter_number = _quarter_number(quarter)
        file_changed = False

        previous_by_metric: dict[str, dict[str, Any]] = {}
        previous_quarter = None
        previous_path = None
        if quarter_number > 1:
            previous_quarter = re.sub(r"Q[1-4]$", f"Q{quarter_number - 1}", quarter)
            previous_path, previous_rows = loaded[(company, previous_quarter)]
            for previous in _numeric_rows(previous_rows):
                key = _metric_key(previous["question"])
                if key in previous_by_metric:
                    raise ValueError(
                        f"Ambiguous previous-quarter metric for {company} {previous_quarter}: {key}"
                    )
                previous_by_metric[key] = previous

        for row in _numeric_rows(rows):
            if _as_number(row.get("prior_value")) is not None:
                continue

            source_field = f"q{quarter_number}_value"
            prior_value = _as_number(row.get(source_field))
            source_method = "existing_source_quarter_field"
            source_ref = source_field

            if prior_value is None:
                if previous_quarter is None or previous_path is None:
                    raise ValueError(
                        f"Cannot backfill {company} {quarter} {row.get('id')}: "
                        "no source-quarter field and no previous selected quarter"
                    )
                previous = previous_by_metric.get(_metric_key(row["question"]))
                if previous is None:
                    raise ValueError(
                        f"Cannot match prior metric for {company} {quarter} {row.get('id')}"
                    )
                prior_value = _as_number(previous.get("gold"))
                if prior_value is None:
                    raise ValueError(
                        f"Previous gold is not numeric for {company} {previous_quarter} "
                        f"{previous.get('id')}"
                    )
                source_method = "previous_quarter_gold_metric_match"
                relative_source = previous_path.relative_to(Path(cfg["project"]["questions_root"]))
                source_ref = f"{relative_source.as_posix()}#{previous.get('id')}"

            row["prior_value"] = prior_value
            row["prior_value_source"] = source_method
            row["prior_value_source_ref"] = source_ref
            file_changed = True
            audit_rows.append(
                {
                    "company": company,
                    "source_quarter": quarter,
                    "question_id": row.get("id"),
                    "metric_key": _metric_key(row["question"]),
                    "prior_value": prior_value,
                    "source_method": source_method,
                    "source_ref": source_ref,
                }
            )

        if file_changed:
            changed_files[path] = rows

    return changed_files, audit_rows


def _validate_all_numeric_priors(cfg: dict[str, Any]) -> dict[str, int]:
    numeric_total = 0
    missing: list[str] = []
    for company_cfg, quarter in selected_pairs(cfg):
        company = company_cfg["name"]
        path = _label_path(cfg, company, quarter)
        for row in _numeric_rows(read_jsonl(path)):
            numeric_total += 1
            if _as_number(row.get("prior_value")) is None:
                missing.append(f"{company}/{quarter}/{row.get('id')}")
    if missing:
        raise ValueError(f"Numeric labels still missing prior_value: {missing[:10]}")
    return {"numeric_total": numeric_total, "prior_value_complete": numeric_total}


def apply_backfill(cfg: dict[str, Any], backup_root: Path) -> dict[str, Any]:
    changed_files, audit_rows = build_backfill_plan(cfg)
    questions_root = Path(cfg["project"]["questions_root"])
    manifest_files: list[dict[str, Any]] = []

    for path, rows in changed_files.items():
        relative = path.relative_to(questions_root)
        backup_path = backup_root / relative
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        if backup_path.exists():
            raise FileExistsError(f"Backup already exists; refusing to overwrite: {backup_path}")
        before_sha256 = sha256_file(path)
        shutil.copy2(path, backup_path)
        write_jsonl(path, rows)
        manifest_files.append(
            {
                "path": str(path),
                "backup_path": str(backup_path),
                "before_sha256": before_sha256,
                "after_sha256": sha256_file(path),
                "updates": sum(1 for item in audit_rows if item["company"] in relative.parts and item["source_quarter"].replace("_", "") in relative.parts),
            }
        )

    validation = _validate_all_numeric_priors(cfg)
    manifest = {
        "status": "APPLIED" if changed_files else "NO_CHANGES_NEEDED",
        "files_changed": len(changed_files),
        "labels_backfilled": len(audit_rows),
        "backup_root": str(backup_root) if changed_files else None,
        "validation": validation,
        "files": manifest_files,
        "backfills": audit_rows,
    }
    if changed_files:
        write_json(backup_root / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backfill numeric prior_value labels with auditable adjacent-quarter provenance"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--apply", action="store_true", help="Write labels after creating backups")
    parser.add_argument("--backup-root")
    args = parser.parse_args()

    cfg = load_config(args.config)
    changed_files, audit_rows = build_backfill_plan(cfg)
    if not args.apply:
        print(
            {
                "status": "DRY_RUN",
                "files_to_change": len(changed_files),
                "labels_to_backfill": len(audit_rows),
                "methods": {
                    method: sum(1 for row in audit_rows if row["source_method"] == method)
                    for method in sorted({row["source_method"] for row in audit_rows})
                },
            }
        )
        return

    backup_root = Path(args.backup_root) if args.backup_root else (
        Path(cfg["project"]["questions_root"])
        / "_label_backups"
        / f"prior_value_backfill_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    print(apply_backfill(cfg, backup_root))


if __name__ == "__main__":
    main()
