from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .common import forbidden_keys, is_available_by, read_jsonl, selected_pairs, write_json
from .indexing import inspect_index


def audit_pre_prediction(cfg: dict[str, Any]) -> dict[str, Any]:
    output_root = Path(cfg["project"]["output_root"])
    failures: list[dict[str, Any]] = []
    indexes_complete = 0
    documents_checked = 0

    for company, quarter in selected_pairs(cfg):
        input_dir = output_root / "01_input" / company / quarter
        manifest_path = input_dir / "manifest.json"
        documents_path = input_dir / "documents.jsonl"
        if not manifest_path.exists() or not documents_path.exists():
            failures.append(
                {"company": company, "quarter": quarter, "reason": "missing_prepared_input"}
            )
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        graph_as_of = manifest.get("graph_as_of")
        for line_number, row in enumerate(read_jsonl(documents_path), start=1):
            documents_checked += 1
            blocked = forbidden_keys(row)
            if blocked:
                failures.append(
                    {
                        "company": company,
                        "quarter": quarter,
                        "line": line_number,
                        "reason": "forbidden_keys",
                        "keys": blocked,
                    }
                )
            if not is_available_by(row.get("available_time"), graph_as_of):
                failures.append(
                    {
                        "company": company,
                        "quarter": quarter,
                        "line": line_number,
                        "reason": "temporal_leakage",
                    }
                )

        inspection = inspect_index(output_root / "02_indexes" / company / quarter)
        if inspection["complete"]:
            indexes_complete += 1
        else:
            failures.append(
                {
                    "company": company,
                    "quarter": quarter,
                    "reason": "index_incomplete",
                    "inspection": inspection,
                }
            )

    expected = int(cfg["experiment"]["expected_company_quarters"])
    result = {
        "status": "PASS" if not failures and indexes_complete == expected else "FAIL",
        "baseline": "LightRAG",
        "indexes_complete": indexes_complete,
        "expected_indexes": expected,
        "documents_checked": documents_checked,
        "temporal_and_forbidden_key_failures": len(failures),
        "failures": failures,
        "api_calls": 0,
    }
    write_json(output_root / "07_logs" / "03_pre_prediction_audit.json", result)
    return result
