from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .audit import _forbidden_paths
from .common import (
    is_available_by,
    parse_timestamp,
    question_path,
    read_jsonl,
    selected_pairs,
    sha256_file,
    normalize_question,
    write_json,
)


def audit_pre_prediction(cfg: dict[str, Any]) -> dict[str, Any]:
    root = Path(cfg["project"]["output_root"])
    failures: list[dict[str, Any]] = []
    document_count = question_count = label_count = 0
    leakage_adjudications = 0
    adjudication_sources = {"embedded": 0, "separate_file": 0, "pair_manifest": 0}
    cutoff_by_pair: dict[tuple[str, str], str] = {}

    for company, quarter in selected_pairs(cfg):
        pair = (company, quarter)
        pair_root = root / "01_input" / company / quarter
        manifest_path = pair_root / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cutoff = str(manifest.get("graph_as_of") or "")
        cutoff_by_pair[pair] = cutoff
        if (
            int(manifest.get("temporal_leakage_failures", -1)) != 0
            or int(manifest.get("forbidden_key_failures", -1)) != 0
        ):
            failures.append({"pair": pair, "check": "input_manifest_flags"})

        documents_path = pair_root / "input" / "documents.jsonl"
        if sha256_file(documents_path) != manifest.get("prepared_documents_sha256"):
            failures.append({"pair": pair, "check": "prepared_documents_sha256"})
        documents = read_jsonl(documents_path)
        document_times = [parse_timestamp(row.get("creation_date")) for row in documents]
        latest_document_time = max(document_times) if document_times else None
        document_count += len(documents)
        if len(documents) != int(manifest.get("documents", -1)):
            failures.append({"pair": pair, "check": "document_count"})
        for index, row in enumerate(documents, start=1):
            blocked = _forbidden_paths(row)
            if blocked:
                failures.append(
                    {"pair": pair, "check": "document_forbidden_keys", "row": index, "paths": blocked}
                )
            try:
                available = is_available_by(row.get("creation_date"), cutoff)
            except Exception as exc:
                failures.append(
                    {"pair": pair, "check": "document_timestamp", "row": index, "error": str(exc)}
                )
                available = True
            if not available:
                failures.append({"pair": pair, "check": "document_after_cutoff", "row": index})
            if row.get("company") != company or row.get("quarter") != quarter:
                failures.append({"pair": pair, "check": "document_pair_route", "row": index})
            if str(row.get("graph_as_of")) != cutoff:
                failures.append({"pair": pair, "check": "document_cutoff_mismatch", "row": index})

        model_question_path = question_path(cfg, company, quarter)
        pair_question_root = model_question_path.parent.parent
        model_questions = read_jsonl(model_question_path)
        labels = read_jsonl(question_path(cfg, company, quarter, evaluation=True))
        question_count += len(model_questions)
        label_count += len(labels)
        if len(model_questions) != 30 or len(labels) != 30:
            failures.append({"pair": pair, "check": "question_or_label_count"})
        labels_by_question = {
            normalize_question(str(row.get("question") or "")): row for row in labels
        }
        separate_audits: dict[str, dict[str, Any]] = {}
        for audit_name in ("final_adjudication_30.jsonl", "adjudications_30.jsonl"):
            audit_path = pair_question_root / "audit" / audit_name
            if audit_path.exists():
                separate_audits = {
                    str(row.get("id")): row for row in read_jsonl(audit_path)
                }
                break
        question_manifest_path = pair_question_root / "manifest.json"
        question_manifest = (
            json.loads(question_manifest_path.read_text(encoding="utf-8"))
            if question_manifest_path.exists()
            else {}
        )
        for question in model_questions:
            question_id = str(question.get("id"))
            blocked = _forbidden_paths(question)
            if blocked:
                failures.append(
                    {"pair": pair, "question_id": question_id, "check": "question_forbidden_keys", "paths": blocked}
                )
            if question.get("graph_quarter") is not None and question.get("graph_quarter") != quarter.replace("_", ""):
                failures.append({"pair": pair, "question_id": question_id, "check": "question_graph_quarter"})
            label = labels_by_question.get(normalize_question(str(question.get("question") or "")))
            if label is None:
                failures.append({"pair": pair, "question_id": question_id, "check": "question_label_alignment"})
                continue
            try:
                if parse_timestamp(label.get("target_end"), cutoff_end_of_day=True) <= parse_timestamp(cutoff):
                    failures.append({"pair": pair, "question_id": question_id, "check": "target_not_after_cutoff"})
            except Exception as exc:
                failures.append(
                    {"pair": pair, "question_id": question_id, "check": "target_timestamp", "error": str(exc)}
                )
            leakage = label.get("leakage_audit") or {}
            adjudication_ok = False
            if leakage:
                leakage_adjudications += 1
                adjudication_sources["embedded"] += 1
                adjudication_ok = (
                    not bool(leakage.get("direct_answer_found"))
                    and not bool(leakage.get("determining_indirect_answer_found"))
                    and not bool(leakage.get("answer_determining_preannouncement_found"))
                    and leakage.get("graph_cutoff") is not None
                    and latest_document_time is not None
                    and latest_document_time
                    <= parse_timestamp(leakage.get("graph_cutoff"), cutoff_end_of_day=True)
                )
            else:
                audit = separate_audits.get(str(label.get("id"))) or separate_audits.get(question_id)
                if audit:
                    leakage_adjudications += 1
                    adjudication_sources["separate_file"] += 1
                    status = str(audit.get("status") or "").upper()
                    audit_cutoff = (
                        audit.get("cutoff")
                        or question_manifest.get("q2_information_cutoff")
                        or question_manifest.get("graph_cutoff")
                    )
                    adjudication_ok = (
                        status.startswith("NO_")
                        and not bool(audit.get("direct_target_answer_found"))
                        and not bool(audit.get("indirect_determining_answer_found"))
                        and not bool(audit.get("explicit_target_specific_preannouncement_found"))
                        and not bool(audit.get("explicit_answer_determining_preannouncement_found"))
                        and audit_cutoff is not None
                        and latest_document_time is not None
                        and latest_document_time
                        <= parse_timestamp(audit_cutoff, cutoff_end_of_day=True)
                    )
                else:
                    pair_status = str(question_manifest.get("audit_status") or "").upper()
                    pair_conclusion = str(question_manifest.get("q2_audit_conclusion") or "").lower()
                    adjudication_ok = pair_status.startswith("NO_") or (
                        "no direct or determining indirect answer" in pair_conclusion
                    )
                    if adjudication_ok:
                        leakage_adjudications += 1
                        adjudication_sources["pair_manifest"] += 1
            if not adjudication_ok:
                failures.append({"pair": pair, "question_id": question_id, "check": "label_leakage_adjudication"})

        workspace = Path(cfg["project"]["index_root"]) / company / quarter
        settings = yaml.safe_load((workspace / "settings.yaml").read_text(encoding="utf-8"))
        expected_input = str((pair_root / "input").resolve()).replace("\\", "/").lower()
        actual_input = str(settings["input_storage"]["base_dir"]).replace("\\", "/").lower()
        if actual_input != expected_input:
            failures.append({"pair": pair, "check": "workspace_input_route", "actual": actual_input})

    query_path = root / "04_prompts" / "local_search_queries.jsonl"
    query_rows = read_jsonl(query_path) if query_path.exists() else []
    query_ids = [str(row.get("sample_id")) for row in query_rows]
    if len(query_rows) != 1200 or len(set(query_ids)) != 1200:
        failures.append({"check": "local_query_count_or_uniqueness", "count": len(query_rows)})
    for row in query_rows:
        blocked = _forbidden_paths(row)
        if blocked:
            failures.append(
                {"sample_id": row.get("sample_id"), "check": "local_query_forbidden_keys", "paths": blocked}
            )
        pair = (str(row.get("company")), str(row.get("source_quarter")))
        if str(row.get("information_cutoff")) != cutoff_by_pair.get(pair):
            failures.append({"sample_id": row.get("sample_id"), "check": "local_query_cutoff"})
        expected_workspace = (Path(cfg["project"]["index_root"]) / pair[0] / pair[1]).resolve()
        if Path(str(row.get("workspace"))).resolve() != expected_workspace:
            failures.append({"sample_id": row.get("sample_id"), "check": "local_query_workspace"})

    checks = {
        "company_quarters": len(cutoff_by_pair),
        "prepared_documents": document_count,
        "model_questions": question_count,
        "evaluation_labels": label_count,
        "per_question_leakage_adjudications": leakage_adjudications,
        "adjudication_sources": adjudication_sources,
        "local_queries": len(query_rows),
    }
    report = {
        "status": "PASS" if not failures else "FAIL",
        "baseline": "GraphRAGMSLocal",
        "checks": checks,
        "failure_count": len(failures),
        "failures": failures,
        "scope_note": (
            "Checks frozen-corpus timing, forbidden fields, target-after-cutoff ordering, "
            "existing per-question corpus adjudications, index input routes, and Local query payloads. "
            "It does not prove absence of knowledge memorized inside the hosted model."
        ),
    }
    write_json(root / "07_logs" / "local_pre_prediction_leakage_audit.json", report)
    return report
