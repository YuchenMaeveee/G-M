from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .common import (
    canonical_available_time,
    graph_paths,
    is_available_by,
    make_sample_id,
    normalize_answer_format,
    parse_timestamp,
    question_path,
    read_csv,
    read_json,
    read_jsonl,
    selected_pairs,
    sha256_file,
    write_json,
    write_jsonl,
)


REQUIRED_NODE_FIELDS = {
    "node_id",
    "layer",
    "node_type",
    "label",
    "company_id",
    "quarter_id",
    "available_time",
    "status",
}
REQUIRED_EDGE_FIELDS = {
    "edge_id",
    "source_id",
    "target_id",
    "relation_type",
    "source_layer",
    "target_layer",
}
EXPECTED_LAYERS = {"DOCUMENT", "KNOWLEDGE", "ATTRIBUTE", "COMMUNITY"}


def _safe_question(
    row: dict[str, Any], company: str, quarter: str, graph_as_of: str
) -> dict[str, Any]:
    answer_format, inferred = normalize_answer_format(row)
    question = str(row["question"]).strip()
    return {
        "sample_id": make_sample_id(company, quarter, question),
        "company": company,
        "source_quarter": quarter,
        "question_id": row.get("id"),
        "question": question,
        "category": row.get("category"),
        "answer_format": answer_format,
        "answer_format_inferred": inferred,
        "unit": row.get("unit"),
        "target_start": row.get("target_start"),
        "target_end": row.get("target_end"),
        "as_of_date": row.get("as_of_date"),
        "information_cutoff": parse_timestamp(graph_as_of, cutoff_end_of_day=True)
        .replace(microsecond=0)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
    }


def validate_inputs(cfg: dict[str, Any]) -> dict[str, Any]:
    expected_questions = int(
        cfg["experiment"]["expected_questions_per_company_quarter"]
    )
    collection_reports: list[dict[str, Any]] = []
    safe_questions: list[dict[str, Any]] = []
    global_sample_ids: list[str] = []
    errors: list[str] = []
    total_nodes = 0
    total_unique_nodes = 0
    total_edges = 0
    total_exact_duplicate_node_rows = 0
    warnings: list[str] = []

    for company, quarter in selected_pairs(cfg):
        paths = graph_paths(cfg, company, quarter)
        missing = [
            name for name, path in paths.items() if name != "root" and not path.exists()
        ]
        report: dict[str, Any] = {
            "company": company,
            "quarter": quarter,
            "paths": {key: str(value) for key, value in paths.items()},
            "missing_files": missing,
            "errors": [],
        }
        if missing:
            report["errors"].append(f"missing required files: {missing}")
            errors.append(f"{company}/{quarter}: missing {missing}")
            report["pass"] = False
            collection_reports.append(report)
            continue

        acceptance = read_json(paths["acceptance"])
        summary = acceptance.get("summary", {}) if isinstance(acceptance, dict) else {}
        graph_as_of = str(summary.get("graph_as_of") or "")
        documents = read_csv(paths["documents"])
        if not graph_as_of:
            graph_as_of_values = sorted(
                {str(row.get("graph_as_of") or "").strip() for row in documents} - {""}
            )
            if len(graph_as_of_values) == 1:
                graph_as_of = graph_as_of_values[0]
            elif len(graph_as_of_values) > 1:
                report["errors"].append(
                    f"multiple graph_as_of values in document layer: {graph_as_of_values}"
                )
        summary_status = str(summary.get("status") or "").upper()
        verification_status = str(acceptance.get("verification_status") or "").upper()
        quality = acceptance.get("quality_checks") or {}
        structurally_accepted = summary_status in {"PASS", "REVIEW"} or (
            verification_status == "VERIFIED"
            and int(quality.get("passed", -1)) == int(quality.get("total", -2))
        )
        if not structurally_accepted:
            report["errors"].append(
                f"final acceptance not recognized: summary_status={summary_status!r}, "
                f"verification_status={verification_status!r}"
            )
        failed_checks = [
            row.get("check_id")
            for row in acceptance.get("checks", [])
            if str(row.get("status")).upper() != "PASS"
        ]
        noncritical_failed = {"news_count_50_to_100"}
        critical_failed = [
            value for value in failed_checks if value not in noncritical_failed
        ]
        review_failed = [
            value for value in failed_checks if value in noncritical_failed
        ]
        if critical_failed:
            report["errors"].append(
                f"failed critical acceptance checks: {critical_failed}"
            )
        if review_failed:
            message = f"noncritical acceptance review flags: {review_failed}"
            report.setdefault("warnings", []).append(message)
            warnings.append(f"{company}/{quarter}: {message}")
        if not graph_as_of:
            report["errors"].append("graph_as_of is missing")
        retrieval_as_of = str(
            read_json(paths["root"] / "retrieval_settings.json")["graph_as_of"]
        )
        if graph_as_of and parse_timestamp(retrieval_as_of) > parse_timestamp(
            graph_as_of, cutoff_end_of_day=True
        ):
            report["errors"].append("Retrieval cutoff is after graph acceptance cutoff")

        nodes = read_csv(paths["nodes"])
        edges = read_csv(paths["edges"])
        search_rows = read_csv(paths["search"])
        total_nodes += len(nodes)
        total_edges += len(edges)
        node_ids = [row.get("node_id", "") for row in nodes]
        node_id_set = set(node_ids)
        total_unique_nodes += len(node_id_set)
        layers = {str(row.get("layer") or "").upper() for row in nodes}

        if nodes and not REQUIRED_NODE_FIELDS.issubset(nodes[0]):
            report["errors"].append(
                f"node columns missing: {sorted(REQUIRED_NODE_FIELDS - set(nodes[0]))}"
            )
        if edges and not REQUIRED_EDGE_FIELDS.issubset(edges[0]):
            report["errors"].append(
                f"edge columns missing: {sorted(REQUIRED_EDGE_FIELDS - set(edges[0]))}"
            )
        rows_by_node: dict[str, list[dict[str, str]]] = {}
        for row in nodes:
            rows_by_node.setdefault(str(row.get("node_id") or ""), []).append(row)
        exact_duplicate_rows = 0
        conflicting_duplicate_ids: list[str] = []
        for node_id, duplicate_rows in rows_by_node.items():
            if len(duplicate_rows) < 2:
                continue
            fingerprints = {
                tuple(sorted((str(key), str(value)) for key, value in row.items()))
                for row in duplicate_rows
            }
            if len(fingerprints) == 1:
                exact_duplicate_rows += len(duplicate_rows) - 1
            else:
                conflicting_duplicate_ids.append(node_id)
        total_exact_duplicate_node_rows += exact_duplicate_rows
        if exact_duplicate_rows:
            message = (
                f"exact duplicate node rows normalized later: {exact_duplicate_rows}"
            )
            report.setdefault("warnings", []).append(message)
            warnings.append(f"{company}/{quarter}: {message}")
        if conflicting_duplicate_ids:
            report["errors"].append(
                f"conflicting duplicate node IDs: {conflicting_duplicate_ids[:20]}"
            )
        missing_layers = sorted(EXPECTED_LAYERS - layers)
        if missing_layers:
            report["errors"].append(f"missing layers: {missing_layers}")
        orphan_edges = [
            row.get("edge_id")
            for row in edges
            if row.get("source_id") not in node_id_set
            or row.get("target_id") not in node_id_set
        ]
        if orphan_edges:
            report["errors"].append(f"orphan edges: {len(orphan_edges)}")
        search_ids = {row.get("node_id") for row in search_rows}
        if search_ids != node_id_set:
            report["errors"].append(
                f"search index/node registry mismatch: nodes={len(node_id_set)} search={len(search_ids)}"
            )
        temporal_violations = []
        if graph_as_of:
            for row in nodes:
                try:
                    if not is_available_by(row.get("available_time"), graph_as_of):
                        temporal_violations.append(row.get("node_id"))
                except ValueError:
                    temporal_violations.append(row.get("node_id"))
        if temporal_violations:
            report["errors"].append(f"temporal violations: {len(temporal_violations)}")

        search_temporal_violations = []
        if graph_as_of:
            for row in search_rows:
                try:
                    available_time, _ = canonical_available_time(row)
                    if not is_available_by(available_time, graph_as_of):
                        search_temporal_violations.append(row.get("node_id"))
                except ValueError:
                    search_temporal_violations.append(row.get("node_id"))
        if search_temporal_violations:
            report["errors"].append(
                f"search index temporal violations: {len(search_temporal_violations)}"
            )

        q_path = question_path(cfg, company, quarter)
        if not q_path.exists():
            report["errors"].append(f"question file missing: {q_path}")
            questions: list[dict[str, Any]] = []
        else:
            questions = read_jsonl(q_path)
        if len(questions) != expected_questions:
            report["errors"].append(
                f"question count {len(questions)} != expected {expected_questions}"
            )
        local_ids: list[str] = []
        for row in questions:
            if str(row.get("graph_quarter") or quarter).replace(
                "_", ""
            ) != quarter.replace("_", ""):
                report["errors"].append(
                    f"question {row.get('id')} graph_quarter does not match {quarter}"
                )
            safe = _safe_question(row, company, quarter, retrieval_as_of)
            local_ids.append(safe["sample_id"])
            global_sample_ids.append(safe["sample_id"])
            safe_questions.append(safe)
        if len(local_ids) != len(set(local_ids)):
            report["errors"].append("duplicate question sample IDs within collection")

        report.update(
            {
                "graph_as_of": graph_as_of,
                "retrieval_as_of": retrieval_as_of,
                "nodes": len(nodes),
                "unique_nodes": len(node_id_set),
                "exact_duplicate_node_rows": exact_duplicate_rows,
                "edges": len(edges),
                "questions": len(questions),
                "layer_counts": dict(Counter(str(row.get("layer")) for row in nodes)),
                "temporal_violations": len(temporal_violations),
                "search_temporal_violations": len(search_temporal_violations),
                "file_sha256": {
                    "nodes": sha256_file(paths["nodes"]),
                    "edges": sha256_file(paths["edges"]),
                    "search": sha256_file(paths["search"]),
                    "acceptance": sha256_file(paths["acceptance"]),
                    "questions": sha256_file(q_path) if q_path.exists() else None,
                },
            }
        )
        report["pass"] = not report["errors"]
        if report["errors"]:
            errors.extend(
                f"{company}/{quarter}: {message}" for message in report["errors"]
            )
        collection_reports.append(report)

    if len(global_sample_ids) != len(set(global_sample_ids)):
        errors.append("sample IDs are not globally unique")
    expected_collections = int(cfg["experiment"]["expected_company_quarters"])
    expected_total = int(cfg["experiment"]["expected_total_questions"])
    if len(collection_reports) != expected_collections:
        errors.append(
            f"collection count {len(collection_reports)} != expected {expected_collections}"
        )
    if len(safe_questions) != expected_total:
        errors.append(
            f"question count {len(safe_questions)} != expected {expected_total}"
        )

    output_root = Path(cfg["project"]["output_root"])
    input_dir = output_root / "01_inputs"
    write_jsonl(input_dir / "questions.jsonl", safe_questions)
    result = {
        "status": "PASS" if not errors else "FAIL",
        "data_policy": cfg["adapter"]["data_policy"],
        "collections": len(collection_reports),
        "collections_passed": sum(bool(row.get("pass")) for row in collection_reports),
        "nodes": total_nodes,
        "unique_nodes": total_unique_nodes,
        "exact_duplicate_node_rows": total_exact_duplicate_node_rows,
        "edges": total_edges,
        "questions": len(safe_questions),
        "unique_sample_ids": len(set(global_sample_ids)),
        "errors": errors,
        "warnings": warnings,
        "collections_detail": collection_reports,
    }
    write_json(input_dir / "input_validation.json", result)
    return result
