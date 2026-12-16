"""Build metric/unit and event metadata from the input graphs without using labels."""

from __future__ import annotations
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from .common import (
    PROJECT_ROOT,
    canonical_available_time,
    ensure_output_layout,
    is_available_by,
    parse_timestamp,
    read_csv,
    read_json,
    read_jsonl,
    selected_pairs,
    sha256_file,
    sha256_text,
    write_json,
    write_jsonl,
)
from .normalization import (
    MetricRegistry,
    family_metadata,
    normalize_numeric,
    numeric_target,
    phrase,
    stage_metadata,
    unit_spec,
)

TYPE_MAP = {
    "DOCUMENT": "document",
    "KNOWLEDGE": "entity",
    "ATTRIBUTE": "attribute",
    "COMMUNITY": "summary",
}
SOURCE_FILES = {
    "attributes": "attributes.csv",
    "metrics": "metrics.csv",
    "attribute_evidence": "attribute_evidence.csv",
    "events": "events.csv",
    "event_evidence": "event_evidence.csv",
    "entities": "entities.csv",
    "documents": "documents.csv",
    "edge_query_index": "edge_query_index.csv",
}


def _only(graph: Path, pattern: str) -> Path:
    matches = sorted(graph.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected one {pattern} in {graph}; found {len(matches)}")
    return matches[0]


def _unique(
    rows: list[dict[str, str]], key: str, source: str
) -> dict[str, dict[str, str]]:
    result = {}
    for row in rows:
        identifier = row[key]
        if identifier in result and result[identifier] != row:
            raise ValueError(f"Conflicting {key} in {source}: {identifier}")
        result[identifier] = row
    return result


def _evidence_index(
    path: Path, key: str, cutoff: str
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for n, row in enumerate(read_csv(path), start=2):
        available = row.get("available_time", "")
        # Preserve the cutoff: do not import future metadata or replace missing times.
        if not is_available_by(available, cutoff):
            raise ValueError(f"Source evidence after cutoff at {path}:{n}")
        result[row[key]].append(
            {
                "source_evidence_id": row.get("evidence_id"),
                "source_file": str(path),
                "source_csv_row": n,
                "source_document_id": row.get("source_document_id"),
                "source_unit_id": row.get("source_unit_id") or row.get("unit_id"),
                "available_time": available,
                "evidence_text": row.get("evidence_text", ""),
                "evidence_text_sha256": sha256_text(row.get("evidence_text", "")),
                "provenance_locator": row.get("provenance_locator"),
                "source_content_sha256": row.get("source_content_sha256"),
                "evidence_role": row.get("evidence_role") or row.get("evidence_type"),
            }
        )
    return result


def _event_groups(rows: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    """Keep all source mentions for one existing event node, preserving provenance."""
    groups = defaultdict(list)
    for n, row in enumerate(rows, start=2):
        groups[row["event_id"]].append((n, row))
    result = {}
    for identifier, variants in groups.items():
        first = variants[0][1]
        differing = {
            field for field in first if len({row[field] for _, row in variants}) > 1
        }
        unsupported = differing - {"entity_ids_json", "primary_unit_id"}
        if unsupported:
            raise ValueError(
                f"Conflicting event semantic fields: {identifier}: {sorted(unsupported)}"
            )
        entities = sorted(
            {
                entity
                for _, row in variants
                for entity in json.loads(row.get("entity_ids_json") or "[]")
            }
        )
        result[identifier] = {
            **first,
            "entity_ids_json": json.dumps(entities),
            "_source_csv_rows": [n for n, _ in variants],
            "_primary_unit_ids": sorted(
                {row.get("primary_unit_id", "") for _, row in variants} - {""}
            ),
            "_source_variants": (
                [{"source_csv_row": n, "source_row": row} for n, row in variants]
                if len(variants) > 1
                else []
            ),
        }
    return result


def _explicit_entities(
    text: str, entities: list[dict[str, str]]
) -> list[dict[str, str]]:
    found = []
    normalized = " " + phrase(text) + " "
    for row in entities:
        import json

        names = [row.get("canonical_name", "")]
        try:
            names.extend(json.loads(row.get("aliases_json") or "[]"))
        except (ValueError, TypeError):
            pass
        for name in names:
            alias = phrase(name)
            if len(alias) >= 3 and " " + alias + " " in normalized:
                found.append(
                    {
                        "entity_id": row["entity_id"],
                        "canonical_name": row.get("canonical_name", ""),
                        "matched_alias": name,
                        "node_type": row.get("node_type", ""),
                    }
                )
                break
    return sorted(found, key=lambda x: x["entity_id"])


def _attribute(
    row: dict[str, str],
    source: Path,
    source_row: int,
    node: dict[str, Any],
    evidence: list[dict[str, Any]],
    registry: MetricRegistry,
    cutoff: str,
) -> dict[str, Any]:
    raw_id = row["metric_id"]
    resolution = registry.resolve(row["metric_name"], raw_id)
    normalized = normalize_numeric(row.get("value_numeric"), row.get("unit", ""))
    # Preserve unmapped source identifiers without pretending they match any target.
    canonical_id = resolution["metric_id"]
    passthrough = canonical_id is None and resolution["metric_status"] == "UNRESOLVED"
    if passthrough:
        canonical_id = "source_metric::" + raw_id
    source_time = row.get("available_time_first", "")
    if not is_available_by(source_time, cutoff):
        raise ValueError(f"Future attribute metadata: {row['attribute_id']}")
    effective = max(
        (node["available_time"], source_time),
        key=parse_timestamp,
    )
    source_documents = {e["source_document_id"] for e in evidence}
    source_units = {e["source_unit_id"] for e in evidence}
    primary_document = row.get("primary_source_document_id")
    primary_unit = row.get("primary_source_unit_id")
    reasons = []
    if resolution["metric_id"] is None:
        reasons.append("TARGET_METRIC_MAPPING_UNRESOLVED")
    if normalized["value_status"] != "RESOLVED":
        reasons.append("VALUE_OR_UNIT_UNRESOLVED")
    if row.get("scenario") != "ACTUAL":
        reasons.append("NOT_ACTUAL_OBSERVATION")
    if row.get("scope_type") != "COMPANY":
        reasons.append("NOT_COMPANY_SCOPE")
    if (
        row.get("company_id") != node["company_id"]
        or row.get("scope_key") != node["company_id"]
    ):
        reasons.append("COMPANY_SCOPE_MISMATCH")
    if row.get("comparison_role") != "CURRENT":
        reasons.append("NOT_CURRENT_PERIOD_OBSERVATION")
    if row.get("period_type") not in {"INSTANT", "QUARTER"} and not row.get(
        "as_of_date"
    ):
        reasons.append("NOT_BALANCE_SHEET_INSTANT")
    if not primary_document or primary_document not in source_documents:
        reasons.append("PRIMARY_DOCUMENT_PROVENANCE_MISSING")
    if not primary_unit or primary_unit not in source_units:
        reasons.append("PRIMARY_UNIT_PROVENANCE_MISSING")
    if not is_available_by(effective, cutoff):
        reasons.append("METADATA_AFTER_CUTOFF")
    return {
        "node_id": row["attribute_id"],
        "metric_id": canonical_id,
        "metric_mapping_status": (
            "SOURCE_ID_PRESERVED" if passthrough else resolution["metric_status"]
        ),
        "source_metric_id": raw_id,
        "source_metric_name": row["metric_name"],
        "value_type": resolution["value_type"]
        or ("stock" if row.get("metric_category") == "balance_sheet" else "unresolved"),
        **normalized,
        "canonical_value_low": normalize_numeric(
            row.get("value_low"), row.get("unit", "")
        )["canonical_value"],
        "canonical_value_high": normalize_numeric(
            row.get("value_high"), row.get("unit", "")
        )["canonical_value"],
        "raw_value_low": row.get("value_low"),
        "raw_value_high": row.get("value_high"),
        "raw_value_text": row.get("value_text"),
        "currency": row.get("currency"),
        "company_id": row.get("company_id"),
        "scope_key": row.get("scope_key"),
        "scope_type": row.get("scope_type"),
        "scope_name": row.get("scope_name"),
        "period_key": row.get("period_key"),
        "period_type": row.get("period_type"),
        "period_start": row.get("period_start"),
        "period_end": row.get("period_end"),
        "as_of_date": row.get("as_of_date"),
        "comparison_role": row.get("comparison_role"),
        "scenario": row.get("scenario"),
        "sign_convention": row.get("sign_convention"),
        "accounting_basis": row.get("accounting_basis"),
        "available_time": effective,
        "source_available_time": source_time,
        "primary_source_document_id": primary_document,
        "primary_source_unit_id": primary_unit,
        "source_file": str(source),
        "source_csv_row": source_row,
        "source_row_sha256": sha256_text(
            __import__("json").dumps(row, ensure_ascii=False, sort_keys=True)
        ),
        "source_status": row.get("status"),
        "source_evidence": evidence,
        "anchor_eligible": not reasons,
        "anchor_ineligibility_reasons": reasons,
    }


def _event(
    row: dict[str, str],
    source: Path,
    source_row: int,
    node: dict[str, Any],
    evidence: list[dict[str, Any]],
    rules: dict[str, Any],
    cutoff: str,
) -> dict[str, Any]:
    import json

    available = row.get("available_time_first", "")
    if not is_available_by(available, cutoff):
        raise ValueError(f"Future event metadata: {row['event_id']}")
    text = "\n".join(e["evidence_text"] for e in evidence)
    family = family_metadata(text, rules, row.get("event_type", ""))
    return {
        "node_id": row["event_id"],
        **family,
        **stage_metadata(evidence, rules),
        "source_event_label": row.get("canonical_label"),
        "context_company_id": row.get("company_id"),
        "participant_entity_ids": json.loads(row.get("entity_ids_json") or "[]"),
        "subject": None,
        "object": None,
        "argument_status": "PARTICIPANTS_ONLY_NO_GRAMMATICAL_INFERENCE",
        "available_time": max((node["available_time"], available), key=parse_timestamp),
        "event_date_start": row.get("event_date_start"),
        "event_date_end": row.get("event_date_end"),
        "source_file": str(source),
        "source_csv_row": source_row,
        "source_status": row.get("status"),
        "source_csv_rows": row.get("_source_csv_rows", [source_row]),
        "primary_source_unit_ids": row.get("_primary_unit_ids", []),
        "source_variants": row.get("_source_variants", []),
        "rumor_flag": row.get("rumor_flag"),
        "source_evidence": evidence,
        "target_evidence_role": None,
        "target_evidence_role_status": "DEFERRED_TO_03",
    }


def _question_target(
    q: dict[str, Any],
    attributes: list[dict[str, Any]],
    entities: list[dict[str, str]],
    registry: MetricRegistry,
    rules: dict[str, Any],
) -> dict[str, Any]:
    result = {
        key: q.get(key)
        for key in (
            "sample_id",
            "question_id",
            "company",
            "source_quarter",
            "question",
            "information_cutoff",
            "target_start",
            "target_end",
        )
    }
    result["target_scope"] = "COMPANY"
    result["mentioned_entities"] = _explicit_entities(q["question"], entities)
    fiscal = re.search(r"\bFY\d{4}_?Q[1-4]\b", q["question"])
    result["target_quarter_text"] = fiscal.group() if fiscal else None
    if str(q["answer_format"]).lower() == "number":
        result.update(
            {"task_type": "numeric", **numeric_target(q["question"], registry)}
        )
        result["target_unit"] = q.get("unit")
        result["canonical_unit"] = unit_spec(q.get("unit") or "")["canonical_unit"]
        result["target_unit_status"] = unit_spec(q.get("unit") or "")["unit_status"]
        matching = [
            a
            for a in attributes
            if result["metric_id"] is not None
            and a["metric_id"] == result["metric_id"]
            and a["anchor_eligible"]
            and a["canonical_unit"] == result["canonical_unit"]
        ]
        values = {a["canonical_value"] for a in matching}
        result["anchor_candidate_node_ids"] = sorted(a["node_id"] for a in matching)
        result["anchor_status"] = (
            "MISSING"
            if not matching
            else "AMBIGUOUS_VALUES" if len(values) > 1 else "AVAILABLE"
        )
        result["anchor_resolution"] = "EXACT_METRIC_UNIT_COMPANY_CURRENT_ACTUAL_INSTANT"
        result["unresolved_reason"] = (
            "TARGET_METRIC_UNRESOLVED"
            if result["metric_id"] is None
            else (
                "TARGET_METRIC_ANCHOR_MISSING"
                if not matching
                else "MULTIPLE_CONFLICTING_ANCHOR_VALUES" if len(values) > 1 else None
            )
        )
    else:
        event_text = re.sub(
            r"\b(?:financial report|earnings call)\b", "", q["question"], flags=re.I
        )
        result.update(
            {
                "task_type": "event",
                **family_metadata(event_text, rules),
                "event_stage": None,
                "stage_status": "QUESTION_IS_FUTURE_TARGET_NOT_OBSERVED_STATE",
                "unresolved_reason": None,
            }
        )
        if result["event_family"] is None:
            result["unresolved_reason"] = "EVENT_FAMILY_UNRESOLVED"
    return result


def _preflight(cfg):
    output = ensure_output_layout(cfg)
    validation_path = output / "01_inputs/input_validation.json"
    validation = read_json(validation_path)
    if validation["status"] != "PASS":
        raise ValueError("Run stage01 successfully before stage02")
    questions_path = output / "01_inputs/questions.jsonl"
    questions = read_jsonl(questions_path)
    inventory = {
        str(validation_path): sha256_file(validation_path),
        str(questions_path): sha256_file(questions_path),
    }
    plans = []
    for collection in validation["collections_detail"]:
        graph = Path(collection["paths"]["root"])
        sources = {name: graph / filename for name, filename in SOURCE_FILES.items()}
        settings = graph / "retrieval_settings.json"
        for path in [
            *sources.values(),
            settings,
            *[Path(v) for k, v in collection["paths"].items() if k != "root"],
        ]:
            inventory[str(path)] = sha256_file(path)
        plans.append(
            {"collection": collection, "sources": sources, "settings": settings}
        )
    return validation, questions, inventory, plans


def prepare_indexes(cfg: dict[str, Any]) -> dict[str, Any]:
    output = ensure_output_layout(cfg)
    validation, questions, input_hashes, plans = _preflight(cfg)
    registry_path = PROJECT_ROOT / cfg["normalization"]["metric_registry"]
    rules_path = PROJECT_ROOT / cfg["normalization"]["event_transition_rules"]
    registry_config = read_json(registry_path)
    rules = read_json(rules_path)
    if rules.get("status") != "READY":
        raise ValueError("Event rules must be READY")
    registry = MetricRegistry(registry_config)
    config_hashes = {
        str(p): sha256_file(p)
        for p in (Path(cfg["_config_path"]), registry_path, rules_path)
    }
    code_hashes = {
        str(p): sha256_file(p)
        for p in (
            Path(__file__),
            Path(__file__).with_name("normalization.py"),
            Path(__file__).with_name("common.py"),
        )
    }
    reports = []
    all_targets = []
    unresolved = []
    for position, plan in enumerate(plans, start=1):
        c, sources = plan["collection"], plan["sources"]
        company, quarter = c["company"], c["quarter"]
        cutoff = c["retrieval_as_of"]
        node_rows = read_csv(c["paths"]["nodes"])
        nodes = _unique(node_rows, "node_id", c["paths"]["nodes"])
        search = _unique(
            read_csv(c["paths"]["search"]), "node_id", c["paths"]["search"]
        )
        node_metadata = {}
        for node_id, row in nodes.items():
            available, field = canonical_available_time(search[node_id])
            if not is_available_by(available, cutoff):
                raise ValueError(f"Future node: {node_id}")
            node_metadata[node_id] = {
                "node_id": node_id,
                "company": company,
                "source_quarter": quarter,
                "company_id": row["company_id"],
                "canonical_type": TYPE_MAP[row["layer"]],
                "layer": row["layer"],
                "node_type": row["node_type"],
                "label": row["label"],
                "source_status": row["status"],
                "available_time": available,
                "availability_source_field": field,
                "source_node_registry": c["paths"]["nodes"],
                "source_search_index": c["paths"]["search"],
                "attribute_metadata_node_id": (
                    node_id if row["layer"] == "ATTRIBUTE" else None
                ),
                "event_metadata_node_id": (
                    node_id if row["node_type"] == "Event" else None
                ),
            }
        attribute_evidence = _evidence_index(
            sources["attribute_evidence"], "attribute_id", cutoff
        )
        event_evidence = _evidence_index(
            sources["event_evidence"], "subject_node_id", cutoff
        )
        attr_rows = read_csv(sources["attributes"])
        event_rows = read_csv(sources["events"])
        attr_map = _unique(attr_rows, "attribute_id", str(sources["attributes"]))
        event_map = _event_groups(event_rows)
        expected_attributes = {
            key for key, row in nodes.items() if row["layer"] == "ATTRIBUTE"
        }
        expected_events = {
            key for key, row in nodes.items() if row["node_type"] == "Event"
        }
        if set(attr_map) != expected_attributes or set(event_map) != expected_events:
            raise ValueError(
                f"{company}/{quarter}: source metadata and frozen registry IDs differ"
            )
        attr_row_numbers = {r["attribute_id"]: n for n, r in enumerate(attr_rows, 2)}
        event_row_numbers = {
            node_id: row["_source_csv_rows"][0] for node_id, row in event_map.items()
        }
        attrs = [
            _attribute(
                row,
                sources["attributes"],
                attr_row_numbers[node_id],
                node_metadata[node_id],
                attribute_evidence[node_id],
                registry,
                cutoff,
            )
            for node_id, row in sorted(attr_map.items())
        ]
        events = [
            _event(
                row,
                sources["events"],
                event_row_numbers[node_id],
                node_metadata[node_id],
                event_evidence[node_id],
                rules,
                cutoff,
            )
            for node_id, row in sorted(event_map.items())
        ]
        entities = [
            row for row in read_csv(sources["entities"]) if row["entity_id"] in nodes
        ]
        selected = [
            q
            for q in questions
            if (q["company"], q["source_quarter"]) == (company, quarter)
        ]
        targets = [
            _question_target(q, attrs, entities, registry, rules) for q in selected
        ]
        for a in attrs:
            if a["metric_mapping_status"] in {
                "SOURCE_ID_PRESERVED",
                "CONFLICTING_ID_AND_NAME",
            }:
                unresolved.append(
                    {
                        "company": company,
                        "quarter": quarter,
                        "kind": "attribute_metric",
                        "identifier": a["node_id"],
                        "reason": a["metric_mapping_status"],
                        "source_metric_id": a["source_metric_id"],
                    }
                )
        for e in events:
            if e["event_stage"] == "unknown":
                unresolved.append(
                    {
                        "company": company,
                        "quarter": quarter,
                        "kind": "event_stage",
                        "identifier": e["node_id"],
                        "reason": e["stage_status"],
                    }
                )
        for target in targets:
            if target["unresolved_reason"]:
                unresolved.append(
                    {
                        "company": company,
                        "quarter": quarter,
                        "kind": "question_target",
                        "identifier": target["sample_id"],
                        "reason": target["unresolved_reason"],
                    }
                )
        target_counts = Counter(t["task_type"] for t in targets)
        numeric = [t for t in targets if t["task_type"] == "numeric"]
        event_targets = [t for t in targets if t["task_type"] == "event"]
        out_dir = output / "02_indexes" / company / quarter
        sidecars = {
            "node_metadata.jsonl": [node_metadata[key] for key in sorted(nodes)],
            "attribute_metadata.jsonl": attrs,
            "event_metadata.jsonl": events,
            "question_targets.jsonl": targets,
        }
        for name, records in sidecars.items():
            write_jsonl(out_dir / name, records)
        record = {
            "status": (
                "READY_WITH_UNRESOLVED"
                if any(t["unresolved_reason"] for t in targets)
                or any(e["event_stage"] == "unknown" for e in events)
                else "READY"
            ),
            "company": company,
            "quarter": quarter,
            "information_cutoff": cutoff,
            "original_node_rows": len(node_rows),
            "unique_nodes": len(nodes),
            "exact_duplicate_source_node_rows": len(node_rows) - len(nodes),
            "attributes": len(attrs),
            "events": len(events),
            "source_event_rows": len(event_rows),
            "event_source_mentions_combined": len(event_rows) - len(events),
            "questions": len(targets),
            "task_counts": dict(target_counts),
            "numeric_target_metrics_resolved": sum(
                t["metric_id"] is not None for t in numeric
            ),
            "numeric_anchors_available": sum(
                t["anchor_status"] == "AVAILABLE" for t in numeric
            ),
            "numeric_anchors_missing": sum(
                t["anchor_status"] == "MISSING" for t in numeric
            ),
            "numeric_anchors_ambiguous": sum(
                t["anchor_status"] == "AMBIGUOUS_VALUES" for t in numeric
            ),
            "event_target_families_resolved": sum(
                t["event_family"] is not None for t in event_targets
            ),
            "event_stages_resolved": sum(e["event_stage"] != "unknown" for e in events),
            "unit_counts": dict(Counter(a["unit_status"] for a in attrs)),
            "candidate_settings": str(plan["settings"]),
            "candidate_settings_sha256": sha256_file(plan["settings"]),
            "graph_source_paths": c["paths"],
            "source_files": {str(p): input_hashes[str(p)] for p in sources.values()},
            "source_graph_fingerprints": c["file_sha256"],
            "config_sha256": config_hashes,
            "code_sha256": code_hashes,
            "sidecars": {
                name: {
                    "path": str(out_dir / name),
                    "rows": len(records),
                    "sha256": sha256_file(out_dir / name),
                }
                for name, records in sidecars.items()
            },
            "model_calls": 0,
            "api_calls": 0,
        }
        write_json(out_dir / "index_manifest.json", record)
        reports.append(record)
        all_targets.extend(targets)
        print(
            f"[{position}/{len(plans)}] {company} {quarter}: PREPARED "
            f"nodes={len(nodes)} numeric_anchors={record['numeric_anchors_available']}/{len(numeric)}",
            flush=True,
        )
    changed = [
        p
        for p, digest in (input_hashes | config_hashes | code_hashes).items()
        if sha256_file(p) != digest
    ]
    if changed:
        raise ValueError(f"Inputs changed during preparation: {changed}")
    if len(all_targets) != cfg["experiment"]["expected_total_questions"]:
        raise ValueError("Prepared question count differs from experiment contract")
    if len({t["sample_id"] for t in all_targets}) != len(all_targets):
        raise ValueError("Duplicate prepared sample IDs")
    write_jsonl(output / "02_indexes/question_targets.jsonl", all_targets)
    write_jsonl(output / "02_indexes/unresolved_metadata.jsonl", unresolved)
    totals = {
        key: sum(r[key] for r in reports)
        for key in (
            "unique_nodes",
            "attributes",
            "events",
            "questions",
            "numeric_target_metrics_resolved",
            "numeric_anchors_available",
            "numeric_anchors_missing",
            "numeric_anchors_ambiguous",
            "event_target_families_resolved",
            "event_stages_resolved",
        )
    }
    result = {
        "status": "COMPLETED_WITH_UNRESOLVED_METADATA" if unresolved else "COMPLETED",
        "baseline": "M1QuadGraph",
        "stage": "02",
        "collections": len(reports),
        "collections_prepared": len(reports),
        **totals,
        "source_graphs_modified": 0,
        "source_hashes_verified": len(input_hashes),
        "evaluation_labels_read": False,
        "model_calls": 0,
        "api_calls": 0,
        "unresolved_counts": dict(Counter(row["kind"] for row in unresolved)),
        "data_policy": cfg["adapter"]["data_policy"],
        "metadata_policy": "existing_node_ids_only_no_node_or_edge_additions",
        "semantic_role_classification": "DEFERRED_TO_03",
        "records": reports,
    }
    write_json(output / "02_indexes/index_manifest.json", result)
    write_json(
        output / "00_config/normalization_manifest.json",
        {
            "status": result["status"],
            "version": registry_config["version"],
            "registry_paths_and_hashes": config_hashes,
            "code_sha256": code_hashes,
            "sources": input_hashes,
            "source_modifications": 0,
            "evaluation_labels_read": False,
            "api_calls": 0,
            "canonical_metric_definitions": len(registry.metrics),
            "unresolved_policy": cfg["normalization"]["unresolved_metadata_policy"],
        },
    )
    for source in (registry_path, rules_path, Path(cfg["_config_path"])):
        (output / "00_config" / source.name).write_bytes(source.read_bytes())
    return result
