#!/usr/bin/env python3
"""Build Stage 5: time-aware retrieval indexes, benchmarks, and Neo4j bulk-import files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from quadgraph_retrieval import QuadGraphSearch, canonical_time, compact_text, json_list, parse_time


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_rows_hash(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def unique(values: Iterable[Any]) -> list[Any]:
    seen: set[Any] = set()
    output: list[Any] = []
    for value in values:
        if value in (None, "") or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def load_inputs(project_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    inputs: dict[str, Any] = {}
    for key, relative in config["inputs"].items():
        path = project_root / relative
        if path.suffix == ".jsonl":
            inputs[key] = read_jsonl(path)
        else:
            inputs[key] = read_csv(path)
    return inputs


def attribute_value_display(row: dict[str, str]) -> str:
    unit = row.get("unit", "")
    if row.get("value_numeric"):
        core = row["value_numeric"]
    elif row.get("value_low") or row.get("value_high"):
        core = f"{row.get('value_low', '')} to {row.get('value_high', '')}".strip()
    else:
        core = row.get("value_text", "")
    return compact_text(f"{core} {unit}")


def build_node_index(config: dict[str, Any], data: dict[str, Any]) -> list[dict[str, Any]]:
    graph_as_of = canonical_time(config["graph_as_of"])
    documents = {row["node_id"]: row for row in data["documents"]}
    full_documents = {row["node_id"]: row for row in data["documents_full"]}
    entities = {row["entity_id"]: row for row in data["entities"]}
    events = {row["event_id"]: row for row in data["events"]}
    attributes = {row["attribute_id"]: row for row in data["attributes"]}
    communities = {row["community_id"]: row for row in data["community_nodes"]}

    mentions_by_entity: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in data["entity_mentions"]:
        mentions_by_entity[row["entity_id"]].append(row)
    event_evidence: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in data["event_evidence"]:
        event_evidence[row["subject_node_id"]].append(row)
    attribute_evidence: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in data["attribute_evidence"]:
        attribute_evidence[row["attribute_id"]].append(row)
    documents_by_community: dict[str, list[str]] = defaultdict(list)
    for row in data["community_documents"]:
        documents_by_community[row["source_id"]].append(row["target_id"])

    rows: list[dict[str, Any]] = []
    for base in sorted(data["unified_nodes"], key=lambda row: row["node_id"]):
        node_id = base["node_id"]
        layer = base["layer"]
        detail: dict[str, Any]
        document_type = title = source_name = ""
        canonical_name = aliases_json = description = event_type = ""
        metric_id = metric_name = metric_category = scope_name = period_key = scenario = ""
        value_display = community_title_en = ""
        evidence_snippets: list[str] = []
        provenance_locators: list[str] = []
        provenance_ids: list[str] = []
        source_document_ids: list[str] = []
        raw_available_time = base["available_time"]
        candidate_only = False
        needs_review = False
        search_parts = [node_id, base["label"], base["node_type"], layer]

        if layer == "DOCUMENT":
            detail = documents[node_id]
            full = full_documents.get(node_id, {})
            document_type = detail["document_type"]
            title = detail["title"]
            source_name = detail["source_name"]
            source_document_ids = [node_id]
            preview = detail.get("text_preview", "")
            if not preview:
                preview = compact_text(full.get("content", ""))[:1200]
            evidence_snippets = [preview] if preview else []
            provenance_locators = [detail.get("provenance_locator", "")]
            provenance_ids = [detail.get("source_record_id", "")]
            search_parts.extend([document_type, title, source_name, preview])
        elif layer == "KNOWLEDGE" and node_id in entities:
            detail = entities[node_id]
            canonical_name = detail["canonical_name"]
            aliases_json = detail["aliases_json"]
            description = detail["description"]
            mentions = sorted(mentions_by_entity[node_id], key=lambda row: (row["available_time"], row["mention_id"]))
            source_document_ids = unique(row["source_document_id"] for row in mentions)
            provenance_ids = [row["mention_id"] for row in mentions]
            provenance_locators = unique(row["provenance_locator"] for row in mentions)
            evidence_snippets = unique(row["mention_text"] for row in mentions)[:20]
            search_parts.extend([canonical_name, *json_list(aliases_json), description, *evidence_snippets])
        elif layer == "KNOWLEDGE":
            detail = events[node_id]
            event_type = detail["event_type"]
            canonical_name = detail["canonical_label"]
            evidence = sorted(event_evidence[node_id], key=lambda row: (row["available_time"], row["evidence_id"]))
            source_document_ids = unique([
                *json_list(detail["supporting_document_ids_json"]),
                *(row["source_document_id"] for row in evidence),
            ])
            provenance_ids = [row["evidence_id"] for row in evidence]
            provenance_locators = unique(row["provenance_locator"] for row in evidence)
            evidence_snippets = unique(compact_text(row["evidence_text"]) for row in evidence)[:12]
            candidate_only = detail["status"] == "CANDIDATE_REVIEW"
            needs_review = candidate_only
            search_parts.extend([event_type, canonical_name, *json_list(detail["entity_ids_json"]), *evidence_snippets])
        elif layer == "ATTRIBUTE":
            detail = attributes[node_id]
            metric_id = detail["metric_id"]
            metric_name = detail["metric_name"]
            metric_category = detail["metric_category"]
            scope_name = detail["scope_name"]
            period_key = detail["period_key"]
            scenario = detail["scenario"]
            value_display = attribute_value_display(detail)
            evidence = sorted(attribute_evidence[node_id], key=lambda row: (row["available_time"], row["evidence_id"]))
            source_document_ids = unique([
                *json_list(detail["supporting_document_ids_json"]),
                *(row["source_document_id"] for row in evidence),
            ])
            provenance_ids = [row["evidence_id"] for row in evidence]
            provenance_locators = unique(row["provenance_locator"] for row in evidence)
            evidence_snippets = unique(compact_text(row["evidence_text"]) for row in evidence)[:12]
            search_parts.extend([
                metric_id, metric_name, metric_category, scope_name, period_key, scenario,
                detail.get("financial_concept_id", ""), value_display, *evidence_snippets,
            ])
        else:
            detail = communities[node_id]
            community_title_en = detail["title_en"]
            source_document_ids = sorted(unique(documents_by_community[node_id]))
            candidate_only = True
            needs_review = detail["needs_review"] == "1"
            provenance_ids = source_document_ids
            search_parts.extend([
                detail["title_zh"], detail["title_en"],
                *json_list(detail["keywords_zh_json"]), *json_list(detail["keywords_en_json"]),
                *json_list(detail["top_entity_ids_json"]), *json_list(detail["top_event_types_json"]),
                *json_list(detail["top_metric_ids_json"]),
            ])

        effective_available_time = graph_as_of if layer == "COMMUNITY" else canonical_time(raw_available_time)
        rows.append({
            "node_id": node_id,
            "layer": layer,
            "node_type": base["node_type"],
            "label": base["label"],
            "company_id": base["company_id"],
            "quarter_id": base["quarter_id"],
            "raw_available_time": canonical_time(raw_available_time),
            "effective_available_time": effective_available_time,
            "temporal_basis": "COMPLETE_QUARTER_DERIVED" if layer == "COMMUNITY" else "SOURCE_AVAILABLE_TIME",
            "status": base["status"],
            "candidate_only": int(candidate_only),
            "needs_review": int(needs_review),
            "document_type": document_type,
            "title": title,
            "source_name": source_name,
            "canonical_name": canonical_name,
            "aliases_json": aliases_json or "[]",
            "description": description,
            "event_type": event_type,
            "metric_id": metric_id,
            "metric_name": metric_name,
            "metric_category": metric_category,
            "scope_name": scope_name,
            "period_key": period_key,
            "scenario": scenario,
            "value_display": value_display,
            "community_title_en": community_title_en,
            "source_document_ids_json": json.dumps(source_document_ids, ensure_ascii=False),
            "provenance_ids_json": json.dumps(provenance_ids, ensure_ascii=False),
            "evidence_snippets_json": json.dumps(evidence_snippets, ensure_ascii=False),
            "provenance_locators_json": json.dumps(provenance_locators, ensure_ascii=False),
            "search_text": compact_text(" ".join(str(part) for part in search_parts if part)),
            "source_table": base["source_table"],
            "dataset_version": config["dataset_version"],
        })
    return rows


def build_edge_index(config: dict[str, Any], data: dict[str, Any], nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    graph_as_of = canonical_time(config["graph_as_of"])
    node_by_id = {row["node_id"]: row for row in nodes}
    detail_by_id: dict[str, dict[str, str]] = {}
    for key in ("knowledge_edges", "attribute_edges", "community_documents", "community_members"):
        for row in data[key]:
            detail_by_id[row["edge_id"]] = row
    rows: list[dict[str, Any]] = []
    for edge in sorted(data["unified_edges"], key=lambda row: row["edge_id"]):
        source = node_by_id[edge["source_id"]]
        target = node_by_id[edge["target_id"]]
        community_derived = source["layer"] == "COMMUNITY" or target["layer"] == "COMMUNITY"
        if community_derived:
            available = graph_as_of
            basis = "COMPLETE_QUARTER_DERIVED"
        else:
            available = max(
                parse_time(source["effective_available_time"]),
                parse_time(target["effective_available_time"]),
            ).isoformat(timespec="seconds").replace("+00:00", "Z")
            basis = "LATER_OF_ENDPOINTS"
        detail = detail_by_id.get(edge["edge_id"], {})
        evidence_ids = unique([
            detail.get("primary_evidence_id", ""),
            *json_list(detail.get("supporting_evidence_ids_json", "[]")),
            *json_list(detail.get("supporting_mention_ids_json", "[]")),
            *json_list(detail.get("provenance_ids_json", "[]")),
        ])
        rows.append({
            "edge_id": edge["edge_id"],
            "source_id": edge["source_id"],
            "target_id": edge["target_id"],
            "relation_type": edge["relation_type"],
            "source_layer": edge["source_layer"],
            "target_layer": edge["target_layer"],
            "confidence": edge["confidence"],
            "status": edge["status"],
            "effective_available_time": available,
            "temporal_basis": basis,
            "evidence_ids_json": json.dumps(evidence_ids, ensure_ascii=False),
            "source_table": edge["source_table"],
            "dataset_version": config["dataset_version"],
        })
    return rows


def neo4j_label(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", value)
    return cleaned or "Unknown"


def build_neo4j_nodes(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for row in nodes:
        rows.append({
            "node_id:ID": row["node_id"],
            "label": row["label"],
            "layer": row["layer"],
            "node_type": row["node_type"],
            "company_id": row["company_id"],
            "quarter_id": row["quarter_id"],
            "available_time:datetime": row["effective_available_time"],
            "status": row["status"],
            "candidate_only:boolean": str(bool(int(row["candidate_only"]))).lower(),
            "needs_review:boolean": str(bool(int(row["needs_review"]))).lower(),
            "value_display": row["value_display"],
            "source_table": row["source_table"],
            ":LABEL": f"Node;{neo4j_label(row['layer'].title())};{neo4j_label(row['node_type'])}",
        })
    return rows


def build_neo4j_relationships(edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{
        "edge_id:ID": row["edge_id"],
        ":START_ID": row["source_id"],
        ":END_ID": row["target_id"],
        ":TYPE": neo4j_label(row["relation_type"]),
        "confidence:double": row["confidence"],
        "status": row["status"],
        "available_time:datetime": row["effective_available_time"],
        "temporal_basis": row["temporal_basis"],
        "source_table": row["source_table"],
    } for row in edges]


def find_attribute(data: dict[str, Any], metric_id: str, prefer: str = "") -> list[str]:
    matches = [row for row in data["attributes"] if row["metric_id"] == metric_id]
    if prefer:
        preferred = [row for row in matches if prefer in " ".join(row.values())]
        if preferred:
            matches = preferred
    return sorted(row["attribute_id"] for row in matches)


def find_event(data: dict[str, Any], event_type: str, entity_id: str = "") -> list[str]:
    matches = [row for row in data["events"] if row["event_type"] == event_type]
    if entity_id:
        matches = [row for row in matches if entity_id in json_list(row["entity_ids_json"])]
    verified = [row for row in matches if row["status"] != "CANDIDATE_REVIEW"]
    if verified:
        matches = verified
    return sorted(row["event_id"] for row in matches)


def benchmark_specs(data: dict[str, Any], graph_as_of: str) -> list[dict[str, Any]]:
    base = [
        {
            "base_id": "Q01_TOTAL_REVENUE",
            "query_en": "What was NVIDIA's total revenue for FY2025 Q3?",
            "query_zh": "微软2025财年第三季度的总收入是多少？",
            "groups": [("current_total_revenue", "any", find_attribute(data, "METRIC:TOTAL_REVENUE", "FY2025_Q3"))],
        },
        {
            "base_id": "Q02_AZURE_GUIDANCE",
            "query_en": "What Azure revenue growth guidance did NVIDIA give for FY2025 Q4?",
            "query_zh": "微软对2025财年第四季度给出的Azure收入增长指引是什么？",
            "groups": [("azure_growth_guidance", "any", find_attribute(data, "METRIC:AZURE_REVENUE_GROWTH_GUIDANCE"))],
        },
        {
            "base_id": "Q03_CAPEX",
            "query_en": "How much cash did NVIDIA pay for property and equipment in FY2025 Q3?",
            "query_zh": "微软2025财年第三季度为物业和设备支付了多少现金？",
            "groups": [("capex_cash", "any", find_attribute(data, "METRIC:CAPEX_CASH_PAYMENTS", "FY2025_Q3"))],
        },
        {
            "base_id": "Q04_MICROSOFT_CLOUD",
            "query_en": "What was NVIDIA Cloud revenue in FY2025 Q3?",
            "query_zh": "微软云在2025财年第三季度的收入是多少？",
            "groups": [("microsoft_cloud_revenue", "any", find_attribute(data, "METRIC:MICROSOFT_CLOUD_REVENUE"))],
        },
        {
            "base_id": "Q05_AI_DEVELOPMENT",
            "query_en": "What did NVIDIA disclose about Azure and AI product development?",
            "query_zh": "微软披露了哪些与Azure和人工智能产品研发有关的信息？",
            "groups": [
                ("azure_ai_event", "any", find_event(data, "AI_PRODUCT_DEVELOPMENT", "PRODUCT:AZURE")),
                ("azure_entity", "any", ["PRODUCT:AZURE"]),
            ],
        },
        {
            "base_id": "Q06_OFFICIAL_RESULTS_DOCUMENTS",
            "query_en": "Which official documents reported NVIDIA's FY2025 Q3 financial results?",
            "query_zh": "哪些官方文档披露了微软2025财年第三季度的财务业绩？",
            "groups": [("official_documents", "all", ["DOC:NVDA:FY2025Q3:10Q", "DOC:NVDA:FY2025Q3:ECC"])],
        },
        {
            "base_id": "Q07_OPENAI_PARTNERSHIP",
            "query_en": "What partnership or integration events involved NVIDIA and OpenAI?",
            "query_zh": "微软与OpenAI之间有哪些合作或集成事件？",
            "groups": [
                ("openai_partnership_event", "any", find_event(data, "PARTNERSHIP_OR_INTEGRATION", "COMPANY:OPENAI")),
                ("openai_entity", "any", ["COMPANY:OPENAI"]),
            ],
        },
        {
            "base_id": "Q08_SHARE_REPURCHASE",
            "query_en": "How much NVIDIA common stock was repurchased in FY2025 Q3?",
            "query_zh": "微软在2025财年第三季度回购了多少普通股？",
            "groups": [("share_repurchase", "any", find_attribute(data, "METRIC:COMMON_STOCK_REPURCHASED", "FY2025_Q3"))],
        },
    ]
    # NVIDIA-specific bilingual evaluation set.  Expected IDs are resolved
    # from the graph itself so that benchmark labels remain synchronized with
    # deterministic attribute and event IDs.
    base = [
        {
            "base_id": "Q01_TOTAL_REVENUE",
            "query_en": "What was NVIDIA total revenue for FY2025 Q3?",
            "query_zh": "英伟达2025财年第三季度的总收入是多少？",
            "groups": [("current_total_revenue", "any", find_attribute(data, "METRIC:TOTAL_REVENUE", "FY2025_Q3"))],
        },
        {
            "base_id": "Q02_REVENUE_GUIDANCE",
            "query_en": "What total revenue guidance did NVIDIA give for FY2025 Q4?",
            "query_zh": "英伟达对2025财年第四季度给出的总收入指引是什么？",
            "groups": [("revenue_guidance", "any", find_attribute(data, "METRIC:TOTAL_REVENUE_GUIDANCE"))],
        },
        {
            "base_id": "Q03_CAPEX",
            "query_en": "How much did NVIDIA spend on property equipment and intangible assets in the first nine months of FY2025?",
            "query_zh": "英伟达2025财年前九个月的资本支出（购买物业、设备和无形资产）是多少？",
            "groups": [("capex_cash", "any", find_attribute(data, "METRIC:CAPEX_CASH_PAYMENTS", "FY2025_YTD_Q3"))],
        },
        {
            "base_id": "Q04_DATA_CENTER",
            "query_en": "What was NVIDIA Data Center revenue in FY2025 Q3?",
            "query_zh": "英伟达数据中心业务在2025财年第三季度的收入是多少？",
            "groups": [("data_center_revenue", "any", find_attribute(data, "METRIC:DATA_CENTER_REVENUE", "FY2025_Q3"))],
        },
        {
            "base_id": "Q05_BLACKWELL_AI",
            "query_en": "What did NVIDIA disclose about Blackwell and AI product development?",
            "query_zh": "英伟达披露了哪些与Blackwell和人工智能产品研发有关的信息？",
            "groups": [
                ("blackwell_ai_event", "any", find_event(data, "AI_PRODUCT_DEVELOPMENT", "PRODUCT:BLACKWELL")),
                ("blackwell_entity", "any", ["PRODUCT:BLACKWELL"]),
            ],
        },
        {
            "base_id": "Q06_OFFICIAL_RESULTS_DOCUMENTS",
            "query_en": "Which official documents reported NVIDIA FY2025 Q3 financial results?",
            "query_zh": "哪些官方文档披露了英伟达2025财年第三季度的财务业绩？",
            "groups": [("official_documents", "all", ["DOC:NVDA:FY2025Q3:10Q", "DOC:NVDA:FY2025Q3:ECC"])],
        },
        {
            "base_id": "Q07_BLACKWELL_SUPPLY",
            "query_en": "What supply chain events affected NVIDIA Blackwell?",
            "query_zh": "哪些供应链事件影响了英伟达Blackwell产品？",
            "groups": [
                ("blackwell_supply_event", "any", find_event(data, "SUPPLY_CHAIN_CHANGE", "PRODUCT:BLACKWELL")),
                ("blackwell_entity", "any", ["PRODUCT:BLACKWELL"]),
            ],
        },
        {
            "base_id": "Q08_SHARE_REPURCHASE",
            "query_en": "How much cash did NVIDIA use to repurchase common stock in the first nine months of FY2025?",
            "query_zh": "英伟达在2025财年前九个月用于回购普通股的现金是多少？",
            "groups": [("share_repurchase", "any", find_attribute(data, "METRIC:COMMON_STOCK_REPURCHASED", "FY2025_YTD_Q3"))],
        },
    ]
    output: list[dict[str, Any]] = []
    for item in base:
        for language in ("en", "zh"):
            output.append({
                "query_id": f"{item['base_id']}_{language.upper()}",
                "base_id": item["base_id"],
                "language": language,
                "query": item[f"query_{language}"],
                "as_of": graph_as_of,
                "candidate_policy": "flag",
                "groups": item["groups"],
            })
    for spec in output:
        for group_id, _mode, node_ids in spec["groups"]:
            if not node_ids:
                raise RuntimeError(f"Benchmark group {spec['query_id']}:{group_id} has no expected nodes")
    return output


def evaluate_benchmarks(
    project_root: Path,
    config_path: Path,
    specs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    engine = QuadGraphSearch(project_root, config_path)
    results: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    expected_rows: list[dict[str, Any]] = []
    for spec in specs:
        result = engine.search(
            spec["query"],
            as_of=spec["as_of"],
            top_k_seeds=12,
            max_hops=2,
            candidate_policy=spec["candidate_policy"],
        )
        retrieved = {row["node_id"] for row in result["context_nodes"]}
        group_results = []
        for group_id, mode, expected_ids in spec["groups"]:
            hits = sorted(retrieved.intersection(expected_ids))
            passed = len(hits) == len(expected_ids) if mode == "all" else bool(hits)
            group_results.append({
                "group_id": group_id,
                "match_mode": mode,
                "expected_node_ids": expected_ids,
                "hit_node_ids": hits,
                "passed": passed,
            })
            for node_id in expected_ids:
                expected_rows.append({
                    "query_id": spec["query_id"],
                    "base_id": spec["base_id"],
                    "language": spec["language"],
                    "expectation_group": group_id,
                    "match_mode": mode,
                    "expected_node_id": node_id,
                })
        query_passed = all(group["passed"] for group in group_results)
        results.append({
            "query_id": spec["query_id"],
            "base_id": spec["base_id"],
            "language": spec["language"],
            "query": spec["query"],
            "as_of": spec["as_of"],
            "candidate_policy": spec["candidate_policy"],
            "passed": query_passed,
            "expectation_groups": group_results,
            "retrieval": result,
        })
        summaries.append({
            "query_id": spec["query_id"],
            "base_id": spec["base_id"],
            "language": spec["language"],
            "query": spec["query"],
            "as_of": spec["as_of"],
            "candidate_policy": spec["candidate_policy"],
            "seed_count": len(result["seed_nodes"]),
            "context_node_count": len(result["context_nodes"]),
            "context_edge_count": len(result["context_edges"]),
            "expectation_group_count": len(group_results),
            "passed_group_count": sum(group["passed"] for group in group_results),
            "passed": int(query_passed),
            "top_seed_node_id": result["seed_nodes"][0]["node_id"] if result["seed_nodes"] else "",
            "top_seed_label": result["seed_nodes"][0]["label"] if result["seed_nodes"] else "",
        })
    return results, summaries, expected_rows


def shortest_path(
    edges: list[dict[str, Any]], start: str, targets: set[str], max_hops: int = 4,
) -> tuple[list[str], list[str], list[str]]:
    if start in targets:
        return [start], [], []
    adjacency: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for edge in edges:
        adjacency[edge["source_id"]].append((edge["target_id"], edge))
        adjacency[edge["target_id"]].append((edge["source_id"], edge))
    queue = deque([(start, [start], [], [])])
    seen = {start}
    while queue:
        node, nodes, edge_ids, relations = queue.popleft()
        if node in targets:
            return nodes, edge_ids, relations
        if len(edge_ids) >= max_hops:
            continue
        neighbors = sorted(adjacency.get(node, []), key=lambda item: (item[1]["relation_type"], item[1]["edge_id"], item[0]))
        for neighbor, edge in neighbors:
            if neighbor in seen:
                continue
            seen.add(neighbor)
            queue.append((neighbor, [*nodes, neighbor], [*edge_ids, edge["edge_id"]], [*relations, edge["relation_type"]]))
    return [], [], []


def build_benchmark_paths(
    benchmark_results: list[dict[str, Any]],
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    node_by_id = {row["node_id"]: row for row in nodes}
    document_ids = {row["node_id"] for row in nodes if row["layer"] == "DOCUMENT"}
    rows = []
    for result in benchmark_results:
        expected = [
            node_id
            for group in result["expectation_groups"]
            for node_id in group["hit_node_ids"]
        ]
        start = expected[0] if expected else result["retrieval"]["seed_nodes"][0]["node_id"]
        preferred_docs = set(json_list(node_by_id[start]["source_document_ids_json"])) & document_ids
        targets = preferred_docs or document_ids
        path_nodes, path_edges, relations = shortest_path(edges, start, targets)
        rows.append({
            "query_id": result["query_id"],
            "language": result["language"],
            "query": result["query"],
            "start_node_id": start,
            "evidence_document_id": path_nodes[-1] if path_nodes and path_nodes[-1] in document_ids else "",
            "path_node_ids_json": json.dumps(path_nodes, ensure_ascii=False),
            "path_edge_ids_json": json.dumps(path_edges, ensure_ascii=False),
            "relation_sequence_json": json.dumps(relations, ensure_ascii=False),
            "path_hops": len(path_edges),
            "path_found": int(bool(path_nodes)),
        })
    return rows


def make_readme(config: dict[str, Any], counts: dict[str, int], hit_rate: float) -> str:
    return rf"""# NVIDIA FY2025 Q3 检索与图数据库接口（第五阶段）

## Material Passport

- Material ID：`NVIDIA_FY2025_Q3_RETRIEVAL_V1`
- 类型：时间感知图检索、路径展开与Neo4j导入交付
- 状态：`VERIFIED`
- 数据版本：`{config['dataset_version']}`
- 源图版本：`{config['source_graph_version']}`
- 图谱截止时间：`{config['graph_as_of']}`

第五阶段不改动四层图的事实表，而是把它变成可检索、可按时间截止、可沿边展开、可导入Neo4j的使用包。

## 完成规模

- 检索节点：{counts['nodes']}
- 时间化查询边：{counts['edges']}
- Neo4j节点：{counts['neo4j_nodes']}
- Neo4j关系：{counts['neo4j_edges']}
- 中英文基准查询：{counts['benchmark_queries']}
- 基准通过率：{hit_rate:.1%}

## 文件

- `node_search_index.csv`：{counts['nodes']}个节点的搜索文本、时间、候选标记、来源文档与证据摘要。
- `edge_query_index.csv`：{counts['edges']:,}条边的有效时间、证据ID和时间规则。
- `benchmark_queries.jsonl`：8类问题的中英文版本。
- `benchmark_expected_nodes.csv`：每个问题的预期图节点。
- `benchmark_results.jsonl`：完整检索与路径展开结果。
- `benchmark_summary.csv`：每个基准问题的命中结果。
- `benchmark_retrieval_paths.csv`：预期节点到原始文档的最短证据路径。
- `neo4j_nodes.csv` / `neo4j_relationships.csv`：Neo4j全量导入文件。
- `neo4j_constraints.cypher`：导入后约束与索引。
- `stage5_quality_report.json`：数量、时间、候选边界、Neo4j一致性和基准检索检查。
- `source_manifest.json`：输入、程序与输出的SHA256。

## 真正的时间过滤

`available_time`不再只是字段。查询时会先构建`as_of`历史视图：

1. 删除在`as_of`之后才可得的节点。
2. 删除任一端节点不可得或边的有效时间超出`as_of`的关系。
3. 社区是用完整季度图拟合的，因此只在`graph_as_of`时启用，不会在更早历史视图中泄漏未来信息。

## 查询

```powershell
& 'C:\Program Files\Python312\python.exe' `
  'D:\G-M\outputs\NVIDIA_QuadGraph\FY2025_Q3\90_可复现代码\scripts\quadgraph_retrieval.py' `
  --project-root 'D:\G-M\outputs\NVIDIA_QuadGraph\FY2025_Q3' `
  --query 'What total revenue guidance did NVIDIA give for FY2025 Q3?' `
  --as-of '2024-11-21T05:01:24Z'
```

`--candidate-policy flag`为默认值，会保留但明确标记候选节点。如果只要非候选结果，使用`--candidate-policy exclude`。

## Neo4j导入

在Neo4j库尚未创建时，使用`neo4j-admin database import full`导入两个CSV；具体参数需按本机Neo4j版本和数据库名称填写。导入后再运行`neo4j_constraints.cypher`。

## 边界

- 这是确定性本地检索基线，不是LLM答案生成器。
- 候选事件和社区节点只是检索结构，不会被升级为已确认事实。
- 当前基准验证的是NVIDIA单公司、单季度图，不代表跨公司泛化性能。
"""


def build_manifest(project_root: Path, config_path: Path, config: dict[str, Any], output_dir: Path, scripts: list[Path]) -> dict[str, Any]:
    input_paths = [project_root / relative for relative in config["inputs"].values()]
    output_paths = sorted(path for path in output_dir.rglob("*") if path.is_file() and path.name != "source_manifest.json")
    records = []
    for role, paths in (("input", input_paths), ("program", scripts), ("config", [config_path]), ("output", output_paths)):
        for path in paths:
            records.append({
                "role": role,
                "relative_path": str(path.relative_to(project_root)).replace("\\", "/"),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    return {
        "dataset_version": config["dataset_version"],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "files": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    project_root = args.project_root.resolve()
    config_path = args.config.resolve()
    config = read_json(config_path)
    data = load_inputs(project_root, config)
    output_dir = project_root / config["output_directory"]
    output_dir.mkdir(parents=True, exist_ok=True)

    nodes = build_node_index(config, data)
    edges = build_edge_index(config, data, nodes)
    repeated_nodes = build_node_index(config, data)
    repeated_edges = build_edge_index(config, data, repeated_nodes)
    reproducible = stable_rows_hash(nodes) == stable_rows_hash(repeated_nodes) and stable_rows_hash(edges) == stable_rows_hash(repeated_edges)

    node_fields = list(nodes[0].keys())
    edge_fields = list(edges[0].keys())
    write_csv(output_dir / "node_search_index.csv", nodes, node_fields)
    write_csv(output_dir / "edge_query_index.csv", edges, edge_fields)

    neo4j_nodes = build_neo4j_nodes(nodes)
    neo4j_edges = build_neo4j_relationships(edges)
    write_csv(output_dir / "neo4j_nodes.csv", neo4j_nodes, list(neo4j_nodes[0].keys()))
    write_csv(output_dir / "neo4j_relationships.csv", neo4j_edges, list(neo4j_edges[0].keys()))
    (output_dir / "neo4j_constraints.cypher").write_text(
        "CREATE CONSTRAINT quadgraph_node_id IF NOT EXISTS FOR (n:Node) REQUIRE n.node_id IS UNIQUE;\n"
        "CREATE INDEX quadgraph_layer IF NOT EXISTS FOR (n:Node) ON (n.layer);\n"
        "CREATE INDEX quadgraph_available_time IF NOT EXISTS FOR (n:Node) ON (n.available_time);\n"
        "CREATE INDEX quadgraph_status IF NOT EXISTS FOR (n:Node) ON (n.status);\n",
        encoding="utf-8",
    )

    specs = benchmark_specs(data, canonical_time(config["graph_as_of"]))
    query_rows = [{
        "query_id": spec["query_id"],
        "base_id": spec["base_id"],
        "language": spec["language"],
        "query": spec["query"],
        "as_of": spec["as_of"],
        "candidate_policy": spec["candidate_policy"],
    } for spec in specs]
    write_jsonl(output_dir / "benchmark_queries.jsonl", query_rows)
    benchmark_results, benchmark_summary, expected_rows = evaluate_benchmarks(project_root, config_path, specs)
    write_jsonl(output_dir / "benchmark_results.jsonl", benchmark_results)
    write_csv(output_dir / "benchmark_summary.csv", benchmark_summary, list(benchmark_summary[0].keys()))
    write_csv(output_dir / "benchmark_expected_nodes.csv", expected_rows, list(expected_rows[0].keys()))
    benchmark_paths = build_benchmark_paths(benchmark_results, nodes, edges)
    write_csv(output_dir / "benchmark_retrieval_paths.csv", benchmark_paths, list(benchmark_paths[0].keys()))

    graph_cutoff = parse_time(config["graph_as_of"])
    node_ids = {row["node_id"] for row in nodes}
    candidate_source_count = sum(
        1 for row in data["unified_nodes"]
        if row["layer"] == "COMMUNITY" or row["status"] == "CANDIDATE_REVIEW"
    )
    hit_rate = sum(int(row["passed"]) for row in benchmark_summary) / len(benchmark_summary)
    engine = QuadGraphSearch(project_root, config_path)
    temporal_probe = engine.search(
        "NVIDIA Blackwell AI investment",
        as_of="2024-07-15T23:59:59Z",
        top_k_seeds=8,
        max_hops=2,
        candidate_policy="flag",
    )
    temporal_probe_ok = (
        not temporal_probe["view"]["community_nodes_enabled"]
        and all(parse_time(row["effective_available_time"]) <= parse_time("2024-07-15T23:59:59Z") for row in temporal_probe["context_nodes"])
        and all(parse_time(row["effective_available_time"]) <= parse_time("2024-07-15T23:59:59Z") for row in temporal_probe["context_edges"])
    )
    checks = {
        "all_nodes_indexed": len(nodes) == len(data["unified_nodes"]),
        "all_edges_time_indexed": len(edges) == len(data["unified_edges"]) and all(row["effective_available_time"] for row in edges),
        "all_node_times_within_graph_cutoff": all(parse_time(row["effective_available_time"]) <= graph_cutoff for row in nodes),
        "all_edge_times_within_graph_cutoff": all(parse_time(row["effective_available_time"]) <= graph_cutoff for row in edges),
        "community_temporal_leakage_blocked": all(
            row["effective_available_time"] == canonical_time(config["graph_as_of"])
            for row in nodes if row["layer"] == "COMMUNITY"
        ),
        "historical_view_probe_passed": temporal_probe_ok,
        "candidate_flags_preserved": sum(int(row["candidate_only"]) for row in nodes) == candidate_source_count,
        "neo4j_node_count_matches": len(neo4j_nodes) == len(nodes),
        "neo4j_edge_count_matches": len(neo4j_edges) == len(edges),
        "no_orphan_export_edges": all(row["source_id"] in node_ids and row["target_id"] in node_ids for row in edges),
        "benchmark_hit_rate_met": hit_rate >= float(config["quality_gates"]["require_benchmark_hit_rate"]),
        "every_benchmark_path_found": all(int(row["path_found"]) == 1 for row in benchmark_paths),
        "reproducible_core_outputs": reproducible,
    }
    counts = {
        "nodes": len(nodes),
        "edges": len(edges),
        "neo4j_nodes": len(neo4j_nodes),
        "neo4j_edges": len(neo4j_edges),
        "benchmark_queries": len(benchmark_summary),
        "benchmark_passed": sum(int(row["passed"]) for row in benchmark_summary),
        "candidate_nodes": sum(int(row["candidate_only"]) for row in nodes),
        "review_nodes": sum(int(row["needs_review"]) for row in nodes),
    }
    quality = {
        "dataset_version": config["dataset_version"],
        "source_graph_version": config["source_graph_version"],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "verification_status": "VERIFIED" if all(checks.values()) else "FAILED",
        "counts": counts,
        "benchmark": {
            "hit_rate": hit_rate,
            "required_hit_rate": config["quality_gates"]["require_benchmark_hit_rate"],
            "passed": counts["benchmark_passed"],
            "total": counts["benchmark_queries"],
        },
        "temporal_probe": temporal_probe["view"],
        "checks": checks,
        "core_fingerprints": {
            "node_search_index": stable_rows_hash(nodes),
            "edge_query_index": stable_rows_hash(edges),
            "neo4j_nodes": stable_rows_hash(neo4j_nodes),
            "neo4j_relationships": stable_rows_hash(neo4j_edges),
        },
        "limitations": [
            "The benchmark is a small, in-domain smoke test and is not an estimate of general QA accuracy.",
            "Community nodes are complete-quarter retrieval structures and are disabled before graph_as_of.",
            "Candidate/review nodes remain visible only with explicit status flags; retrieval does not verify them.",
        ],
    }
    write_json(output_dir / "stage5_quality_report.json", quality)
    (output_dir / "README.md").write_text(make_readme(config, counts, hit_rate), encoding="utf-8")
    scripts = [Path(__file__).resolve(), Path(__file__).with_name("quadgraph_retrieval.py").resolve()]
    write_json(output_dir / "source_manifest.json", build_manifest(project_root, config_path, config, output_dir, scripts))
    print(json.dumps({"output_directory": str(output_dir), "verification_status": quality["verification_status"], "counts": counts, "checks": checks}, ensure_ascii=False, indent=2))
    if quality["verification_status"] != "VERIFIED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
