#!/usr/bin/env python3
"""Build the Microsoft FY2025 Q4 Community Layer and unified four-layer graph.

Communities are deterministic disclosure-content clusters derived only from
auditable Document→Knowledge and Document→Attribute evidence.  They are
retrieval structures, not claims about causality, corporate relationships, or
risk transmission.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import sklearn
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score


VERSION = "microsoft_fy2025_q4_quadgraph_v1.0"
COMPANY_ID = "COMPANY:MSFT"
LAYER_ORDER = {"COMMUNITY": 0, "DOCUMENT": 1, "KNOWLEDGE": 2, "ATTRIBUTE": 3}


EVENT_TYPE_LABELS = {
    "FINANCIAL_RESULTS": ("财务业绩", "Financial results"),
    "GUIDANCE_OUTLOOK": ("管理层指引", "Management guidance"),
    "PRODUCT_LAUNCH_OR_UPDATE": ("产品发布与更新", "Product launches and updates"),
    "AI_PRODUCT_DEVELOPMENT": ("人工智能研发", "AI product development"),
    "SUPPLY_CHAIN_CHANGE": ("供应链调整", "Supply-chain changes"),
    "TARIFF_OR_TRADE_IMPACT": ("关税与贸易影响", "Tariff and trade impacts"),
    "REGULATORY_ACTION": ("监管行动", "Regulatory actions"),
    "LITIGATION_OR_LEGAL_DISPUTE": ("诉讼与法律争议", "Litigation and legal disputes"),
    "SHARE_REPURCHASE_OR_CAPITAL_RETURN": ("回购与资本回报", "Share repurchases and capital returns"),
    "INVESTMENT_OR_CAPEX": ("投资与资本支出", "Investment and capital expenditure"),
    "PARTNERSHIP_OR_INTEGRATION": ("合作与业务集成", "Partnerships and integrations"),
    "EXECUTIVE_OR_GOVERNANCE_CHANGE": ("管理层与公司治理", "Executive and governance changes"),
    "SERVICE_OR_PLATFORM_POLICY_CHANGE": ("服务与平台政策", "Service and platform policy changes"),
    "CYBERSECURITY_OR_PRIVACY": ("网络安全与隐私", "Cybersecurity and privacy"),
    "MARKET_EXPANSION_OR_EXIT": ("市场扩张与退出", "Market expansion and exit"),
}


def stable_id(prefix: str, *parts: Any, length: int = 20) -> str:
    payload = "\u241f".join(str(part) for part in parts)
    return f"{prefix}:{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:length]}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def parse_time(value: str) -> datetime:
    raw = (value or "").strip().replace("/", "-")
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    for parser in (
        lambda x: datetime.fromisoformat(x),
        lambda x: datetime.strptime(x, "%Y-%m-%d %H:%M:%S"),
        lambda x: datetime.strptime(x, "%Y-%m-%d"),
    ):
        try:
            result = parser(raw)
            if result.tzinfo is None:
                result = result.replace(tzinfo=timezone.utc)
            return result.astimezone(timezone.utc)
        except ValueError:
            continue
    raise ValueError(f"Unsupported datetime: {value!r}")


def iso_time(value: str) -> str:
    return parse_time(value).strftime("%Y-%m-%dT%H:%M:%SZ")


def json_list(value: str) -> list[str]:
    if not value:
        return []
    parsed = json.loads(value)
    return [str(item) for item in parsed]


class CommunityBuilder:
    def __init__(self, root: Path, config: dict[str, Any]) -> None:
        self.root = root
        self.config = config
        inp = config["inputs"]
        self.docs = read_csv(root / inp["document_nodes"])
        self.docs_by_id = {row["node_id"]: row for row in self.docs}
        self.full_docs = {row["node_id"]: row for row in read_jsonl(root / inp["document_nodes_full"])}
        self.entities = read_csv(root / inp["entity_nodes"])
        self.entities_by_id = {row["entity_id"]: row for row in self.entities}
        self.events = read_csv(root / inp["event_nodes"])
        self.events_by_id = {row["event_id"]: row for row in self.events}
        self.knowledge_edges = read_csv(root / inp["knowledge_edges"])
        self.entity_mentions = read_jsonl(root / inp["entity_mentions"])
        self.event_evidence = read_csv(root / inp["event_evidence"])
        self.attributes = read_csv(root / inp["attribute_nodes"])
        self.attributes_by_id = {row["attribute_id"]: row for row in self.attributes}
        self.attribute_edges = read_csv(root / inp["attribute_edges"])
        self.attribute_evidence = read_csv(root / inp["attribute_evidence"])
        self.metrics = read_csv(root / inp["metric_dictionary"])
        self.metrics_by_id = {row["metric_id"]: row for row in self.metrics}
        self.feature_values: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.feature_catalog: dict[str, dict[str, Any]] = {}
        self.included_features: list[str] = []
        self.matrix: np.ndarray | None = None
        self.similarity: np.ndarray | None = None

    def add_feature(
        self,
        document_id: str,
        feature_id: str,
        feature_type: str,
        label: str,
        reference_id: str,
        weight: float,
        needs_review: bool = False,
    ) -> None:
        self.feature_values[document_id][feature_id] += weight
        current = self.feature_catalog.get(feature_id)
        row = {
            "feature_id": feature_id,
            "feature_type": feature_type,
            "label": label,
            "reference_node_id": reference_id,
            "base_weight": weight,
            "needs_review": needs_review,
        }
        if current:
            current["needs_review"] = bool(current["needs_review"] or needs_review)
        else:
            self.feature_catalog[feature_id] = row

    def build_features(self) -> None:
        weights = self.config["feature_weights"]
        doc_ids = set(self.docs_by_id)
        excluded = set(self.config["method"]["global_features_excluded"])
        for edge in self.knowledge_edges:
            document_id = edge["source_id"]
            target_id = edge["target_id"]
            if document_id not in doc_ids:
                continue
            if edge["relation_type"] == "MENTIONS" and target_id in self.entities_by_id and target_id not in excluded:
                entity = self.entities_by_id[target_id]
                entity_type = entity["node_type"]
                weight = float(weights.get(f"entity_{entity_type}", 1.0))
                self.add_feature(document_id, f"ENTITY:{target_id}", "ENTITY", entity["canonical_name"], target_id, weight)
            elif edge["relation_type"] == "EVIDENCES" and target_id in self.events_by_id:
                event = self.events_by_id[target_id]
                confidence = float(edge.get("confidence") or event.get("confidence") or 1.0)
                needs_review = event["status"] == "CANDIDATE_REVIEW"
                self.add_feature(document_id, f"EVENT:{target_id}", "EVENT", event["canonical_label"], target_id, float(weights["event_node"]) * confidence, needs_review)
                event_type = event["event_type"]
                self.add_feature(document_id, f"EVENT_TYPE:{event_type}", "EVENT_TYPE", event_type, "", float(weights["event_type"]) * confidence, needs_review)

        for edge in self.attribute_edges:
            if edge["relation_type"] != "EVIDENCES_ATTRIBUTE" or edge["source_id"] not in doc_ids:
                continue
            attribute = self.attributes_by_id.get(edge["target_id"])
            if not attribute:
                continue
            self.add_feature(edge["source_id"], f"METRIC:{attribute['metric_id']}", "ATTRIBUTE_METRIC", attribute["metric_name"], attribute["metric_id"], float(weights["attribute_metric"]))
            self.add_feature(edge["source_id"], f"ATTRIBUTE_CATEGORY:{attribute['metric_category']}", "ATTRIBUTE_CATEGORY", attribute["metric_category"], "", float(weights["attribute_category"]))
            self.add_feature(edge["source_id"], f"ATTRIBUTE_SCOPE:{attribute['scope_key']}", "ATTRIBUTE_SCOPE", attribute["scope_name"], attribute["linked_scope_entity_id"], float(weights["attribute_scope"]))

        doc_count = len(self.docs)
        frequency = Counter(feature for features in self.feature_values.values() for feature in features)
        min_df = int(self.config["method"]["feature_min_document_frequency"])
        max_df = math.floor(float(self.config["method"]["feature_max_document_ratio"]) * doc_count)
        self.included_features = sorted(feature for feature, count in frequency.items() if min_df <= count <= max_df)
        for feature_id, item in self.feature_catalog.items():
            item["document_frequency"] = frequency[feature_id]
            item["included_in_clustering"] = feature_id in self.included_features
            if frequency[feature_id] < min_df:
                item["exclusion_reason"] = "DOCUMENT_FREQUENCY_BELOW_MINIMUM"
            elif frequency[feature_id] > max_df:
                item["exclusion_reason"] = "GLOBAL_FEATURE_ABOVE_MAXIMUM_RATIO"
            else:
                item["exclusion_reason"] = ""

        matrix = np.zeros((doc_count, len(self.included_features)), dtype=float)
        for row_index, document in enumerate(self.docs):
            document_id = document["node_id"]
            for column_index, feature_id in enumerate(self.included_features):
                raw = self.feature_values[document_id].get(feature_id, 0.0)
                if raw:
                    idf = math.log((1 + doc_count) / (1 + frequency[feature_id])) + 1.0
                    matrix[row_index, column_index] = raw * idf
        norms = np.linalg.norm(matrix, axis=1)
        self.matrix = np.divide(matrix, norms[:, None], out=np.zeros_like(matrix), where=norms[:, None] != 0)
        self.similarity = self.matrix @ self.matrix.T

    def select_clustering(self) -> tuple[np.ndarray, list[dict[str, Any]]]:
        assert self.matrix is not None
        minimum = int(self.config["method"]["candidate_k_min"])
        maximum = min(int(self.config["method"]["candidate_k_max"]), len(self.docs) - 1)
        candidates: list[dict[str, Any]] = []
        for cluster_count in range(minimum, maximum + 1):
            model = AgglomerativeClustering(n_clusters=cluster_count, metric="cosine", linkage="average")
            labels = model.fit_predict(self.matrix)
            counts = Counter(int(label) for label in labels)
            silhouette = float(silhouette_score(self.matrix, labels, metric="cosine"))
            singleton_count = sum(size < int(self.config["method"]["minimum_community_documents"]) for size in counts.values())
            largest_fraction = max(counts.values()) / len(self.docs)
            adjusted = silhouette - 0.04 * singleton_count - 0.02 * largest_fraction
            row = {
                "cluster_count": cluster_count,
                "silhouette": round(silhouette, 8),
                "adjusted_score": round(adjusted, 8),
                "minimum_cluster_size": min(counts.values()),
                "maximum_cluster_size": max(counts.values()),
                "undersized_cluster_count": singleton_count,
            }
            candidates.append(row)
        eligible = [row for row in candidates if row["undersized_cluster_count"] == 0]
        selection_pool = eligible or candidates
        selected = max(selection_pool, key=lambda row: (row["adjusted_score"], row["silhouette"], -row["cluster_count"]))
        final_model = AgglomerativeClustering(n_clusters=int(selected["cluster_count"]), metric="cosine", linkage="average")
        return final_model.fit_predict(self.matrix), candidates

    def assign_communities(self, labels: np.ndarray) -> tuple[dict[str, str], dict[str, list[str]]]:
        label_docs: dict[int, list[str]] = defaultdict(list)
        for index, label in enumerate(labels):
            label_docs[int(label)].append(self.docs[index]["node_id"])
        assignment: dict[str, str] = {}
        community_docs: dict[str, list[str]] = {}
        minimum = int(self.config["method"]["minimum_community_documents"])
        for document_ids in sorted(label_docs.values(), key=lambda values: sorted(values)):
            if len(document_ids) < minimum:
                continue
            sorted_ids = sorted(document_ids)
            community_id = stable_id("COMM:MSFT", *sorted_ids)
            community_docs[community_id] = sorted_ids
            for document_id in sorted_ids:
                assignment[document_id] = community_id
        return assignment, community_docs

    def feature_scores(self, document_ids: list[str]) -> list[dict[str, Any]]:
        frequency = Counter()
        scores = Counter()
        doc_count = len(self.docs)
        global_frequency = Counter(feature for values in self.feature_values.values() for feature in values)
        included = set(self.included_features)
        for document_id in document_ids:
            for feature_id, raw in self.feature_values[document_id].items():
                if feature_id not in included:
                    continue
                frequency[feature_id] += 1
                scores[feature_id] += raw * (math.log((1 + doc_count) / (1 + global_frequency[feature_id])) + 1.0)
        rows = []
        for rank, (feature_id, score) in enumerate(sorted(scores.items(), key=lambda item: (-item[1], item[0])), start=1):
            catalog = self.feature_catalog[feature_id]
            rows.append({
                "rank": rank,
                "feature_id": feature_id,
                "feature_type": catalog["feature_type"],
                "feature_label": catalog["label"],
                "reference_node_id": catalog["reference_node_id"],
                "weighted_score": f"{score:.8f}",
                "document_support_count": frequency[feature_id],
                "document_support_ratio": f"{frequency[feature_id] / len(document_ids):.6f}",
                "needs_review": int(bool(catalog["needs_review"])),
            })
        return rows

    def community_title(self, document_ids: list[str], feature_rows: list[dict[str, Any]]) -> tuple[str, str, list[str], list[str]]:
        document_types = {self.docs_by_id[document_id]["document_type"] for document_id in document_ids}
        if {"SEC_10K", "EARNINGS_CALL"}.issubset(document_types):
            return (
                "FY2025 Q4财务业绩、资本配置与管理层指引",
                "FY2025 Q4 financial results, capital allocation and guidance",
                ["财务业绩", "资本配置", "管理层指引"],
                ["Financial results", "Capital allocation", "Management guidance"],
            )
        event_type_counts: Counter[str] = Counter()
        entity_labels: list[str] = []
        for row in feature_rows:
            if row["feature_type"] == "EVENT_TYPE":
                event_type_counts[row["feature_label"]] += int(row["document_support_count"])
            elif row["feature_type"] == "ENTITY" and row["feature_label"] not in entity_labels and int(row["document_support_count"]) >= 2:
                entity = self.entities_by_id.get(row["reference_node_id"], {})
                if entity.get("node_type") not in {"FinancialConcept", "Person", "BusinessSegment"}:
                    entity_labels.append(row["feature_label"])
        top_event = sorted(event_type_counts.items(), key=lambda item: (-item[1], item[0]))[0][0] if event_type_counts else ""
        zh_base, en_base = EVENT_TYPE_LABELS.get(top_event, ("主题披露", "Thematic disclosures"))
        entities = entity_labels[:2]
        title_zh = zh_base + ("：" + " / ".join(entities) if entities else "")
        title_en = en_base + (": " + " / ".join(entities) if entities else "")
        return title_zh, title_en, [zh_base] + entities, [en_base] + entities

    def make_similarity_edges(self, assignment: dict[str, str]) -> list[dict[str, Any]]:
        assert self.matrix is not None and self.similarity is not None
        threshold = float(self.config["method"]["similarity_edge_threshold"])
        edges: list[dict[str, Any]] = []
        for left in range(len(self.docs)):
            for right in range(left + 1, len(self.docs)):
                similarity = float(self.similarity[left, right])
                if similarity + 1e-12 < threshold:
                    continue
                left_id = self.docs[left]["node_id"]
                right_id = self.docs[right]["node_id"]
                contributions = []
                for feature_index, feature_id in enumerate(self.included_features):
                    contribution = float(self.matrix[left, feature_index] * self.matrix[right, feature_index])
                    if contribution > 0:
                        contributions.append((feature_id, contribution))
                contributions.sort(key=lambda item: (-item[1], item[0]))
                shared = [feature_id for feature_id, _ in contributions]
                edges.append({
                    "similarity_edge_id": stable_id("SIMEDGE", left_id, right_id),
                    "source_document_id": left_id,
                    "target_document_id": right_id,
                    "cosine_similarity": f"{similarity:.8f}",
                    "shared_feature_count": len(shared),
                    "top_shared_features_json": json.dumps(shared[:10], ensure_ascii=False),
                    "source_community_id": assignment.get(left_id, ""),
                    "target_community_id": assignment.get(right_id, ""),
                    "within_same_community": int(bool(assignment.get(left_id)) and assignment.get(left_id) == assignment.get(right_id)),
                    "edge_rule": f"COSINE_AT_LEAST_{threshold}",
                    "dataset_version": VERSION,
                })
        return sorted(edges, key=lambda row: row["similarity_edge_id"])

    def build_provenance(self, assignment: dict[str, str]) -> tuple[list[dict[str, Any]], dict[tuple[str, str], set[str]], dict[tuple[str, str], set[str]]]:
        links: list[dict[str, Any]] = []
        provenance_by_member: dict[tuple[str, str], set[str]] = defaultdict(set)
        documents_by_member: dict[tuple[str, str], set[str]] = defaultdict(set)

        def add(
            community_id: str,
            member_id: str,
            member_layer: str,
            provenance_id: str,
            provenance_type: str,
            document_id: str,
            unit_id: str,
            evidence_text: str,
            unit_start: str | int,
            unit_end: str | int,
            document_start: str | int,
            document_end: str | int,
            available_time: str,
            needs_review: bool,
            source_table: str,
        ) -> None:
            link_id = stable_id("COMMEVIDENCE", community_id, member_id, provenance_id)
            links.append({
                "link_id": link_id,
                "community_id": community_id,
                "member_node_id": member_id,
                "member_layer": member_layer,
                "provenance_id": provenance_id,
                "provenance_type": provenance_type,
                "source_document_id": document_id,
                "source_unit_id": unit_id,
                "evidence_text": evidence_text,
                "unit_char_start": unit_start,
                "unit_char_end": unit_end,
                "document_char_start": document_start,
                "document_char_end": document_end,
                "available_time": iso_time(available_time),
                "needs_review": int(needs_review),
                "source_table": source_table,
                "dataset_version": VERSION,
            })
            provenance_by_member[(community_id, member_id)].add(provenance_id)
            documents_by_member[(community_id, member_id)].add(document_id)

        for mention in self.entity_mentions:
            document_id = mention["source_document_id"]
            community_id = assignment.get(document_id)
            if not community_id:
                continue
            add(community_id, mention["entity_id"], "KNOWLEDGE", mention["mention_id"], "ENTITY_MENTION", document_id, mention["unit_id"], mention["mention_text"], mention["unit_char_start"], mention["unit_char_end"], mention["document_char_start"], mention["document_char_end"], mention["available_time"], False, "05_知识图谱层/entity_mentions.jsonl")

        for evidence in self.event_evidence:
            document_id = evidence["source_document_id"]
            community_id = assignment.get(document_id)
            event_id = evidence["subject_node_id"]
            if not community_id or event_id not in self.events_by_id:
                continue
            needs_review = self.events_by_id[event_id]["status"] == "CANDIDATE_REVIEW"
            add(community_id, event_id, "KNOWLEDGE", evidence["evidence_id"], "EVENT_EVIDENCE", document_id, evidence["unit_id"], evidence["evidence_text"], evidence["unit_char_start"], evidence["unit_char_end"], evidence["document_char_start"], evidence["document_char_end"], evidence["available_time"], needs_review, "05_知识图谱层/evidence_spans.csv")

        for evidence in self.attribute_evidence:
            document_id = evidence["source_document_id"]
            community_id = assignment.get(document_id)
            attribute_id = evidence["attribute_id"]
            if not community_id or attribute_id not in self.attributes_by_id:
                continue
            needs_review = self.attributes_by_id[attribute_id]["status"] == "CONFLICT_REVIEW"
            add(community_id, attribute_id, "ATTRIBUTE", evidence["evidence_id"], "ATTRIBUTE_EVIDENCE", document_id, evidence["source_unit_id"], evidence["evidence_text"], evidence["unit_char_start"], evidence["unit_char_end"], evidence["document_char_start"], evidence["document_char_end"], evidence["available_time"], needs_review, "06_属性层/attribute_evidence_spans.csv")
        unique = {row["link_id"]: row for row in links}
        return sorted(unique.values(), key=lambda row: row["link_id"]), provenance_by_member, documents_by_member

    def make_member_edges(
        self,
        community_docs: dict[str, list[str]],
        provenance: list[dict[str, Any]],
        provenance_by_member: dict[tuple[str, str], set[str]],
        documents_by_member: dict[tuple[str, str], set[str]],
    ) -> list[dict[str, Any]]:
        needs_review_lookup: dict[tuple[str, str], bool] = defaultdict(bool)
        for row in provenance:
            needs_review_lookup[(row["community_id"], row["member_node_id"])] |= bool(int(row["needs_review"]))
        edges = []
        for (community_id, member_id), provenance_ids in sorted(provenance_by_member.items()):
            if member_id in self.entities_by_id:
                node_type = self.entities_by_id[member_id]["node_type"]
                target_layer = "KNOWLEDGE"
                relation = "HAS_KNOWLEDGE_MEMBER"
                confidence = self.entities_by_id[member_id].get("confidence", "1.00")
                status = self.entities_by_id[member_id]["status"]
            elif member_id in self.events_by_id:
                node_type = self.events_by_id[member_id]["node_type"]
                target_layer = "KNOWLEDGE"
                relation = "HAS_KNOWLEDGE_MEMBER"
                confidence = self.events_by_id[member_id]["confidence"]
                status = self.events_by_id[member_id]["status"]
            elif member_id in self.attributes_by_id:
                node_type = self.attributes_by_id[member_id]["node_type"]
                target_layer = "ATTRIBUTE"
                relation = "HAS_ATTRIBUTE_MEMBER"
                confidence = self.attributes_by_id[member_id]["confidence"]
                status = self.attributes_by_id[member_id]["status"]
            else:
                raise ValueError(f"Unknown community member: {member_id}")
            support_docs = sorted(documents_by_member[(community_id, member_id)])
            edges.append({
                "edge_id": stable_id("COMMMEMBER", community_id, member_id),
                "source_id": community_id,
                "target_id": member_id,
                "relation_type": relation,
                "source_layer": "COMMUNITY",
                "target_layer": target_layer,
                "member_node_type": node_type,
                "document_support_count": len(support_docs),
                "evidence_count": len(provenance_ids),
                "support_document_ids_json": json.dumps(support_docs, ensure_ascii=False),
                "provenance_ids_json": json.dumps(sorted(provenance_ids), ensure_ascii=False),
                "community_coverage_ratio": f"{len(support_docs) / len(community_docs[community_id]):.6f}",
                "needs_review": int(needs_review_lookup[(community_id, member_id)]),
                "confidence": confidence,
                "status": status,
                "dataset_version": VERSION,
            })
        return sorted(edges, key=lambda row: row["edge_id"])

    def make_communities(
        self,
        community_docs: dict[str, list[str]],
        member_edges: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        members_by_community: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for edge in member_edges:
            members_by_community[edge["source_id"]].append(edge)
        nodes = []
        summaries = []
        feature_rows_output = []
        for community_id, document_ids in sorted(community_docs.items()):
            feature_rows = self.feature_scores(document_ids)
            title_zh, title_en, keywords_zh, keywords_en = self.community_title(document_ids, feature_rows)
            for row in feature_rows:
                feature_rows_output.append({"community_id": community_id, **row, "dataset_version": VERSION})
            members = members_by_community[community_id]
            knowledge_members = [row for row in members if row["target_layer"] == "KNOWLEDGE"]
            attribute_members = [row for row in members if row["target_layer"] == "ATTRIBUTE"]
            event_ids = [row["target_id"] for row in knowledge_members if row["target_id"] in self.events_by_id]
            entity_ids = [row["target_id"] for row in knowledge_members if row["target_id"] in self.entities_by_id]
            times = [iso_time(self.docs_by_id[document_id]["available_time"]) for document_id in document_ids]
            dates = [self.docs_by_id[document_id]["document_date"] for document_id in document_ids]
            doc_types = Counter(self.docs_by_id[document_id]["document_type"] for document_id in document_ids)
            needs_review = any(int(row["needs_review"]) for row in members)
            top_entities = [row["reference_node_id"] for row in feature_rows if row["feature_type"] == "ENTITY"][:10]
            top_event_types = [row["feature_label"] for row in feature_rows if row["feature_type"] == "EVENT_TYPE"][:5]
            top_metrics = [row["reference_node_id"] for row in feature_rows if row["feature_type"] == "ATTRIBUTE_METRIC"][:10]
            node = {
                "community_id": community_id,
                "layer": "COMMUNITY",
                "node_type": "DisclosureCommunity",
                "company_id": COMPANY_ID,
                "quarter_id": self.config["quarter_id"],
                "title_zh": title_zh,
                "title_en": title_en,
                "community_level": 0,
                "document_count": len(document_ids),
                "news_document_count": doc_types.get("NEWS", 0),
                "primary_document_count": doc_types.get("SEC_10K", 0) + doc_types.get("EARNINGS_CALL", 0),
                "knowledge_member_count": len(knowledge_members),
                "entity_member_count": len(entity_ids),
                "event_member_count": len(event_ids),
                "attribute_member_count": len(attribute_members),
                "first_document_date": min(dates),
                "last_document_date": max(dates),
                "first_available_time": min(times, key=parse_time),
                "last_available_time": max(times, key=parse_time),
                "top_entity_ids_json": json.dumps(top_entities, ensure_ascii=False),
                "top_event_types_json": json.dumps(top_event_types, ensure_ascii=False),
                "top_metric_ids_json": json.dumps(top_metrics, ensure_ascii=False),
                "keywords_zh_json": json.dumps(keywords_zh, ensure_ascii=False),
                "keywords_en_json": json.dumps(keywords_en, ensure_ascii=False),
                "candidate_only": 1,
                "needs_review": int(needs_review),
                "status": "AUTO_CLUSTERED_CANDIDATE_RETRIEVAL_STRUCTURE",
                "dataset_version": VERSION,
            }
            nodes.append(node)
            representative_documents = sorted(document_ids, key=lambda document_id: self.docs_by_id[document_id]["title"])[:5]
            summaries.append({
                "community_id": community_id,
                "title_zh": title_zh,
                "title_en": title_en,
                "summary_zh": f"本社区聚合{len(document_ids)}份披露，包含{len(event_ids)}个事件、{len(entity_ids)}个实体和{len(attribute_members)}个属性观测；主要主题为{'、'.join(keywords_zh)}。",
                "summary_en": f"This community groups {len(document_ids)} disclosures with {len(event_ids)} events, {len(entity_ids)} entities, and {len(attribute_members)} attribute observations. Main themes: {', '.join(keywords_en)}.",
                "representative_document_ids": representative_documents,
                "document_ids": document_ids,
                "top_entity_ids": top_entities,
                "top_event_types": top_event_types,
                "top_metric_ids": top_metrics,
                "needs_review": needs_review,
                "warnings": [
                    "披露内容相似社区不表示公司间业务关系、因果关系或风险传染。",
                    "社区节点是候选检索结构，不是事实标签。",
                    "成员事件和属性的原始状态必须继续保留。"
                ],
                "dataset_version": VERSION,
            })
        return sorted(nodes, key=lambda row: row["community_id"]), sorted(summaries, key=lambda row: row["community_id"]), sorted(feature_rows_output, key=lambda row: (row["community_id"], int(row["rank"])))

    def make_document_edges(
        self,
        community_docs: dict[str, list[str]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        assert self.matrix is not None
        doc_index = {row["node_id"]: index for index, row in enumerate(self.docs)}
        edges = []
        assignments = []
        for community_id, document_ids in sorted(community_docs.items()):
            indexes = [doc_index[document_id] for document_id in document_ids]
            centroid = self.matrix[indexes].mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm:
                centroid = centroid / norm
            scored = [(document_id, float(self.matrix[doc_index[document_id]] @ centroid)) for document_id in document_ids]
            scored.sort(key=lambda item: (-item[1], item[0]))
            for rank, (document_id, score) in enumerate(scored, start=1):
                doc = self.docs_by_id[document_id]
                edge_id = stable_id("COMMDOC", community_id, document_id)
                edges.append({
                    "edge_id": edge_id,
                    "source_id": community_id,
                    "target_id": document_id,
                    "relation_type": "CONTAINS_DOCUMENT",
                    "source_layer": "COMMUNITY",
                    "target_layer": "DOCUMENT",
                    "membership_score": f"{score:.8f}",
                    "membership_rank": rank,
                    "confidence": f"{score:.8f}",
                    "status": "AUTO_CLUSTERED",
                    "dataset_version": VERSION,
                })
                assignments.append({
                    "document_id": document_id,
                    "document_type": doc["document_type"],
                    "title": doc["title"],
                    "available_time": iso_time(doc["available_time"]),
                    "community_id": community_id,
                    "membership_score": f"{score:.8f}",
                    "membership_rank": rank,
                    "assignment_status": "ASSIGNED",
                    "assignment_reason": "DETERMINISTIC_GRAPH_FEATURE_CLUSTER",
                    "dataset_version": VERSION,
                })
        return sorted(edges, key=lambda row: row["edge_id"]), sorted(assignments, key=lambda row: row["document_id"])

    def make_community_relation_edges(self, similarity_edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for edge in similarity_edges:
            left = edge["source_community_id"]
            right = edge["target_community_id"]
            if not left or not right or left == right:
                continue
            pair = tuple(sorted((left, right)))
            grouped[pair].append(edge)
        rows = []
        for (left, right), edges in sorted(grouped.items()):
            similarities = [float(edge["cosine_similarity"]) for edge in edges]
            top_pair = max(edges, key=lambda edge: (float(edge["cosine_similarity"]), edge["similarity_edge_id"]))
            rows.append({
                "edge_id": stable_id("COMMREL", left, right),
                "source_id": left,
                "target_id": right,
                "relation_type": "RELATED_BY_DOCUMENT_SIMILARITY",
                "source_layer": "COMMUNITY",
                "target_layer": "COMMUNITY",
                "supporting_document_pair_count": len(edges),
                "maximum_similarity": f"{max(similarities):.8f}",
                "mean_similarity": f"{sum(similarities) / len(similarities):.8f}",
                "representative_similarity_edge_id": top_pair["similarity_edge_id"],
                "confidence": f"{max(similarities):.8f}",
                "status": "AUTO_PROJECTED",
                "dataset_version": VERSION,
            })
        return rows

    def make_unified_registries(
        self,
        communities: list[dict[str, Any]],
        community_document_edges: list[dict[str, Any]],
        community_member_edges: list[dict[str, Any]],
        community_relation_edges: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        nodes = []
        for row in communities:
            nodes.append({"node_id": row["community_id"], "layer": "COMMUNITY", "node_type": row["node_type"], "label": row["title_zh"], "company_id": row["company_id"], "quarter_id": row["quarter_id"], "available_time": row["last_available_time"], "status": row["status"], "source_table": "07_社区层与四层整合/community_nodes.csv", "dataset_version": VERSION})
        for row in self.docs:
            nodes.append({"node_id": row["node_id"], "layer": "DOCUMENT", "node_type": row["node_type"], "label": row["title"], "company_id": row["company_id"], "quarter_id": row["quarter_id"], "available_time": iso_time(row["available_time"]), "status": row["review_status"], "source_table": "04_统一文档层/document_nodes.csv", "dataset_version": VERSION})
        for row in self.entities:
            nodes.append({"node_id": row["entity_id"], "layer": "KNOWLEDGE", "node_type": row["node_type"], "label": row["canonical_name"], "company_id": row["company_id"], "quarter_id": row["quarter_id"], "available_time": iso_time(row["last_available_time"]), "status": row["status"], "source_table": "05_知识图谱层/entity_nodes.csv", "dataset_version": VERSION})
        for row in self.events:
            nodes.append({"node_id": row["event_id"], "layer": "KNOWLEDGE", "node_type": row["node_type"], "label": row["canonical_label"], "company_id": row["company_id"], "quarter_id": row["quarter_id"], "available_time": iso_time(row["available_time_first"]), "status": row["status"], "source_table": "05_知识图谱层/event_nodes.csv", "dataset_version": VERSION})
        for row in self.attributes:
            label = f"{row['metric_name']} | {row['scope_name']} | {row['period_key']}"
            nodes.append({"node_id": row["attribute_id"], "layer": "ATTRIBUTE", "node_type": row["node_type"], "label": label, "company_id": row["company_id"], "quarter_id": row["quarter_id"], "available_time": row["available_time_first"], "status": row["status"], "source_table": "06_属性层/attribute_nodes.csv", "dataset_version": VERSION})
        nodes.sort(key=lambda row: (LAYER_ORDER[row["layer"]], row["node_id"]))
        node_layers = {row["node_id"]: row["layer"] for row in nodes}

        edges = []
        for row in self.knowledge_edges:
            edges.append({"edge_id": row["edge_id"], "source_id": row["source_id"], "target_id": row["target_id"], "relation_type": row["relation_type"], "source_layer": node_layers[row["source_id"]], "target_layer": node_layers[row["target_id"]], "confidence": row["confidence"], "status": row["status"], "source_table": "05_知识图谱层/knowledge_edges.csv", "dataset_version": VERSION})
        for row in self.attribute_edges:
            edges.append({"edge_id": row["edge_id"], "source_id": row["source_id"], "target_id": row["target_id"], "relation_type": row["relation_type"], "source_layer": node_layers[row["source_id"]], "target_layer": node_layers[row["target_id"]], "confidence": row["confidence"], "status": row["status"], "source_table": "06_属性层/attribute_edges.csv", "dataset_version": VERSION})
        for source_table, source_rows in (
            ("07_社区层与四层整合/community_document_edges.csv", community_document_edges),
            ("07_社区层与四层整合/community_member_edges.csv", community_member_edges),
            ("07_社区层与四层整合/community_relation_edges.csv", community_relation_edges),
        ):
            for row in source_rows:
                edges.append({"edge_id": row["edge_id"], "source_id": row["source_id"], "target_id": row["target_id"], "relation_type": row["relation_type"], "source_layer": row["source_layer"], "target_layer": row["target_layer"], "confidence": row["confidence"], "status": row["status"], "source_table": source_table, "dataset_version": VERSION})
        edges.sort(key=lambda row: row["edge_id"])
        return nodes, edges

    def validate(
        self,
        communities: list[dict[str, Any]],
        community_document_edges: list[dict[str, Any]],
        community_member_edges: list[dict[str, Any]],
        community_relation_edges: list[dict[str, Any]],
        provenance: list[dict[str, Any]],
        assignments: list[dict[str, Any]],
        similarities: list[dict[str, Any]],
        unified_nodes: list[dict[str, Any]],
        unified_edges: list[dict[str, Any]],
        clustering_candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        checks: dict[str, bool] = {}
        community_ids = {row["community_id"] for row in communities}
        doc_ids = set(self.docs_by_id)
        unified_ids = {row["node_id"] for row in unified_nodes}
        checks["unique_community_ids"] = len(community_ids) == len(communities)
        checks["unique_unified_node_ids"] = len(unified_ids) == len(unified_nodes)
        checks["unique_unified_edge_ids"] = len({row["edge_id"] for row in unified_edges}) == len(unified_edges)
        checks["exactly_four_layers"] = {row["layer"] for row in unified_nodes} == {"COMMUNITY", "DOCUMENT", "KNOWLEDGE", "ATTRIBUTE"}
        checks["every_document_assigned_once"] = len(assignments) == len(doc_ids) and {row["document_id"] for row in assignments} == doc_ids
        doc_edge_pairs = {(row["source_id"], row["target_id"]) for row in community_document_edges}
        checks["assignment_matches_document_edges"] = all((row["community_id"], row["document_id"]) in doc_edge_pairs for row in assignments)
        minimum = int(self.config["method"]["minimum_community_documents"])
        checks["minimum_community_size"] = all(int(row["document_count"]) >= minimum for row in communities)
        assignment_counts = Counter(row["community_id"] for row in assignments)
        member_counts = Counter(row["source_id"] for row in community_member_edges)
        checks["community_document_counts_exact"] = all(int(row["document_count"]) == assignment_counts[row["community_id"]] for row in communities)
        checks["community_member_counts_exact"] = all(int(row["knowledge_member_count"]) + int(row["attribute_member_count"]) == member_counts[row["community_id"]] for row in communities)
        provenance_pairs = {(row["community_id"], row["member_node_id"]) for row in provenance}
        checks["unique_community_evidence_links"] = len({row["link_id"] for row in provenance}) == len(provenance)
        checks["every_member_edge_has_provenance"] = all((row["source_id"], row["target_id"]) in provenance_pairs and int(row["evidence_count"]) > 0 for row in community_member_edges)
        assignment_lookup = {row["document_id"]: row["community_id"] for row in assignments}
        checks["provenance_matches_assignment"] = all(assignment_lookup.get(row["source_document_id"]) == row["community_id"] for row in provenance)
        original_provenance: dict[str, dict[str, Any]] = {}
        for row in self.entity_mentions:
            original_provenance[row["mention_id"]] = {
                "member_node_id": row["entity_id"], "source_document_id": row["source_document_id"], "source_unit_id": row["unit_id"],
                "evidence_text": row["mention_text"], "unit_char_start": str(row["unit_char_start"]), "unit_char_end": str(row["unit_char_end"]),
                "document_char_start": str(row["document_char_start"]), "document_char_end": str(row["document_char_end"]),
            }
        for row in self.event_evidence:
            original_provenance[row["evidence_id"]] = {
                "member_node_id": row["subject_node_id"], "source_document_id": row["source_document_id"], "source_unit_id": row["unit_id"],
                "evidence_text": row["evidence_text"], "unit_char_start": row["unit_char_start"], "unit_char_end": row["unit_char_end"],
                "document_char_start": row["document_char_start"], "document_char_end": row["document_char_end"],
            }
        for row in self.attribute_evidence:
            original_provenance[row["evidence_id"]] = {
                "member_node_id": row["attribute_id"], "source_document_id": row["source_document_id"], "source_unit_id": row["source_unit_id"],
                "evidence_text": row["evidence_text"], "unit_char_start": row["unit_char_start"], "unit_char_end": row["unit_char_end"],
                "document_char_start": row["document_char_start"], "document_char_end": row["document_char_end"],
            }
        path_fields = ["member_node_id", "source_document_id", "source_unit_id", "evidence_text", "unit_char_start", "unit_char_end", "document_char_start", "document_char_end"]
        checks["community_evidence_exact_copy"] = all(
            row["provenance_id"] in original_provenance
            and all(str(row[field]) == str(original_provenance[row["provenance_id"]][field]) for field in path_fields)
            for row in provenance
        )
        checks["all_unified_edge_endpoints_exist"] = all(row["source_id"] in unified_ids and row["target_id"] in unified_ids for row in unified_edges)
        node_layers = {row["node_id"]: row["layer"] for row in unified_nodes}
        checks["unified_edge_layers_match_registry"] = all(node_layers[row["source_id"]] == row["source_layer"] and node_layers[row["target_id"]] == row["target_layer"] for row in unified_edges)
        checks["all_communities_marked_candidate"] = all(int(row["candidate_only"]) == 1 and row["status"] == "AUTO_CLUSTERED_CANDIDATE_RETRIEVAL_STRUCTURE" for row in communities)
        review_by_community = Counter()
        for row in community_member_edges:
            if int(row["needs_review"]):
                review_by_community[row["source_id"]] += 1
        checks["candidate_review_flags_propagated"] = all(bool(int(row["needs_review"])) == bool(review_by_community[row["community_id"]]) for row in communities)
        graph_as_of = parse_time(self.config["graph_as_of"])
        checks["no_future_nodes"] = all(parse_time(row["available_time"]) <= graph_as_of for row in unified_nodes)
        eligible = [row for row in clustering_candidates if row["undersized_cluster_count"] == 0]
        selected = max(eligible or clustering_candidates, key=lambda row: (row["adjusted_score"], row["silhouette"], -row["cluster_count"]))
        checks["positive_silhouette"] = float(selected["silhouette"]) > 0
        checks["selected_cluster_count_matches"] = int(selected["cluster_count"]) == len(communities)
        primary_docs = {"DOC:MSFT:FY2025Q4:10K", "DOC:MSFT:FY2025Q4:ECC"}
        primary_communities = {assignment_lookup.get(document_id) for document_id in primary_docs}
        checks["primary_sources_share_financial_community"] = len(primary_communities) == 1 and None not in primary_communities
        financial_community = next(iter(primary_communities))
        checks["financial_community_has_attributes"] = any(row["source_id"] == financial_community and row["target_layer"] == "ATTRIBUTE" for row in community_member_edges)
        checks["similarity_edges_are_thresholded"] = all(float(row["cosine_similarity"]) + 1e-12 >= float(self.config["method"]["similarity_edge_threshold"]) for row in similarities)
        within_adjacency: dict[str, set[str]] = defaultdict(set)
        for row in similarities:
            if int(row["within_same_community"]):
                left, right = row["source_document_id"], row["target_document_id"]
                within_adjacency[left].add(right)
                within_adjacency[right].add(left)
        connected = True
        for community_id, count in assignment_counts.items():
            members = {row["document_id"] for row in assignments if row["community_id"] == community_id}
            start = next(iter(members))
            reached = {start}
            queue = deque([start])
            while queue:
                current = queue.popleft()
                for neighbor in within_adjacency[current] & members:
                    if neighbor not in reached:
                        reached.add(neighbor)
                        queue.append(neighbor)
            connected &= reached == members
        checks["community_similarity_projection_connected"] = connected
        return {
            "dataset_version": VERSION,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "verification_status": "VERIFIED" if all(checks.values()) else "FAILED",
            "runtime": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scikit_learn": sklearn.__version__,
            },
            "checks": checks,
            "counts": {
                "community_nodes": len(communities),
                "community_document_edges": len(community_document_edges),
                "community_member_edges": len(community_member_edges),
                "community_relation_edges": len(community_relation_edges),
                "community_evidence_links": len(provenance),
                "document_similarity_edges": len(similarities),
                "assigned_documents": len(assignments),
                "unassigned_documents": len(self.docs) - len(assignments),
                "unified_nodes": len(unified_nodes),
                "unified_edges": len(unified_edges),
            },
            "unified_node_counts_by_layer": dict(sorted(Counter(row["layer"] for row in unified_nodes).items(), key=lambda item: LAYER_ORDER[item[0]])),
            "community_sizes": {row["community_id"]: int(row["document_count"]) for row in communities},
            "clustering_candidates": clustering_candidates,
            "selected_clustering": selected,
            "method_notes": [
                "Communities represent similarity among disclosures, not causal or business relations.",
                "Microsoft itself is excluded as a clustering feature because it occurs in nearly every document.",
                "Candidate event flags propagate to community review metadata.",
                "All community member links retain source-document provenance.",
                "Single-document communities are retained when the optimized partition isolates a disclosure; no document is discarded.",
            ],
            "limitations": [
                "This is a single-company, single-quarter community layer; community stability across firms and time is not yet evaluated.",
                "Community titles are deterministic summaries of graph features and are not independently verified factual claims.",
                "The selected number of communities is optimized within the configured range of 6 to 12 only.",
            ],
        }

    def build(self) -> dict[str, Any]:
        self.build_features()
        labels, candidates = self.select_clustering()
        assignment, community_docs = self.assign_communities(labels)
        similarities = self.make_similarity_edges(assignment)
        provenance, provenance_by_member, documents_by_member = self.build_provenance(assignment)
        member_edges = self.make_member_edges(community_docs, provenance, provenance_by_member, documents_by_member)
        communities, summaries, feature_summary = self.make_communities(community_docs, member_edges)
        document_edges, assignments = self.make_document_edges(community_docs)
        relation_edges = self.make_community_relation_edges(similarities)
        unified_nodes, unified_edges = self.make_unified_registries(communities, document_edges, member_edges, relation_edges)
        report = self.validate(communities, document_edges, member_edges, relation_edges, provenance, assignments, similarities, unified_nodes, unified_edges, candidates)
        if report["verification_status"] != "VERIFIED":
            failed = [name for name, result in report["checks"].items() if not result]
            raise RuntimeError(f"Stage-4 quality gates failed: {failed}")

        output = self.root / self.config["output_directory"]
        write_csv(output / "community_nodes.csv", communities, [
            "community_id", "layer", "node_type", "company_id", "quarter_id", "title_zh", "title_en", "community_level",
            "document_count", "news_document_count", "primary_document_count", "knowledge_member_count", "entity_member_count",
            "event_member_count", "attribute_member_count", "first_document_date", "last_document_date", "first_available_time",
            "last_available_time", "top_entity_ids_json", "top_event_types_json", "top_metric_ids_json", "keywords_zh_json",
            "keywords_en_json", "candidate_only", "needs_review", "status", "dataset_version",
        ])
        write_csv(output / "community_document_edges.csv", document_edges, [
            "edge_id", "source_id", "target_id", "relation_type", "source_layer", "target_layer", "membership_score",
            "membership_rank", "confidence", "status", "dataset_version",
        ])
        write_csv(output / "community_member_edges.csv", member_edges, [
            "edge_id", "source_id", "target_id", "relation_type", "source_layer", "target_layer", "member_node_type",
            "document_support_count", "evidence_count", "support_document_ids_json", "provenance_ids_json", "community_coverage_ratio",
            "needs_review", "confidence", "status", "dataset_version",
        ])
        write_csv(output / "community_relation_edges.csv", relation_edges, [
            "edge_id", "source_id", "target_id", "relation_type", "source_layer", "target_layer", "supporting_document_pair_count",
            "maximum_similarity", "mean_similarity", "representative_similarity_edge_id", "confidence", "status", "dataset_version",
        ])
        write_csv(output / "community_evidence_links.csv", provenance, [
            "link_id", "community_id", "member_node_id", "member_layer", "provenance_id", "provenance_type", "source_document_id",
            "source_unit_id", "evidence_text", "unit_char_start", "unit_char_end", "document_char_start", "document_char_end",
            "available_time", "needs_review", "source_table", "dataset_version",
        ])
        write_csv(output / "document_similarity_edges.csv", similarities, [
            "similarity_edge_id", "source_document_id", "target_document_id", "cosine_similarity", "shared_feature_count",
            "top_shared_features_json", "source_community_id", "target_community_id", "within_same_community", "edge_rule", "dataset_version",
        ])
        write_csv(output / "document_community_assignments.csv", assignments, [
            "document_id", "document_type", "title", "available_time", "community_id", "membership_score", "membership_rank",
            "assignment_status", "assignment_reason", "dataset_version",
        ])
        write_csv(output / "community_feature_summary.csv", feature_summary, [
            "community_id", "rank", "feature_id", "feature_type", "feature_label", "reference_node_id", "weighted_score",
            "document_support_count", "document_support_ratio", "needs_review", "dataset_version",
        ])
        write_csv(output / "unified_node_registry.csv", unified_nodes, [
            "node_id", "layer", "node_type", "label", "company_id", "quarter_id", "available_time", "status", "source_table", "dataset_version",
        ])
        write_csv(output / "unified_edge_registry.csv", unified_edges, [
            "edge_id", "source_id", "target_id", "relation_type", "source_layer", "target_layer", "confidence", "status", "source_table", "dataset_version",
        ])
        write_jsonl(output / "community_summaries.jsonl", summaries)
        write_json(output / "stage4_quality_report.json", report)

        feature_catalog = []
        for feature_id, row in sorted(self.feature_catalog.items()):
            feature_catalog.append({"feature_id": feature_id, **row, "dataset_version": VERSION})
        write_jsonl(output / "feature_catalog.jsonl", feature_catalog)

        input_paths = [self.root / relative for relative in self.config["inputs"].values()]
        output_paths = [
            output / "community_nodes.csv", output / "community_document_edges.csv", output / "community_member_edges.csv",
            output / "community_relation_edges.csv", output / "community_evidence_links.csv", output / "document_similarity_edges.csv",
            output / "document_community_assignments.csv", output / "community_feature_summary.csv", output / "unified_node_registry.csv",
            output / "unified_edge_registry.csv", output / "community_summaries.jsonl", output / "feature_catalog.jsonl",
            output / "stage4_quality_report.json",
        ]
        manifest = {
            "dataset_version": VERSION,
            "generated_at": report["generated_at"],
            "algorithm": "TF-IDF weighted graph features + deterministic average-linkage agglomerative clustering",
            "builder": str(Path(__file__).resolve()),
            "builder_sha256": sha256_file(Path(__file__).resolve()),
            "config": str((self.root / "00_配置与说明" / "community_layer_config.json").resolve()),
            "config_sha256": sha256_file(self.root / "00_配置与说明" / "community_layer_config.json"),
            "inputs": [{"path": str(path.resolve()), "sha256": sha256_file(path)} for path in input_paths],
            "outputs": [{"path": str(path.resolve()), "sha256": sha256_file(path)} for path in output_paths],
        }
        write_json(output / "source_manifest.json", manifest)
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    report = CommunityBuilder(args.project_root.resolve(), config).build()
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
