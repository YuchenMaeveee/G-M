#!/usr/bin/env python3
"""Deterministic, time-aware TF-IDF seed retrieval and two-hop expansion."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def parse_time(value: str) -> datetime:
    value = (value or "").strip()
    if not value:
        return datetime.min.replace(tzinfo=timezone.utc)
    normalized = value.replace(" ", "T")
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def canonical_time(value: str) -> str:
    parsed = parse_time(value)
    if parsed == datetime.min.replace(tzinfo=timezone.utc):
        return ""
    return parsed.isoformat(timespec="seconds").replace("+00:00", "Z")


def compact_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def json_list(value: str) -> list[Any]:
    try:
        parsed = json.loads(value or "[]")
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def is_true(value: Any) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes"}


def _later(*values: str) -> str:
    present = [value for value in values if str(value or "").strip()]
    if not present:
        raise ValueError("Index row has no availability timestamp")
    return canonical_time(max(present, key=parse_time))


class GraphSearch:
    """Load search indexes, construct a historical view, rank seeds and expand paths."""

    def __init__(self, project_root: Path, config_path: Path | None = None) -> None:
        self.project_root = project_root.resolve()
        self.config_path = config_path or (
            self.project_root / "retrieval_settings.json"
        )
        self.config = read_json(self.config_path)
        self.index_root = self.project_root / self.config["output_directory"]
        self.nodes = read_csv(self.index_root / "node_search_index.csv")
        self.edges = read_csv(self.index_root / "edge_query_index.csv")
        self.node_by_id = {row["node_id"]: row for row in self.nodes}
        self.graph_as_of = parse_time(self.config["graph_as_of"])
        graph_cutoff = canonical_time(self.config["graph_as_of"])
        for row in self.nodes:
            if "effective_available_time" not in row:
                row["effective_available_time"] = (
                    graph_cutoff
                    if row["layer"] == "COMMUNITY"
                    else _later(row.get("available_time", ""))
                )
            status = str(row.get("status") or "").upper()
            if "candidate_only" not in row:
                row["candidate_only"] = "1" if "CANDIDATE" in status else "0"
            if "needs_review" not in row:
                row["needs_review"] = "1" if "REVIEW" in status else "0"
            for field in (
                "source_document_ids_json",
                "evidence_snippets_json",
                "provenance_locators_json",
            ):
                row.setdefault(field, "[]")
            row.setdefault("value_display", "")
        self.node_by_id = {row["node_id"]: row for row in self.nodes}
        if len(self.node_by_id) != len(self.nodes):
            # Simple indexes may contain exact duplicate rows; the original
            # implementation resolves them by node_id in the same way.
            for row in self.nodes:
                if self.node_by_id[row["node_id"]] != row:
                    raise ValueError(f"Conflicting duplicate node: {row['node_id']}")
        for row in self.edges:
            if "effective_available_time" not in row:
                source = self.node_by_id[row["source_id"]]
                target = self.node_by_id[row["target_id"]]
                row["effective_available_time"] = _later(
                    row.get("available_time", ""),
                    source["effective_available_time"],
                    target["effective_available_time"],
                )
            row.setdefault("evidence_ids_json", "[]")

    def _expand_query(self, query: str) -> str:
        normalized = compact_text(query).lower()
        additions: list[str] = []
        for group in self.config["bilingual_alias_groups"]:
            lowered = [term.lower() for term in group]
            if any(term in normalized for term in lowered):
                additions.extend(group)
        return compact_text(" ".join([query, *additions]))

    def _intent_weights(self, query: str) -> dict[str, float]:
        lowered = query.lower()
        weights = {
            "COMMUNITY": 1.0,
            "DOCUMENT": 1.0,
            "KNOWLEDGE": 1.0,
            "ATTRIBUTE": 1.0,
        }
        attribute_terms = (
            "how much",
            "what was",
            "percentage",
            "margin",
            "revenue",
            "sales",
            "income",
            "guidance",
            "cost",
            "expense",
            "cash",
            "debt",
            "repurchase",
            "dividend",
            "多少",
            "数值",
            "毛利",
            "收入",
            "净利润",
            "指引",
            "费用",
            "现金",
            "回购",
        )
        document_terms = (
            "document",
            "filing",
            "10-q",
            "transcript",
            "source",
            "文档",
            "财报",
            "电话会",
            "来源",
        )
        event_terms = (
            "what happened",
            "event",
            "lawsuit",
            "launch",
            "change",
            "action",
            "发生",
            "事件",
            "诉讼",
            "变化",
            "行动",
        )
        topic_terms = ("topic", "theme", "community", "cluster", "主题", "社区", "聚类")
        if any(term in lowered for term in attribute_terms):
            weights["ATTRIBUTE"] = 3.2
            weights["KNOWLEDGE"] = 0.95
            weights["COMMUNITY"] = 0.75
        if any(term in lowered for term in document_terms):
            weights["DOCUMENT"] = 1.3
        if any(term in lowered for term in event_terms):
            weights["KNOWLEDGE"] = 1.22
        if any(term in lowered for term in topic_terms):
            weights["COMMUNITY"] = 1.25
        return weights

    def historical_view(
        self,
        as_of: str | None = None,
        candidate_policy: str = "flag",
    ) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
        if candidate_policy not in {"flag", "exclude", "only"}:
            raise ValueError("candidate_policy must be flag, exclude, or only")
        cutoff = parse_time(as_of) if as_of else self.graph_as_of
        if cutoff > self.graph_as_of:
            cutoff = self.graph_as_of
        eligible_nodes: list[dict[str, str]] = []
        for row in self.nodes:
            if parse_time(row["effective_available_time"]) > cutoff:
                continue
            candidate = is_true(row["candidate_only"])
            if candidate_policy == "exclude" and candidate:
                continue
            if candidate_policy == "only" and not candidate:
                continue
            eligible_nodes.append(row)
        eligible_ids = {row["node_id"] for row in eligible_nodes}
        eligible_edges = [
            row
            for row in self.edges
            if row["source_id"] in eligible_ids
            and row["target_id"] in eligible_ids
            and parse_time(row["effective_available_time"]) <= cutoff
        ]
        meta = {
            "requested_as_of": as_of or canonical_time(self.config["graph_as_of"]),
            "effective_as_of": cutoff.isoformat(timespec="seconds").replace(
                "+00:00", "Z"
            ),
            "graph_as_of_cap_applied": bool(
                as_of and parse_time(as_of) > self.graph_as_of
            ),
            "candidate_policy": candidate_policy,
            "eligible_nodes": len(eligible_nodes),
            "eligible_edges": len(eligible_edges),
            "community_nodes_enabled": any(
                row["layer"] == "COMMUNITY" for row in eligible_nodes
            ),
            "temporal_rule": self.config["retrieval"]["community_temporal_policy"],
        }
        return eligible_nodes, eligible_edges, meta

    def search(
        self,
        query: str,
        *,
        as_of: str | None = None,
        top_k_seeds: int | None = None,
        max_hops: int | None = None,
        max_neighbors_per_node: int | None = None,
        candidate_policy: str | None = None,
    ) -> dict[str, Any]:
        retrieval = self.config["retrieval"]
        top_k_seeds = top_k_seeds or int(retrieval["top_k_seeds"])
        max_hops = max_hops if max_hops is not None else int(retrieval["max_hops"])
        max_neighbors_per_node = max_neighbors_per_node or int(
            retrieval["max_neighbors_per_node"]
        )
        candidate_policy = candidate_policy or retrieval["default_candidate_policy"]
        nodes, edges, view = self.historical_view(as_of, candidate_policy)
        if not nodes:
            return {
                "query": query,
                "expanded_query": self._expand_query(query),
                "view": view,
                "seed_nodes": [],
                "context_nodes": [],
                "context_edges": [],
                "warnings": [
                    "No nodes are available in the requested historical view."
                ],
            }

        expanded_query = self._expand_query(query)
        texts = [row["search_text"] for row in nodes]
        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(int(retrieval["ngram_min"]), int(retrieval["ngram_max"])),
            lowercase=True,
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform([*texts, expanded_query])
        raw_scores = (matrix[:-1] @ matrix[-1].T).toarray().ravel()
        layer_weights = self.config["layer_weights"]
        intent_weights = self._intent_weights(expanded_query)
        query_terms = sorted(
            {
                term
                for term in re.findall(
                    r"[a-z0-9][a-z0-9._-]+|[\u4e00-\u9fff]{2,}", expanded_query.lower()
                )
                if len(term) >= 2
            },
            key=len,
            reverse=True,
        )
        scored: list[tuple[float, dict[str, str]]] = []
        for raw, row in zip(raw_scores, nodes):
            haystack = row["search_text"].lower()
            exact_bonus = min(
                0.18, 0.025 * sum(1 for term in query_terms if term in haystack)
            )
            score = (
                (float(raw) + exact_bonus)
                * float(layer_weights[row["layer"]])
                * intent_weights[row["layer"]]
            )
            if row["node_type"] == "Event" and any(
                term in expanded_query.lower()
                for term in (
                    "event",
                    "happened",
                    "lawsuit",
                    "action",
                    "事件",
                    "发生",
                    "诉讼",
                )
            ):
                score *= 1.12
            if score >= float(retrieval["minimum_seed_score"]):
                scored.append((score, row))
        scored.sort(key=lambda item: (-item[0], item[1]["node_id"]))
        seeds = scored[:top_k_seeds]
        seed_scores = {row["node_id"]: score for score, row in seeds}

        relation_priorities = self.config["relation_priorities"]
        adjacency: dict[str, list[tuple[dict[str, str], str]]] = defaultdict(list)
        for edge in edges:
            adjacency[edge["source_id"]].append((edge, edge["target_id"]))
            adjacency[edge["target_id"]].append((edge, edge["source_id"]))
        lexical_scores = {
            row["node_id"]: float(raw) for raw, row in zip(raw_scores, nodes)
        }
        context_scores: dict[str, float] = dict(seed_scores)
        hop_by_node: dict[str, int] = {node_id: 0 for node_id in seed_scores}
        via_edge: dict[str, str] = {node_id: "" for node_id in seed_scores}
        used_edges: dict[str, dict[str, str]] = {}
        queue = deque((node_id, 0, score) for node_id, score in seed_scores.items())
        while queue:
            current, hop, parent_score = queue.popleft()
            if hop >= max_hops:
                continue
            candidates = []
            for edge, neighbor in adjacency.get(current, []):
                priority = float(relation_priorities.get(edge["relation_type"], 0.5))
                lexical = lexical_scores.get(neighbor, 0.0)
                candidate_score = (
                    parent_score * priority * (0.72 ** (hop + 1)) + lexical * 0.25
                )
                candidates.append((candidate_score, edge, neighbor))
            candidates.sort(key=lambda item: (-item[0], item[1]["edge_id"], item[2]))
            for candidate_score, edge, neighbor in candidates[:max_neighbors_per_node]:
                used_edges[edge["edge_id"]] = edge
                if candidate_score <= context_scores.get(neighbor, -1.0):
                    continue
                context_scores[neighbor] = candidate_score
                hop_by_node[neighbor] = hop + 1
                via_edge[neighbor] = edge["edge_id"]
                queue.append((neighbor, hop + 1, candidate_score))

        eligible_by_id = {row["node_id"]: row for row in nodes}
        ranked_context_ids = sorted(
            context_scores,
            key=lambda node_id: (
                -context_scores[node_id],
                hop_by_node[node_id],
                node_id,
            ),
        )
        context_limit = max(top_k_seeds * 5, 30)
        ranked_context_ids = ranked_context_ids[:context_limit]
        context_set = set(ranked_context_ids)
        context_edges = [
            edge
            for edge in used_edges.values()
            if edge["source_id"] in context_set and edge["target_id"] in context_set
        ]
        context_edges.sort(
            key=lambda row: (int(row.get("hop", "0") or 0), row["edge_id"])
        )

        seed_payload = []
        for rank, (score, row) in enumerate(seeds, start=1):
            seed_payload.append(
                self._node_payload(row, rank=rank, score=score, hop=0, via_edge="")
            )
        context_payload = []
        for rank, node_id in enumerate(ranked_context_ids, start=1):
            row = eligible_by_id[node_id]
            context_payload.append(
                self._node_payload(
                    row,
                    rank=rank,
                    score=context_scores[node_id],
                    hop=hop_by_node[node_id],
                    via_edge=via_edge[node_id],
                )
            )
        edge_payload = [
            {
                "edge_id": row["edge_id"],
                "source_id": row["source_id"],
                "target_id": row["target_id"],
                "relation_type": row["relation_type"],
                "confidence": float(row["confidence"] or 0.0),
                "status": row["status"],
                "effective_available_time": row["effective_available_time"],
                "evidence_ids": json_list(row["evidence_ids_json"]),
            }
            for row in context_edges
        ]
        warnings = []
        if any(item["candidate_only"] for item in context_payload):
            warnings.append(
                "Results include candidate/review nodes. Inspect status and evidence before treating them as facts."
            )
        if view["community_nodes_enabled"]:
            warnings.append(
                "Community nodes are retrieval structures derived from the complete-quarter graph, not factual or causal relations."
            )
        return {
            "query": query,
            "expanded_query": expanded_query,
            "view": view,
            "seed_nodes": seed_payload,
            "context_nodes": context_payload,
            "context_edges": edge_payload,
            "warnings": warnings,
        }

    @staticmethod
    def _node_payload(
        row: dict[str, str], *, rank: int, score: float, hop: int, via_edge: str
    ) -> dict[str, Any]:
        return {
            "rank": rank,
            "node_id": row["node_id"],
            "layer": row["layer"],
            "node_type": row["node_type"],
            "label": row["label"],
            "score": round(float(score), 8),
            "hop": hop,
            "via_edge_id": via_edge,
            "effective_available_time": row["effective_available_time"],
            "status": row["status"],
            "candidate_only": is_true(row["candidate_only"]),
            "needs_review": is_true(row["needs_review"]),
            "value_display": row["value_display"],
            "source_document_ids": json_list(row["source_document_ids_json"]),
            "evidence_snippets": json_list(row["evidence_snippets_json"]),
            "provenance_locators": json_list(row["provenance_locators_json"]),
        }
