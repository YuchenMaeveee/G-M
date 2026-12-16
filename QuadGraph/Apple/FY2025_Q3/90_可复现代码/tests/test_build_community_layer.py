#!/usr/bin/env python3
"""Regression tests for the Apple FY2025 Q3 Community Layer."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import unittest
from collections import Counter, defaultdict, deque
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "07_社区层与四层整合"
SCRIPT = ROOT / "90_可复现代码" / "scripts" / "build_community_layer.py"
CONFIG = ROOT / "00_配置与说明" / "community_layer_config.json"


def rows(name: str) -> list[dict[str, str]]:
    with (OUT / name).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def jsonl(name: str) -> list[dict]:
    result = []
    with (OUT / name).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                result.append(json.loads(line))
    return result


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CommunityLayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.communities = rows("community_nodes.csv")
        cls.document_edges = rows("community_document_edges.csv")
        cls.member_edges = rows("community_member_edges.csv")
        cls.relation_edges = rows("community_relation_edges.csv")
        cls.provenance = rows("community_evidence_links.csv")
        cls.similarities = rows("document_similarity_edges.csv")
        cls.assignments = rows("document_community_assignments.csv")
        cls.unified_nodes = rows("unified_node_registry.csv")
        cls.unified_edges = rows("unified_edge_registry.csv")

    def test_01_quality_report_verified(self) -> None:
        report = json.loads((OUT / "stage4_quality_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["verification_status"], "VERIFIED")
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual(report["counts"]["community_nodes"], 12)
        self.assertEqual(report["counts"]["unassigned_documents"], 0)
        self.assertGreater(report["selected_clustering"]["silhouette"], 0)

    def test_02_unified_registry_has_exactly_four_layers(self) -> None:
        counts = Counter(row["layer"] for row in self.unified_nodes)
        self.assertEqual(counts, {"COMMUNITY": 12, "DOCUMENT": 54, "KNOWLEDGE": 118, "ATTRIBUTE": 234})
        self.assertEqual(len(self.unified_nodes), 418)
        self.assertEqual(len(self.unified_edges), 2361)

    def test_03_every_document_is_assigned_once(self) -> None:
        assigned = [row["document_id"] for row in self.assignments]
        self.assertEqual(len(assigned), 54)
        self.assertEqual(len(set(assigned)), 54)
        edge_pairs = {(row["source_id"], row["target_id"]) for row in self.document_edges}
        self.assertTrue(all((row["community_id"], row["document_id"]) in edge_pairs for row in self.assignments))

    def test_04_community_sizes_and_counts_are_exact(self) -> None:
        assignment_counts = Counter(row["community_id"] for row in self.assignments)
        member_counts = Counter(row["source_id"] for row in self.member_edges)
        for community in self.communities:
            community_id = community["community_id"]
            self.assertGreaterEqual(int(community["document_count"]), 1)
            self.assertEqual(int(community["document_count"]), assignment_counts[community_id])
            self.assertEqual(int(community["knowledge_member_count"]) + int(community["attribute_member_count"]), member_counts[community_id])

    def test_05_primary_sources_share_financial_community(self) -> None:
        lookup = {row["document_id"]: row["community_id"] for row in self.assignments}
        financial = lookup["DOC:AAPL:FY2025Q3:10Q"]
        self.assertEqual(financial, lookup["DOC:AAPL:FY2025Q3:ECC"])
        node = next(row for row in self.communities if row["community_id"] == financial)
        self.assertIn("财务业绩", node["title_zh"])
        self.assertGreater(int(node["attribute_member_count"]), 0)

    def test_06_every_member_edge_has_matching_provenance(self) -> None:
        pairs = {(row["community_id"], row["member_node_id"]) for row in self.provenance}
        assignment = {row["document_id"]: row["community_id"] for row in self.assignments}
        self.assertTrue(all((row["source_id"], row["target_id"]) in pairs for row in self.member_edges))
        self.assertTrue(all(assignment[row["source_document_id"]] == row["community_id"] for row in self.provenance))
        self.assertEqual(len({row["link_id"] for row in self.provenance}), len(self.provenance))

    def test_07_candidate_flags_are_preserved(self) -> None:
        review_counts = Counter()
        for edge in self.member_edges:
            if int(edge["needs_review"]):
                review_counts[edge["source_id"]] += 1
        for community in self.communities:
            self.assertEqual(int(community["candidate_only"]), 1)
            self.assertEqual(bool(int(community["needs_review"])), bool(review_counts[community["community_id"]]))

    def test_08_unified_edges_have_valid_endpoints_and_layers(self) -> None:
        layers = {row["node_id"]: row["layer"] for row in self.unified_nodes}
        self.assertEqual(len(layers), len(self.unified_nodes))
        for edge in self.unified_edges:
            self.assertIn(edge["source_id"], layers)
            self.assertIn(edge["target_id"], layers)
            self.assertEqual(edge["source_layer"], layers[edge["source_id"]])
            self.assertEqual(edge["target_layer"], layers[edge["target_id"]])

    def test_09_similarity_projection_is_thresholded_and_connected(self) -> None:
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        threshold = float(config["method"]["similarity_edge_threshold"])
        self.assertTrue(all(float(row["cosine_similarity"]) + 1e-12 >= threshold for row in self.similarities))
        adjacency: dict[str, set[str]] = defaultdict(set)
        for row in self.similarities:
            if int(row["within_same_community"]):
                left, right = row["source_document_id"], row["target_document_id"]
                adjacency[left].add(right)
                adjacency[right].add(left)
        by_community: dict[str, set[str]] = defaultdict(set)
        for row in self.assignments:
            by_community[row["community_id"]].add(row["document_id"])
        for members in by_community.values():
            start = next(iter(members))
            reached = {start}
            queue = deque([start])
            while queue:
                current = queue.popleft()
                for neighbor in adjacency[current] & members:
                    if neighbor not in reached:
                        reached.add(neighbor)
                        queue.append(neighbor)
            self.assertEqual(reached, members)

    def test_10_core_outputs_are_reproducible(self) -> None:
        core_names = [
            "community_nodes.csv", "community_document_edges.csv", "community_member_edges.csv",
            "community_relation_edges.csv", "community_evidence_links.csv", "document_similarity_edges.csv",
            "document_community_assignments.csv", "community_feature_summary.csv", "unified_node_registry.csv",
            "unified_edge_registry.csv", "community_summaries.jsonl", "feature_catalog.jsonl",
        ]
        before = {name: digest(OUT / name) for name in core_names}
        subprocess.run(
            [sys.executable, str(SCRIPT), "--project-root", str(ROOT), "--config", str(CONFIG)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        after = {name: digest(OUT / name) for name in core_names}
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main(verbosity=2)
