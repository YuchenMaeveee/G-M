from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "00_配置与说明" / "high_precision_selection_config.json"
NODES = ROOT / "01_最终新闻节点" / "microsoft_fy2025_q2_news_nodes.jsonl"
EDGES = ROOT / "02_后续知识抽取" / "news_relation_candidates.csv"
SUMMARY = ROOT / "03_审计与溯源" / "final_news_summary.json"


class FinalizedNewsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))
        cls.nodes = [
            json.loads(line)
            for line in NODES.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        with EDGES.open("r", encoding="utf-8-sig", newline="") as stream:
            cls.edges = list(csv.DictReader(stream))
        cls.summary = json.loads(SUMMARY.read_text(encoding="utf-8"))

    def test_selected_count_matches_config(self):
        self.assertEqual(len(self.nodes), len(self.config["selected_raw_news_ids"]))
        self.assertEqual(self.summary["authoritative_node_count"], len(self.nodes))

    def test_ids_are_unique_and_selection_is_final(self):
        self.assertEqual(len({node["node_id"] for node in self.nodes}), len(self.nodes))
        self.assertTrue(
            all(node["selection_status"] == "FINAL_KEEP_HIGH_PRECISION" for node in self.nodes)
        )

    def test_all_news_inside_official_fiscal_quarter(self):
        self.assertTrue(
            all("2024-10-01" <= node["publication_date"] <= "2024-12-31" for node in self.nodes)
        )

    def test_all_nodes_have_about_company_candidate_edge(self):
        edge_keys = {(edge["source_node_id"], edge["relation"]) for edge in self.edges}
        self.assertTrue(all((node["node_id"], "ABOUT_COMPANY") in edge_keys for node in self.nodes))

    def test_no_institutional_holding_headlines(self):
        forbidden = ("stock holdings", "stock position", "shares sold", "shares acquired")
        self.assertFalse(
            any(any(term in node["title"].lower() for term in forbidden) for node in self.nodes)
        )


if __name__ == "__main__":
    unittest.main()
