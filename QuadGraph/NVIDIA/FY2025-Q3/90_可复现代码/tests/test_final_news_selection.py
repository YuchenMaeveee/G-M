from __future__ import annotations

import csv
import hashlib
import json
import unittest
from pathlib import Path


ROOT = Path(r"D:\G-M\outputs\NVIDIA_QuadGraph\FY2025_Q3")
NODES = ROOT / "01_最终新闻节点" / "nvidia_fy2025_q3_news_nodes.jsonl"
EDGES = ROOT / "02_新闻关系候选" / "news_relation_candidates.csv"
SUMMARY = ROOT / "03_审计与溯源" / "final_news_summary.json"
MANIFEST = ROOT / "03_审计与溯源" / "finalization_manifest.json"
SELECTION = ROOT / "00_配置与说明" / "high_precision_selection_config.json"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class FinalNewsSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nodes = read_jsonl(NODES)
        with EDGES.open("r", encoding="utf-8-sig", newline="") as stream:
            cls.edges = list(csv.DictReader(stream))
        cls.summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
        cls.manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        cls.selection = json.loads(SELECTION.read_text(encoding="utf-8"))

    def test_selected_count_matches_config(self) -> None:
        self.assertEqual(len(self.nodes), len(self.selection["selected_raw_news_ids"]))
        self.assertGreaterEqual(len(self.nodes), 50)
        self.assertLessEqual(len(self.nodes), 100)

    def test_temporal_scope_is_exact(self) -> None:
        self.assertTrue(all("2024-07-29" <= row["publication_date"] <= "2024-10-27" for row in self.nodes))
        self.assertEqual(self.summary["news_period_start"], "2024-07-29")
        self.assertEqual(self.summary["news_period_end"], "2024-10-27")

    def test_identifiers_are_unique(self) -> None:
        self.assertEqual(len({row["node_id"] for row in self.nodes}), len(self.nodes))
        self.assertEqual(len({row["raw_news_id"] for row in self.nodes}), len(self.nodes))

    def test_every_node_has_company_edge(self) -> None:
        company_sources = {
            row["source_node_id"]
            for row in self.edges
            if row["relation"] == "ABOUT_COMPANY" and row["target_candidate_id"] == "COMPANY:NVDA"
        }
        self.assertEqual(company_sources, {row["node_id"] for row in self.nodes})

    def test_sources_are_high_quality(self) -> None:
        allowed = {"Reuters", "Financial Times", "The Wall Street Journal"}
        self.assertTrue(all(row["source"] in allowed for row in self.nodes))

    def test_no_obvious_stock_advice_titles(self) -> None:
        blocked = ("should you buy", "stock to buy", "portfolio?", "heading to $", "price target")
        titles = [row["title"].lower() for row in self.nodes]
        self.assertTrue(all(not any(term in title for term in blocked) for title in titles))

    def test_manifest_hashes_match(self) -> None:
        for item in self.manifest["files"]:
            path = Path(item["path"])
            self.assertTrue(path.is_file(), path)
            self.assertEqual(sha256(path), item["sha256"], path)


if __name__ == "__main__":
    unittest.main()
