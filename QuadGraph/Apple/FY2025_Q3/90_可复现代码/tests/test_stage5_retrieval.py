from __future__ import annotations

import csv
import hashlib
import json
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = PROJECT_ROOT / "90_可复现代码" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from quadgraph_retrieval import QuadGraphSearch, parse_time  # noqa: E402


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class Stage5RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.stage5 = PROJECT_ROOT / "08_检索与图数据库接口"
        cls.quality = json.loads((cls.stage5 / "stage5_quality_report.json").read_text(encoding="utf-8"))
        cls.nodes = read_csv(cls.stage5 / "node_search_index.csv")
        cls.edges = read_csv(cls.stage5 / "edge_query_index.csv")
        cls.engine = QuadGraphSearch(PROJECT_ROOT)

    def test_quality_report_verified(self) -> None:
        self.assertEqual(self.quality["verification_status"], "VERIFIED")
        self.assertTrue(all(self.quality["checks"].values()))

    def test_index_counts_match_graph(self) -> None:
        self.assertEqual(len(self.nodes), 418)
        self.assertEqual(len(self.edges), 2361)

    def test_all_edge_endpoints_exist(self) -> None:
        node_ids = {row["node_id"] for row in self.nodes}
        self.assertTrue(all(row["source_id"] in node_ids and row["target_id"] in node_ids for row in self.edges))

    def test_candidate_boundary_is_preserved(self) -> None:
        self.assertEqual(sum(row["candidate_only"] == "1" for row in self.nodes), 39)
        candidate_events = [row for row in self.nodes if row["node_type"] == "Event" and row["candidate_only"] == "1"]
        self.assertEqual(len(candidate_events), 27)

    def test_complete_quarter_communities_are_temporally_guarded(self) -> None:
        communities = [row for row in self.nodes if row["layer"] == "COMMUNITY"]
        self.assertEqual(len(communities), 12)
        self.assertTrue(all(row["temporal_basis"] == "COMPLETE_QUARTER_DERIVED" for row in communities))
        historical_nodes, _, meta = self.engine.historical_view("2025-02-01T23:59:59Z", "flag")
        self.assertFalse(meta["community_nodes_enabled"])
        self.assertFalse(any(row["layer"] == "COMMUNITY" for row in historical_nodes))

    def test_historical_view_contains_no_future_records(self) -> None:
        cutoff = parse_time("2025-02-01T23:59:59Z")
        nodes, edges, _ = self.engine.historical_view("2025-02-01T23:59:59Z", "flag")
        self.assertTrue(all(parse_time(row["effective_available_time"]) <= cutoff for row in nodes))
        self.assertTrue(all(parse_time(row["effective_available_time"]) <= cutoff for row in edges))

    def test_financial_query_retrieves_gross_margin_guidance(self) -> None:
        result = self.engine.search("What gross margin guidance did Apple give for FY2025 Q4?")
        node_ids = {row["node_id"] for row in result["context_nodes"]}
        self.assertIn("ATTR:AAPL:52720dde90d1dd03a387", node_ids)

    def test_bilingual_benchmark_all_passes(self) -> None:
        rows = read_csv(self.stage5 / "benchmark_summary.csv")
        self.assertEqual(len(rows), 16)
        self.assertTrue(all(row["passed"] == "1" for row in rows))
        self.assertEqual({row["language"] for row in rows}, {"en", "zh"})

    def test_neo4j_export_counts_match(self) -> None:
        self.assertEqual(len(read_csv(self.stage5 / "neo4j_nodes.csv")), len(self.nodes))
        self.assertEqual(len(read_csv(self.stage5 / "neo4j_relationships.csv")), len(self.edges))

    def test_manifest_hashes_match(self) -> None:
        manifest = json.loads((self.stage5 / "source_manifest.json").read_text(encoding="utf-8"))
        for record in manifest["files"]:
            path = PROJECT_ROOT / record["relative_path"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record["sha256"])


if __name__ == "__main__":
    unittest.main()
