from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "90_可复现代码" / "scripts" / "filter_quarter_news.py"
CONFIG = ROOT / "00_配置与说明" / "news_filter_config.json"
SPEC = importlib.util.spec_from_file_location("filter_quarter_news", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class QuarterNewsFilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = json.loads(CONFIG.read_text(encoding="utf-8"))

    def make_raw(self, **updates):
        row = {
            "date": "2024-10-01",
            "datetime": "2024-10-01T12:00:00Z",
            "title": "Microsoft reports revenue increased 5% in the quarter",
            "description": "Microsoft posted stronger quarterly revenue.",
            "content": "Microsoft reported that revenue increased 5% to $65 billion.",
            "source": "Reuters",
            "source_quality_tier": 4,
            "url": "https://example.com/microsoft-result?utm_source=test",
            "relation": "direct",
            "direct_terms": ["Microsoft/MSFT"],
            "indirect_terms": [],
            "match_locations": ["title", "description", "content"],
        }
        row.update(updates)
        return row

    def test_temporal_scope(self):
        in_quarter = MODULE.normalize_article(self.make_raw(), 1, self.config)
        self.assertEqual(in_quarter["temporal_role"], "IN_FISCAL_QUARTER")

        disclosure = MODULE.normalize_article(
            self.make_raw(date="2025-01-15"), 2, self.config
        )
        self.assertIsNone(disclosure)

        out_of_scope = MODULE.normalize_article(
            self.make_raw(date="2025-02-10"), 3, self.config
        )
        self.assertIsNone(out_of_scope)

    def test_known_event_is_kept(self):
        row = MODULE.normalize_article(self.make_raw(), 1, self.config)
        row = MODULE.analyze_article(row)
        row.update(
            {
                "duplicate_cluster_source_count": 1,
                "duplicate_cluster_id": "TEST",
                "is_cluster_representative": True,
                "duplicate_of_raw_news_id": "",
            }
        )
        MODULE.score_and_decide(row, self.config)
        self.assertIn("FINANCIAL_PERFORMANCE_CHANGE", row["known_event_types"])
        self.assertEqual(row["selection_status"], "AUTO_KEEP")

    def test_open_event_safety_channel(self):
        raw = self.make_raw(
            title="Microsoft changes cloud customer eligibility rules in Brazil",
            description="The company announced a new policy for developers.",
            content=(
                "Microsoft changed cloud eligibility rules in Brazil after reviewing "
                "its regional market policy."
            ),
            source="zdnet.com",
            source_quality_tier=2,
        )
        row = MODULE.analyze_article(
            MODULE.normalize_article(raw, 1, self.config)
        )
        self.assertTrue(row["open_event_flag"])
        self.assertTrue(row["meaningful_edge_candidate"])

    def test_incidental_mention_has_no_meaningful_edge(self):
        raw = self.make_raw(
            title="Austrian sensor company completes a lighting acquisition",
            description="The transaction concerns two European manufacturers.",
            content="The sensor company is one of many suppliers whose products can appear in Microsoft devices.",
            source="Reuters",
            source_quality_tier=4,
            relation="direct",
            match_locations=["content"],
        )
        row = MODULE.analyze_article(
            MODULE.normalize_article(raw, 1, self.config)
        )
        self.assertFalse(row["meaningful_edge_candidate"])

    def test_exact_duplicate_cluster(self):
        first = MODULE.analyze_article(
            MODULE.normalize_article(self.make_raw(), 1, self.config)
        )
        second = MODULE.analyze_article(
            MODULE.normalize_article(
                self.make_raw(
                    source="The Wall Street Journal",
                    url="https://example.org/same-story",
                ),
                2,
                self.config,
            )
        )
        clusters, warnings = MODULE.build_duplicate_clusters(
            [first, second], self.config
        )
        self.assertFalse(warnings)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(len(clusters[0]), 2)

    def test_former_microsoft_reference_is_rejected(self):
        raw = self.make_raw(
            title="Former Microsoft executive joins a retail company",
            description="The former Microsoft executive was appointed by another company.",
            content="A former Microsoft executive joined the retailer's board.",
            source="americanbankingnews.com",
            source_quality_tier=2,
        )
        row = MODULE.analyze_article(
            MODULE.normalize_article(raw, 1, self.config)
        )
        row.update(
            {
                "duplicate_cluster_source_count": 1,
                "duplicate_cluster_id": "TEST",
                "is_cluster_representative": True,
                "duplicate_of_raw_news_id": "",
            }
        )
        MODULE.score_and_decide(row, self.config)
        self.assertIn("INCIDENTAL_MICROSOFT_REFERENCE", row["noise_types"])
        self.assertEqual(row["selection_status"], "REJECT")

    def test_deal_and_institutional_holding_are_noise(self):
        deal = MODULE.analyze_article(
            MODULE.normalize_article(
                self.make_raw(
                    title="Microsoft deals include $40 off Surface at Walmart",
                    description="Microsoft products are on sale.",
                ),
                1,
                self.config,
            )
        )
        holding = MODULE.analyze_article(
            MODULE.normalize_article(
                self.make_raw(
                    title="Stonebridge Sells 3,095 Shares of Microsoft Corp.",
                    description="The investment adviser trimmed its position.",
                ),
                2,
                self.config,
            )
        )
        self.assertIn("DEAL_OR_DISCOUNT", deal["noise_types"])
        self.assertIn("INSTITUTIONAL_HOLDINGS", holding["noise_types"])

        holding_variant = MODULE.analyze_article(
            MODULE.normalize_article(
                self.make_raw(
                    title="2,060 Shares in Microsoft Corp. Acquired by BFI Infinity Ltd.",
                    description="The fund changed its holdings.",
                ),
                3,
                self.config,
            )
        )
        self.assertIn("INSTITUTIONAL_HOLDINGS", holding_variant["noise_types"])


if __name__ == "__main__":
    unittest.main()
