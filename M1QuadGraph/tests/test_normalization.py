from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from m1_quadgraph.common import PROJECT_ROOT, read_json
from m1_quadgraph.normalization import (
    MetricRegistry,
    family_metadata,
    normalize_numeric,
    numeric_target,
    stage_metadata,
    unit_spec,
)
from m1_quadgraph.indexing import _attribute, _event_groups, _question_target


class NormalizationChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = MetricRegistry(
            read_json(PROJECT_ROOT / "config/metric_registry.json")
        )
        cls.rules = read_json(PROJECT_ROOT / "config/event_transition_rules.json")

    def test_related_metrics_cannot_replace_each_other(self) -> None:
        cash = self.registry.resolve("Cash and cash equivalents")["metric_id"]
        aggregate = self.registry.resolve(
            "Total cash, cash equivalents, and marketable securities"
        )["metric_id"]
        self.assertNotEqual(cash, aggregate)
        self.assertNotEqual(
            self.registry.resolve("total liabilities")["metric_id"],
            self.registry.resolve("accrued current liabilities")["metric_id"],
        )
        self.assertIsNone(self.registry.resolve("net income")["metric_id"])
        self.assertEqual(
            self.registry.resolve("retained earnings")["metric_id"], "retained_earnings"
        )

    def test_full_phrase_matching_prevents_subtotal_substitution(self) -> None:
        self.assertIsNone(
            self.registry.resolve("total liabilities and equity")["metric_id"]
        )
        self.assertIsNone(
            self.registry.resolve("cash and investments including restricted cash")[
                "metric_id"
            ]
        )

    def test_unit_scaling_preserves_zero_and_sign(self) -> None:
        self.assertEqual(
            normalize_numeric("23000000000", "USD")["canonical_value"], 23000
        )
        self.assertEqual(
            normalize_numeric("23", "USD billion")["canonical_value"], 23000
        )
        self.assertEqual(normalize_numeric("0", "USD_MILLIONS")["canonical_value"], 0)
        self.assertEqual(
            normalize_numeric("(2,500)", "USD_MILLIONS")["canonical_value"], -2500
        )
        self.assertIsNone(normalize_numeric("NaN", "USD_MILLIONS")["canonical_value"])
        self.assertIsNone(normalize_numeric("23", "unknown")["canonical_value"])

    def test_percentage_is_not_silently_treated_as_ratio(self) -> None:
        self.assertEqual(normalize_numeric("15", "PERCENT")["canonical_value"], 15)
        self.assertNotEqual(
            unit_spec("PERCENT")["canonical_unit"], unit_spec("ratio")["canonical_unit"]
        )

    def test_question_text_does_not_supply_an_observed_prior_value(self) -> None:
        target = numeric_target(
            "What will Apple's net accounts receivable balance be next quarter?",
            self.registry,
        )
        self.assertEqual(target["metric_id"], "accounts_receivable_net")
        self.assertNotIn("prior_value", target)

    def test_future_statement_is_planning_not_completion(self) -> None:
        meta = stage_metadata(
            [
                {
                    "source_evidence_id": "E1",
                    "evidence_text": "The company will have launched the product by next year.",
                }
            ],
            self.rules,
        )
        self.assertEqual(meta["event_stage"], "planning")
        self.assertNotIn("completed", meta["stage_candidates"])

    def test_negation_and_conflicting_stages_remain_uncertain(self) -> None:
        negated = stage_metadata(
            [
                {
                    "source_evidence_id": "E1",
                    "evidence_text": "The merger has not completed.",
                }
            ],
            self.rules,
        )
        self.assertEqual(negated["event_stage"], "unknown")
        mixed = stage_metadata(
            [
                {
                    "source_evidence_id": "E2",
                    "evidence_text": "The application was approved. The launch was delayed.",
                }
            ],
            self.rules,
        )
        self.assertEqual(mixed["event_stage"], "unknown")
        self.assertEqual(mixed["signal_polarity"], "mixed")

    def test_announcement_does_not_automatically_mean_product_launch(self) -> None:
        meta = family_metadata("Will the company announce a dividend?", self.rules)
        self.assertEqual(meta["event_family"], "capital_financing")

    def test_missing_anchor_is_recorded_without_proxy_value(self) -> None:
        q = {
            "sample_id": "x",
            "question": "What will Apple's retained earnings balance be next quarter?",
            "answer_format": "number",
            "unit": "USD million",
        }
        target = _question_target(q, [], [], self.registry, self.rules)
        self.assertEqual(target["anchor_status"], "MISSING")
        self.assertEqual(target["anchor_candidate_node_ids"], [])
        self.assertNotIn("prior_value", target)

    def test_future_source_metadata_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _attribute(
                {
                    "attribute_id": "A1",
                    "metric_id": "METRIC:CASH_AND_CASH_EQUIVALENTS",
                    "metric_name": "Cash and cash equivalents",
                    "available_time_first": "2025-07-31",
                },
                Path("example.csv"),
                2,
                {"available_time": "2025-04-25"},
                [],
                self.registry,
                "2025-04-25T23:59:59Z",
            )

    def test_event_source_mentions_keep_all_units_and_participants(self) -> None:
        rows = [
            {
                "event_id": "E1",
                "event_type": "GUIDANCE_OUTLOOK",
                "primary_unit_id": "U1",
                "entity_ids_json": '["A"]',
            },
            {
                "event_id": "E1",
                "event_type": "GUIDANCE_OUTLOOK",
                "primary_unit_id": "U2",
                "entity_ids_json": '["A", "B"]',
            },
        ]
        group = _event_groups(rows)["E1"]
        self.assertEqual(group["_primary_unit_ids"], ["U1", "U2"])
        self.assertEqual(group["_source_csv_rows"], [2, 3])
        self.assertEqual(len(group["_source_variants"]), 2)


if __name__ == "__main__":
    unittest.main()
