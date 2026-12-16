"""Unit/column/reference arithmetic checks; no model calls."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m1_quadgraph.common import PROJECT_ROOT, read_json, is_available_by, make_sample_id
from m1_quadgraph.numeric import (
    derive_prediction,
    parse_table_reference,
    payload_schema,
)
from m1_quadgraph.response_schema import parse_prediction
from m1_quadgraph.evaluation import validate_answers
from m1_quadgraph.prompts import compact


class ContractChecks(unittest.TestCase):
    def setUp(self):
        self.policy = read_json(PROJECT_ROOT / "config/numeric_policy.json")[
            "validation"
        ]
        self.target = {
            "metric_id": "cash_and_cash_equivalents",
            "canonical_unit": "USD million",
        }
        self.reference = {
            "reference_id": "R1",
            "origin": "structured",
            "evidence_id": "E1",
            "value": 100,
            "unit": "USD million",
            "checks": {k: True for k in ("metric", "unit", "period", "column")},
        }
        self.prompt = {
            "task_type": "numeric",
            "unit": "USD million",
            "target_metric_id": self.target["metric_id"],
            "numeric_references": [self.reference],
            "included_evidence_ids": ["E1"],
            "citation_map": [
                {
                    "evidence_id": "E1",
                    "canonical_type": "attribute",
                    "metric_id": self.target["metric_id"],
                    "unit": "USD million",
                    "value": 100,
                    "verified_target_anchor": True,
                    "has_literal_quotes": True,
                }
            ],
        }
        self.payload = {
            "reference_id": "R1",
            "direction": "up",
            "change_magnitude": 10,
            "unit": "USD million",
            "confidence": 0.7,
            "evidence_ids": ["E1"],
            "rationale": "A cited driver supports growth.",
            "uncertainties": [],
        }

    def test_program_computes_direction_and_magnitude(self):
        up, errors, _ = derive_prediction(self.payload, self.prompt, self.policy)
        self.assertEqual((up["answer"], errors), (110, []))
        down, errors, _ = derive_prediction(
            {**self.payload, "direction": "down", "change_magnitude": 100},
            self.prompt,
            self.policy,
        )
        self.assertEqual((down["answer"], errors), (0, []))

    def test_zero_change_and_invalid_reference_cannot_supply_an_answer(self):
        for change in [{"change_magnitude": 0}, {"reference_id": "R999"}]:
            output, errors, _ = derive_prediction(
                {**self.payload, **change}, self.prompt, self.policy
            )
            self.assertIsNone(output)
            self.assertTrue(errors)

    def test_schema_disallows_flat_or_independent_answer(self):
        schema = payload_schema(
            "numeric",
            ["E1"],
            self.target,
            "USD million",
            read_json(PROJECT_ROOT / "config/numeric_policy.json")["prompt"],
            [self.reference],
        )["format"]["schema"]
        for invalid in [
            {**self.payload, "direction": "flat"},
            {**self.payload, "answer": 999},
        ]:
            self.assertEqual(
                parse_prediction(compact(invalid), schema)[1], "INVALID_SCHEMA"
            )

    def test_dated_table_scale_and_column_are_bound(self):
        table = "CONSOLIDATED BALANCE SHEETS\n(in billions)\nAs of December 31, 2024\nMarch 31, 2025\nCash and cash equivalents $ 12.0 $ 12.345\n"
        rows = parse_table_reference(
            table, self.target, "DOC:ACME:FY2025Q1:10Q", "2025-04-25"
        )
        self.assertEqual(rows[0]["value"], 12345)
        self.assertEqual(rows[0]["selected_column"], 1)
        self.assertEqual(
            parse_table_reference(
                table.replace("(in billions)", ""),
                self.target,
                "DOC:ACME:FY2025Q1:10Q",
                "2025-04-25",
            ),
            [],
        )
        self.assertEqual(
            parse_table_reference(
                table, self.target, "DOC:ACME:FY2025Q1:10Q", "2025-01-01"
            ),
            [],
        )

    def test_missing_timestamp_is_not_assumed_safe(self):
        with self.assertRaises(ValueError):
            is_available_by(None, "2025-04-25")
        self.assertFalse(is_available_by("2025-04-26", "2025-04-25"))

    def test_sample_ids_are_scoped_by_company_and_quarter(self):
        self.assertEqual(
            make_sample_id("A", "Q1", "Some question?"),
            make_sample_id("A", "Q1", " some  QUESTION? "),
        )
        self.assertNotEqual(
            make_sample_id("A", "Q1", "Q?"), make_sample_id("B", "Q1", "Q?")
        )

    def test_invalid_or_duplicate_answers_block_scoring(self):
        good = {
            "sample_id": "a",
            "parse_status": "OK",
            "task_type": "numeric",
            "answer": 100,
        }
        validate_answers([good], 1)
        for rows, n in [
            ([good, good], 2),
            ([{**good, "answer": None}], 1),
            ([{**good, "parse_status": "INVALID_SCHEMA"}], 1),
        ]:
            with self.assertRaises(ValueError):
                validate_answers(rows, n)
