#!/usr/bin/env python3
"""Regression tests for the Apple FY2025 Q3 Attribute Layer."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "06_属性层"
SCRIPT = ROOT / "90_可复现代码" / "scripts" / "build_attribute_layer.py"
CONFIG = ROOT / "00_配置与说明" / "attribute_layer_config.json"


def rows(name: str) -> list[dict[str, str]]:
    with (OUT / name).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def jsonl_map(path: Path, key: str) -> dict[str, dict]:
    result = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                result[item[key]] = item
    return result


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class AttributeLayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nodes = rows("attribute_nodes.csv")
        cls.edges = rows("attribute_edges.csv")
        cls.evidence = rows("attribute_evidence_spans.csv")
        cls.metrics = rows("metric_dictionary.csv")
        cls.reconciliations = rows("reconciliation_report.csv")
        cls.units = jsonl_map(ROOT / "04_统一文档层" / "extraction_units.jsonl", "unit_id")

    def find_node(self, metric_id: str, period_key: str, scope_key: str = "COMPANY:AAPL") -> dict[str, str]:
        matches = [row for row in self.nodes if row["metric_id"] == metric_id and row["period_key"] == period_key and row["scope_key"] == scope_key]
        self.assertEqual(len(matches), 1, (metric_id, period_key, scope_key))
        return matches[0]

    def test_01_quality_report_is_verified(self) -> None:
        report = json.loads((OUT / "stage3_quality_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["verification_status"], "VERIFIED")
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual(report["counts"]["attribute_nodes"], 234)
        self.assertEqual(report["counts"]["news_sourced_formal_attributes"], 0)

    def test_02_known_actual_values(self) -> None:
        self.assertEqual(self.find_node("METRIC:TOTAL_NET_SALES", "FY2025_Q3")["value_numeric"], "94036")
        self.assertEqual(self.find_node("METRIC:NET_INCOME", "FY2025_Q3")["value_numeric"], "23434")
        self.assertEqual(self.find_node("METRIC:DILUTED_EPS", "FY2025_Q3")["value_numeric"], "1.57")
        self.assertEqual(self.find_node("METRIC:OPERATING_CASH_FLOW", "FY2025_YTD_Q3")["value_numeric"], "81754")
        self.assertEqual(self.find_node("METRIC:TOTAL_ASSETS", "2025-06-28_INSTANT")["value_numeric"], "331495")

    def test_03_product_and_geography_values(self) -> None:
        self.assertEqual(self.find_node("METRIC:PRODUCT_CATEGORY_NET_SALES", "FY2025_Q3", "PRODUCT:IPHONE")["value_numeric"], "44582")
        self.assertEqual(self.find_node("METRIC:GEOGRAPHIC_NET_SALES", "FY2025_Q3", "GEO:GREATER_CHINA")["value_numeric"], "15369")
        self.assertEqual(self.find_node("METRIC:GROSS_MARGIN_PERCENTAGE", "FY2025_Q3", "SEGMENT:SERVICES")["value_numeric"], "75.6")

    def test_04_guidance_is_separate_and_explicit(self) -> None:
        gross_margin = self.find_node("METRIC:GROSS_MARGIN_GUIDANCE", "FY2025_Q4_GUIDANCE")
        self.assertEqual((gross_margin["value_low"], gross_margin["value_high"]), ("46", "47"))
        self.assertEqual(gross_margin["scenario"], "MANAGEMENT_GUIDANCE")
        revenue = self.find_node("METRIC:REVENUE_GROWTH_GUIDANCE", "FY2025_Q4_GUIDANCE")
        self.assertEqual(revenue["unit"], "QUALITATIVE")
        self.assertEqual(revenue["value_text"], "mid- to high single digits year-over-year")

    def test_05_no_news_or_legacy_189_features(self) -> None:
        self.assertFalse(any(row["source_document_type"] == "NEWS" for row in self.evidence))
        self.assertFalse(any("189" in row["metric_id"] or "189" in row["metric_name"] for row in self.nodes))

    def test_06_evidence_offsets_are_exact(self) -> None:
        for evidence in self.evidence:
            content = self.units[evidence["source_unit_id"]]["content"]
            start = int(evidence["unit_char_start"])
            end = int(evidence["unit_char_end"])
            self.assertEqual(content[start:end], evidence["evidence_text"], evidence["evidence_id"])

    def test_07_graph_edges_have_valid_endpoints(self) -> None:
        node_ids = {row["attribute_id"] for row in self.nodes}
        entity_ids = {row["entity_id"] for row in rows("../05_知识图谱层/entity_nodes.csv")}
        event_ids = {row["event_id"] for row in rows("../05_知识图谱层/event_nodes.csv")}
        document_ids = set(jsonl_map(ROOT / "04_统一文档层" / "document_nodes.jsonl", "node_id"))
        graph_ids = node_ids | entity_ids | event_ids | document_ids
        self.assertTrue(all(edge["source_id"] in graph_ids and edge["target_id"] in graph_ids for edge in self.edges))
        company_targets = {edge["target_id"] for edge in self.edges if edge["source_id"] == "COMPANY:AAPL" and edge["relation_type"] == "HAS_ATTRIBUTE"}
        self.assertEqual(company_targets, node_ids)

    def test_08_cross_source_reconciliation_preserves_precise_10q_value(self) -> None:
        revenue = self.find_node("METRIC:TOTAL_NET_SALES", "FY2025_Q3")
        self.assertEqual(revenue["status"], "AUTO_VERIFIED_CROSS_SOURCE")
        self.assertEqual(revenue["primary_source_document_id"], "DOC:AAPL:FY2025Q3:10Q")
        row = next(item for item in self.reconciliations if item["attribute_id"] == revenue["attribute_id"])
        self.assertEqual((row["primary_value"], row["secondary_value"], row["verdict"]), ("94036", "94000", "MATCH"))
        self.assertEqual(row["allowed_tolerance"], "500")

    def test_09_every_node_has_metric_and_evidence(self) -> None:
        metric_ids = {row["metric_id"] for row in self.metrics}
        evidenced = {row["attribute_id"] for row in self.evidence}
        self.assertTrue(all(row["metric_id"] in metric_ids for row in self.nodes))
        self.assertEqual(evidenced, {row["attribute_id"] for row in self.nodes})

    def test_10_core_outputs_are_reproducible(self) -> None:
        core = [
            OUT / "attribute_nodes.csv",
            OUT / "attribute_edges.csv",
            OUT / "attribute_evidence_spans.csv",
            OUT / "metric_dictionary.csv",
            OUT / "reconciliation_report.csv",
            OUT / "attribute_assertions.jsonl",
        ]
        before = {path.name: file_hash(path) for path in core}
        subprocess.run(
            [sys.executable, str(SCRIPT), "--project-root", str(ROOT), "--config", str(CONFIG)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        after = {path.name: file_hash(path) for path in core}
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main(verbosity=2)
