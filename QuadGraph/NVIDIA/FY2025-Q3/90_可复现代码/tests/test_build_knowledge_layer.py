import csv
import json
import unittest
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGE1 = PROJECT_ROOT / "04_统一文档层"
STAGE2 = PROJECT_ROOT / "05_知识图谱层"


def read_csv(name):
    with (STAGE2 / name).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class KnowledgeLayerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = read_jsonl(STAGE1 / "document_nodes.jsonl")
        cls.units = read_jsonl(STAGE1 / "extraction_units.jsonl")
        cls.entities = read_csv("entity_nodes.csv")
        cls.events = read_csv("event_nodes.csv")
        cls.edges = read_csv("knowledge_edges.csv")
        cls.evidence = read_csv("evidence_spans.csv")
        cls.review = read_csv("review_queue.csv")
        cls.entity_mentions = read_jsonl(STAGE2 / "entity_mentions.jsonl")
        cls.event_mentions = read_jsonl(STAGE2 / "event_mentions.jsonl")
        cls.report = json.loads((STAGE2 / "stage2_quality_report.json").read_text(encoding="utf-8"))

    def test_expected_inputs_and_quality_report_pass(self):
        self.assertEqual(len(self.docs), 52)
        self.assertEqual(len(self.units), 255)
        self.assertEqual(self.report["status"], "PASS")
        self.assertTrue(all(self.report["checks"].values()))

    def test_identifiers_are_unique_and_edges_are_not_orphaned(self):
        for rows, key in (
            (self.entities, "entity_id"),
            (self.events, "event_id"),
            (self.edges, "edge_id"),
            (self.evidence, "evidence_id"),
        ):
            ids = [row[key] for row in rows]
            self.assertEqual(len(ids), len(set(ids)))
        node_ids = {row["node_id"] for row in self.docs}
        node_ids |= {row["entity_id"] for row in self.entities}
        node_ids |= {row["event_id"] for row in self.events}
        for edge in self.edges:
            self.assertIn(edge["source_id"], node_ids)
            self.assertIn(edge["target_id"], node_ids)

    def test_evidence_and_entity_offsets_are_exact(self):
        docs = {row["node_id"]: row for row in self.docs}
        units = {row["unit_id"]: row for row in self.units}
        for row in self.evidence:
            unit = units[row["unit_id"]]
            doc = docs[row["source_document_id"]]
            us, ue = int(row["unit_char_start"]), int(row["unit_char_end"])
            ds, de = int(row["document_char_start"]), int(row["document_char_end"])
            self.assertEqual(unit["content"][us:ue], row["evidence_text"])
            self.assertEqual(doc["content"][ds:de], row["evidence_text"])
        for row in self.entity_mentions:
            unit = units[row["unit_id"]]
            doc = docs[row["source_document_id"]]
            self.assertEqual(
                unit["content"][row["unit_char_start"]:row["unit_char_end"]],
                row["mention_text"],
            )
            self.assertEqual(
                doc["content"][row["document_char_start"]:row["document_char_end"]],
                row["mention_text"],
            )

    def test_every_event_has_evidence_and_company_relation(self):
        evidence_subjects = {row["subject_node_id"] for row in self.evidence}
        company_events = {
            row["source_id"]
            for row in self.edges
            if row["target_id"] == "COMPANY:NVDA" and row["relation_type"] == "INVOLVES_COMPANY"
        }
        for event in self.events:
            self.assertIn(event["event_id"], evidence_subjects)
            self.assertIn(event["event_id"], company_events)

    def test_chunks_and_legacy_candidates_are_not_nodes_or_edges(self):
        knowledge_ids = {row["entity_id"] for row in self.entities} | {row["event_id"] for row in self.events}
        self.assertFalse(any(node_id.startswith("UNIT:") for node_id in knowledge_ids))
        self.assertFalse(any(row["edge_id"].startswith("EDGECAND:") for row in self.edges))
        self.assertEqual(self.report["counts"]["legacy_candidate_rows_directly_promoted"], 0)

    def test_review_queue_exactly_matches_candidate_events(self):
        candidate_ids = {row["event_id"] for row in self.events if row["status"] == "CANDIDATE_REVIEW"}
        review_ids = {row["event_id"] for row in self.review}
        self.assertEqual(candidate_ids, review_ids)

    def test_expected_high_value_event_clusters_exist(self):
        def matches(event_type, label_fragment, min_sources):
            return any(
                row["event_type"] == event_type
                and label_fragment.casefold() in row["canonical_label"].casefold()
                and int(row["source_count"]) >= min_sources
                for row in self.events
            )

        self.assertTrue(matches("FINANCIAL_RESULTS", "FY2025 Q3", 2))
        self.assertTrue(matches("INVESTMENT_OR_CAPEX", "investment", 1))
        self.assertTrue(matches("REGULATORY_ACTION", "regulatory", 1))

    def test_distinct_counterparty_events_remain_separate(self):
        partners_by_event = defaultdict(set)
        company_names = {
            row["entity_id"]: row["canonical_name"]
            for row in self.entities
            if row["node_type"] in {"Company", "Organization"}
        }
        for edge in self.edges:
            if edge["relation_type"] == "INVOLVES_COMPANY" and edge["target_id"] in company_names:
                partners_by_event[edge["source_id"]].add(company_names[edge["target_id"]])
        event_ids = {row["event_id"] for row in self.events if row["event_type"] == "PARTNERSHIP_OR_INTEGRATION"}
        openai_events = {event_id for event_id in event_ids if "OpenAI" in partners_by_event[event_id]}
        constellation_events = {event_id for event_id in event_ids if "Constellation Energy" in partners_by_event[event_id]}
        if openai_events and constellation_events:
            self.assertTrue(openai_events.isdisjoint(constellation_events))


if __name__ == "__main__":
    unittest.main()
