from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def test_all_stage_reports_verified():
    reports = [
        ("04_统一文档层/stage1_quality_report.json", "status"),
        ("05_知识图谱层/stage2_quality_report.json", "status"),
        ("06_属性层/stage3_quality_report.json", "verification_status"),
        ("07_社区层与四层整合/stage4_quality_report.json", "verification_status"),
        ("08_检索与图数据库接口/stage5_quality_report.json", "verification_status"),
        ("09_最终验收与交付/final_acceptance_report.json", "verification_status"),
    ]
    for relative, key in reports:
        assert read_json(ROOT / relative)[key] in {"PASS", "VERIFIED"}


def test_exactly_four_layers_and_no_orphan_edges():
    nodes = read_csv(ROOT / "07_社区层与四层整合/unified_node_registry.csv")
    edges = read_csv(ROOT / "07_社区层与四层整合/unified_edge_registry.csv")
    node_ids = {row["node_id"] for row in nodes}
    assert {row["layer"] for row in nodes} == {"COMMUNITY", "DOCUMENT", "KNOWLEDGE", "ATTRIBUTE"}
    assert all(row["source_id"] in node_ids and row["target_id"] in node_ids for row in edges)


def test_chunks_are_not_graph_nodes():
    nodes = read_csv(ROOT / "07_社区层与四层整合/unified_node_registry.csv")
    assert all(not row["node_id"].startswith("UNIT:") for row in nodes)


def test_news_temporal_training_policy():
    docs = [json.loads(line) for line in (ROOT / "01_最终新闻节点").glob("*.jsonl").__next__().open(encoding="utf-8") if line.strip()]
    assert all(bool(row["eligible_for_quarter_training"]) == (row["temporal_role"] == "IN_FISCAL_QUARTER") for row in docs)


def test_attribute_evidence_offsets():
    units = {row["unit_id"]: row for row in [json.loads(line) for line in (ROOT / "04_统一文档层/extraction_units.jsonl").open(encoding="utf-8") if line.strip()]}
    evidence = read_csv(ROOT / "06_属性层/attribute_evidence_spans.csv")
    for row in evidence:
        text = units[row["source_unit_id"]]["content"]
        assert text[int(row["unit_char_start"]):int(row["unit_char_end"])] == row["evidence_text"]


def test_retrieval_and_final_acceptance():
    benchmark = read_csv(ROOT / "08_检索与图数据库接口/benchmark_summary.csv")
    checks = read_csv(ROOT / "09_最终验收与交付/final_quality_checks.csv")
    assert len(benchmark) == 16 and all(row["passed"] == "1" for row in benchmark)
    assert len(checks) == 25 and all(row["passed"] == "1" for row in checks)
