#!/usr/bin/env python3
from __future__ import annotations
import csv, hashlib, json, subprocess, sys, unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/"06_属性层"; SCRIPT=ROOT/"90_可复现代码"/"scripts"/"build_attribute_layer.py"; CONFIG=ROOT/"00_配置与说明"/"attribute_layer_config.json"
def rows(name):
    with (OUT/name).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def jsonl(path,key):
    with path.open(encoding="utf-8") as f:return {x[key]:x for x in (json.loads(line) for line in f if line.strip())}
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n=rows("attribute_nodes.csv"); cls.e=rows("attribute_edges.csv"); cls.v=rows("attribute_evidence_spans.csv"); cls.u=jsonl(ROOT/"04_统一文档层"/"extraction_units.jsonl","unit_id")
    def find(self,m,p,scope="COMPANY:MSFT"):
        x=[r for r in self.n if r["metric_id"]==m and r["period_key"]==p and r["scope_key"]==scope]; self.assertEqual(len(x),1); return x[0]
    def test_01_report(self):
        r=json.loads((OUT/"stage3_quality_report.json").read_text(encoding="utf-8")); self.assertEqual(r["verification_status"],"VERIFIED"); self.assertTrue(all(r["checks"].values()))
    def test_02_known_values(self):
        self.assertEqual(self.find("METRIC:TOTAL_REVENUE","FY2025_Q2")["value_numeric"],"69632"); self.assertEqual(self.find("METRIC:NET_INCOME","FY2025_Q2")["value_numeric"],"24108"); self.assertEqual(self.find("METRIC:DILUTED_EPS","FY2025_Q2")["value_numeric"],"3.23"); self.assertEqual(self.find("METRIC:TOTAL_ASSETS","2024-12-31_INSTANT")["value_numeric"],"533898")
    def test_03_guidance(self):
        n=self.find("METRIC:AZURE_REVENUE_GROWTH_GUIDANCE","FY2025_Q3_GUIDANCE","PRODUCT:AZURE"); self.assertEqual((n["value_low"],n["value_high"]),("31","32")); self.assertEqual(n["scenario"],"MANAGEMENT_GUIDANCE")
    def test_04_evidence(self):
        for e in self.v:self.assertEqual(self.u[e["source_unit_id"]]["content"][int(e["unit_char_start"]):int(e["unit_char_end"])],e["evidence_text"])
    def test_05_no_news_and_edges(self):
        self.assertFalse(any(x["source_document_type"]=="NEWS" for x in self.v)); ids={x["attribute_id"] for x in self.n}; self.assertEqual(ids,{x["target_id"] for x in self.e if x["source_id"]=="COMPANY:MSFT" and x["relation_type"]=="HAS_ATTRIBUTE"})
    def test_06_reproducible(self):
        fs=[OUT/x for x in ["attribute_nodes.csv","attribute_edges.csv","attribute_evidence_spans.csv","metric_dictionary.csv","reconciliation_report.csv","attribute_assertions.jsonl"]]; before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in fs}; subprocess.run([sys.executable,str(SCRIPT),"--project-root",str(ROOT),"--config",str(CONFIG)],check=True,stdout=subprocess.DEVNULL); self.assertEqual(before,{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in fs})
if __name__=="__main__":unittest.main(verbosity=2)
