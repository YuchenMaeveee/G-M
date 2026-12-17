#!/usr/bin/env python3
from __future__ import annotations
import csv,hashlib,json,subprocess,sys,unittest
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/"07_社区层与四层整合"; SCRIPT=ROOT/"90_可复现代码"/"scripts"/"build_community_layer.py"; CONFIG=ROOT/"00_配置与说明"/"community_layer_config.json"
def rows(n):
    with (OUT/n).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(c):c.c=rows("community_nodes.csv");c.a=rows("document_community_assignments.csv");c.n=rows("unified_node_registry.csv");c.e=rows("unified_edge_registry.csv");c.m=rows("community_member_edges.csv");c.p=rows("community_evidence_links.csv")
    def test_01_report(self):
        r=json.loads((OUT/"stage4_quality_report.json").read_text(encoding="utf-8"));self.assertEqual(r["verification_status"],"VERIFIED");self.assertTrue(all(r["checks"].values()))
    def test_02_four_layers(self):self.assertEqual(set(x["layer"] for x in self.n),{"COMMUNITY","DOCUMENT","KNOWLEDGE","ATTRIBUTE"})
    def test_03_documents_once(self):self.assertEqual(len(self.a),52);self.assertEqual(len({x["document_id"] for x in self.a}),52)
    def test_04_endpoints(self):
        ids={x["node_id"]:x["layer"] for x in self.n};self.assertTrue(all(x["source_id"] in ids and x["target_id"] in ids for x in self.e));self.assertTrue(all(x["source_layer"]==ids[x["source_id"]] and x["target_layer"]==ids[x["target_id"]] for x in self.e))
    def test_05_primary_together(self):
        d={x["document_id"]:x["community_id"] for x in self.a};self.assertEqual(d["DOC:NVDA:FY2025Q3:10Q"],d["DOC:NVDA:FY2025Q3:ECC"])
    def test_06_provenance(self):
        pairs={(x["community_id"],x["member_node_id"]) for x in self.p};self.assertTrue(all((x["source_id"],x["target_id"]) in pairs for x in self.m))
    def test_07_reproducible(self):
        names=["community_nodes.csv","community_document_edges.csv","community_member_edges.csv","community_relation_edges.csv","community_evidence_links.csv","document_similarity_edges.csv","document_community_assignments.csv","community_feature_summary.csv","unified_node_registry.csv","unified_edge_registry.csv","community_summaries.jsonl","feature_catalog.jsonl"]
        before={n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in names};subprocess.run([sys.executable,str(SCRIPT),"--project-root",str(ROOT),"--config",str(CONFIG)],check=True,stdout=subprocess.DEVNULL);self.assertEqual(before,{n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in names})
if __name__=="__main__":unittest.main(verbosity=2)
