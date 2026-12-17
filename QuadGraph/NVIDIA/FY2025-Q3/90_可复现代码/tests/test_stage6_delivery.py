from __future__ import annotations
import csv,hashlib,json,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/"09_最终验收与交付"
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(c):c.r=json.loads((OUT/"final_acceptance_report.json").read_text(encoding="utf-8"));c.q=rows(OUT/"final_quality_checks.csv");c.p=rows(OUT/"representative_evidence_paths.csv")
    def test_01_verified(self):self.assertEqual(self.r["verification_status"],"VERIFIED");self.assertTrue(all(x["passed"]=="1" for x in self.q))
    def test_02_counts(self):self.assertEqual((self.r["counts"]["unified_nodes"],self.r["counts"]["unified_edges"]),(384,2119));self.assertEqual(self.r["evidence_audit"]["errors"],0)
    def test_03_paths(self):self.assertEqual(len(self.p),4);self.assertTrue(all(x["path_verified"]=="1" for x in self.p));self.assertGreaterEqual(sum(x["all_four_layers_present"]=="1" for x in self.p),2)
    def test_04_visuals(self):
        for n in ["01_four_layer_counts.png","02_community_document_counts.png","03_retrieval_benchmark.png","04_representative_evidence_paths.png","05_financial_four_layer_local_subgraph.png","06_real_multidocument_quadgraph.png"]:self.assertGreater((OUT/"figures"/n).stat().st_size,10000)
    def test_05_manifest(self):
        m=json.loads((OUT/"release_manifest.json").read_text(encoding="utf-8"));self.assertEqual(m["verification_status"],"VERIFIED");self.assertTrue(all(hashlib.sha256((ROOT/x["relative_path"]).read_bytes()).hexdigest()==x["sha256"] for x in m["files"]))
if __name__=="__main__":unittest.main(verbosity=2)
