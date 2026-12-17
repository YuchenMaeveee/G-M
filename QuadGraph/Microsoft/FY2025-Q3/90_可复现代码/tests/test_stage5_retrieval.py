from __future__ import annotations
import csv,json,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];S=ROOT/"90_可复现代码"/"scripts";sys.path.insert(0,str(S))
from quadgraph_retrieval import QuadGraphSearch,parse_time
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(c):c.o=ROOT/"08_检索与图数据库接口";c.q=json.loads((c.o/"stage5_quality_report.json").read_text(encoding="utf-8"));c.n=rows(c.o/"node_search_index.csv");c.e=rows(c.o/"edge_query_index.csv");c.engine=QuadGraphSearch(ROOT)
    def test_01_verified(self):self.assertEqual(self.q["verification_status"],"VERIFIED");self.assertTrue(all(self.q["checks"].values()))
    def test_02_counts(self):self.assertEqual((len(self.n),len(self.e)),(398,1647))
    def test_03_temporal(self):
        n,e,m=self.engine.historical_view("2025-03-15T23:59:59Z","flag");cut=parse_time("2025-03-15T23:59:59Z");self.assertFalse(m["community_nodes_enabled"]);self.assertTrue(all(parse_time(x["effective_available_time"])<=cut for x in n+e))
    def test_04_query(self):
        r=self.engine.search("What Azure revenue growth guidance did Microsoft give for FY2025 Q3?");ids={x["node_id"] for x in r["context_nodes"]};a=rows(ROOT/"06_属性层"/"attribute_nodes.csv");target=next(x["attribute_id"] for x in a if x["metric_id"]=="METRIC:AZURE_REVENUE_GROWTH_GUIDANCE");self.assertIn(target,ids)
    def test_05_benchmark(self):self.assertTrue(all(x["passed"]=="1" for x in rows(self.o/"benchmark_summary.csv")))
if __name__=="__main__":unittest.main(verbosity=2)
