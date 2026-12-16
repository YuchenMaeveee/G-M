from __future__ import annotations

import csv
import hashlib
import json
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGE6 = PROJECT_ROOT / "09_最终验收与交付"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class Stage6DeliveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.report = json.loads((STAGE6 / "final_acceptance_report.json").read_text(encoding="utf-8"))
        cls.checks = read_csv(STAGE6 / "final_quality_checks.csv")
        cls.paths = read_csv(STAGE6 / "representative_evidence_paths.csv")

    def test_acceptance_report_verified(self) -> None:
        self.assertEqual(self.report["verification_status"], "VERIFIED")

    def test_all_quality_checks_pass(self) -> None:
        self.assertEqual(len(self.checks), 25)
        self.assertTrue(all(row["passed"] == "1" for row in self.checks))

    def test_final_counts(self) -> None:
        counts = self.report["counts"]
        self.assertEqual(counts["unified_nodes"], 418)
        self.assertEqual(counts["unified_edges"], 2361)
        self.assertEqual(counts["evidence_spans"], 363)

    def test_all_evidence_offsets_passed(self) -> None:
        self.assertEqual(self.report["evidence_audit"]["errors"], 0)
        self.assertEqual(self.report["evidence_audit"]["total"], 363)

    def test_representative_paths_exist(self) -> None:
        self.assertEqual(len(self.paths), 4)
        self.assertTrue(all(row["path_verified"] == "1" for row in self.paths))
        self.assertGreaterEqual(sum(row["all_four_layers_present"] == "1" for row in self.paths), 2)

    def test_dashboard_and_figures_exist(self) -> None:
        self.assertGreater((STAGE6 / "final_dashboard.html").stat().st_size, 1000)
        for name in (
            "01_four_layer_counts.png",
            "02_community_document_counts.png",
            "03_retrieval_benchmark.png",
            "04_representative_evidence_paths.png",
            "05_financial_four_layer_local_subgraph.png",
            "06_real_multidocument_quadgraph.png",
        ):
            self.assertGreater((STAGE6 / "figures" / name).stat().st_size, 10_000)

    def test_final_report_states_scope_boundary(self) -> None:
        text = (STAGE6 / "FINAL_COMPLETION_REPORT.md").read_text(encoding="utf-8")
        self.assertIn("未训练GFM", text)
        self.assertIn("单公司、单季度", text)
        self.assertIn("52条财务期内新闻", text)

    def test_release_manifest_hashes_match(self) -> None:
        manifest = json.loads((STAGE6 / "release_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["verification_status"], "VERIFIED")
        for record in manifest["files"]:
            path = PROJECT_ROOT / record["relative_path"]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), record["sha256"])


if __name__ == "__main__":
    unittest.main()
