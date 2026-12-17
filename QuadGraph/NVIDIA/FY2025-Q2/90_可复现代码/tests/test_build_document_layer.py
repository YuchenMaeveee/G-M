from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "90_可复现代码" / "scripts" / "build_document_layer.py"
SPEC = importlib.util.spec_from_file_location("build_document_layer", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class BuildDocumentLayerTests(unittest.TestCase):
    def test_split_offsets_preserve_source_text(self) -> None:
        text = "First sentence. " * 40 + "\n\n" + "Second paragraph. " * 40
        chunks = MODULE.split_text_offsets(
            text,
            target_chars=220,
            max_chars=300,
            overlap_chars=30,
            minimum_chars=20,
        )
        self.assertGreater(len(chunks), 2)
        for start, end, chunk in chunks:
            self.assertEqual(text[start:end], chunk)
            self.assertLessEqual(len(chunk), 300)

    def test_parse_executive_speaker(self) -> None:
        text = "Jensen Huang President & CEO Executives Thank you for joining."
        speaker, role, group, body = MODULE.parse_speaker_turn(text)
        self.assertEqual(speaker, "Jensen Huang")
        self.assertEqual(role, "President & CEO")
        self.assertEqual(group, "Executives")
        self.assertEqual(body, "Thank you for joining.")

    def test_parse_operator(self) -> None:
        speaker, role, group, body = MODULE.parse_speaker_turn(
            "Operator\nWe will take our next question."
        )
        self.assertEqual(speaker, "Operator")
        self.assertEqual(role, "Conference call operator")
        self.assertEqual(group, "Operator")
        self.assertEqual(body, "We will take our next question.")

    def test_sec_section_mapping(self) -> None:
        self.assertEqual(
            MODULE.sec_section(3, ""), "Part I Item 1 Financial statements"
        )
        self.assertEqual(
            MODULE.sec_section(48, ""), "Part II Item 1 Legal proceedings"
        )
        self.assertEqual(MODULE.sec_section(67, ""), "Signature")


if __name__ == "__main__":
    unittest.main()
