"""Exercise the actual bundled inputs while blocking label reads and network access."""

import copy
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m1_quadgraph.common import PROJECT_ROOT, load_config
from m1_quadgraph.environment import check_environment
from m1_quadgraph.validation import validate_inputs
from m1_quadgraph.indexing import prepare_indexes
from m1_quadgraph.retrieval import run_retrieval


class OfflinePipelineChecks(unittest.TestCase):
    def test_bundled_inputs_reach_retrieval_without_labels_or_network(self):
        cfg = copy.deepcopy(load_config("config.yaml"))
        original_open = Path.open
        original_cwd = Path.cwd()
        import os

        def guarded_open(path, *args, **kwargs):
            normalized = str(path).replace("\\", "/").lower()
            if "/evaluation/" in normalized:
                raise AssertionError(
                    "Evaluation labels must not be read before stage 06"
                )
            if (
                "m0quadgraph" in normalized
                or "code_layout/original_project" in normalized
            ):
                raise AssertionError(
                    "Standalone pipeline must not read a different project"
                )
            return original_open(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            cfg["project"]["output_root"] = directory
            try:
                os.chdir(PROJECT_ROOT)
                with patch.object(Path, "open", guarded_open), patch.object(
                    socket,
                    "create_connection",
                    side_effect=AssertionError("Network forbidden"),
                ), patch.object(
                    socket.socket,
                    "connect",
                    side_effect=AssertionError("Network forbidden"),
                ):
                    self.assertEqual(check_environment(cfg)["status"], "PASS")
                    self.assertEqual(validate_inputs(cfg)["collections_passed"], 40)
                    self.assertEqual(prepare_indexes(cfg)["collections_prepared"], 40)
                    result = run_retrieval(cfg, limit=1, workers=1)
                    self.assertEqual(result["completed"], 1)
                    self.assertEqual(result["api_calls"], 0)
            finally:
                os.chdir(original_cwd)


if __name__ == "__main__":
    unittest.main()
