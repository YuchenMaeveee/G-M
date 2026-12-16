"""Offline response fixtures exercise resuming, accounting and non-mutating checks."""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m1_quadgraph.prediction import _response_record, _run_lock, run_answers, usage_dict
from m1_quadgraph.common import (
    PROJECT_ROOT,
    load_config,
    read_json,
    read_jsonl,
    sha256_file,
)
from m1_quadgraph.response_schema import parse_prediction
from m1_quadgraph import numeric, events


class AnswerChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "outputs/Baselines/M1QuadGraph"
        (self.root / "00_config").mkdir(parents=True)
        self.cfg = copy.deepcopy(load_config(PROJECT_ROOT / "config.yaml"))
        self.cfg["project"]["output_root"] = str(self.root)
        self.policy = {
            **read_json(PROJECT_ROOT / "config/answer_policy.json"),
            "numeric": read_json(PROJECT_ROOT / "config/numeric_policy.json")[
                "validation"
            ],
        }
        self.prompt_policy = read_json(PROJECT_ROOT / "config/prompt_policy.json")
        self.prompts = [
            self.prompt("n1"),
            self.prompt("n2"),
            self.prompt("e1", "event"),
        ]
        self.prepared = {
            "root": self.root,
            "prompts": self.prompts,
            "policy": self.policy,
            "signature": "fixture-run",
            "prompt_signature": "fixture-prompts",
            "sources": {},
        }
        self.client = MagicMock()
        self.key_patch = patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test-key"})
        self.key_patch.start()
        self.addCleanup(self.key_patch.stop)

    def prompt(self, sid, task="numeric"):
        target = {"metric_id": "cash_and_cash_equivalents"}
        references = [
            {
                "reference_id": "R1",
                "origin": "structured",
                "evidence_id": "E1",
                "value": 100,
                "unit": "USD million",
                "checks": {k: True for k in ("metric", "unit", "period", "column")},
            }
        ]
        citations = [
            {
                "evidence_id": "E1",
                "canonical_type": "attribute",
                "metric_id": target["metric_id"],
                "unit": "USD million",
                "value": 100,
                "verified_target_anchor": True,
                "has_literal_quotes": True,
            }
        ]
        schema = (
            numeric.payload_schema(
                task,
                ["E1"],
                target,
                "USD million",
                read_json(PROJECT_ROOT / "config/numeric_policy.json")["prompt"],
                references,
            )
            if task == "numeric"
            else events.response_text_config(
                task, ["E1"], target, "USD million", self.prompt_policy
            )
        )
        return {
            "sample_id": sid,
            "company": "Acme",
            "source_quarter": "FY2025_Q1",
            "question_id": sid,
            "question": (
                "Future value?" if task == "numeric" else "Will the device launch?"
            ),
            "category": "numeric" if task == "numeric" else "boolean",
            "task_type": task,
            "answer_format": "number" if task == "numeric" else "boolean",
            "unit": "USD million",
            "information_cutoff": "2025-04-25",
            "prompt_version": "m1_final" if task == "numeric" else "m1_final",
            "messages": [
                {"role": "system", "content": "Forecast from supplied evidence only."},
                {
                    "role": "user",
                    "content": "Offline fixture. Do not send to a real API.",
                },
            ],
            "response_text_config": schema,
            "citation_map": citations,
            "included_evidence_ids": ["E1"],
            **(
                {
                    "numeric_references": references,
                    "target_metric_id": target["metric_id"],
                }
                if task == "numeric"
                else {}
            ),
        }

    def prediction(self, task="numeric"):
        if task == "event":
            return {
                "answer": True,
                "probability_true": 0.8,
                "confidence": 0.8,
                "evidence_ids": ["E1"],
                "rationale": "A relevant preparation is observed.",
                "diagnostics": {
                    "current_stage": "planned",
                    "next_stage": "launch",
                    "support_evidence_ids": ["E1"],
                    "counter_evidence_ids": [],
                    "uncertainties": ["Execution is not guaranteed."],
                },
            }
        return {
            "reference_id": "R1",
            "direction": "up",
            "change_magnitude": 10,
            "unit": "USD million",
            "confidence": 0.6,
            "evidence_ids": ["E1"],
            "rationale": "The cited driver supports an increase.",
            "uncertainties": [],
        }

    def response(self, value=None, status="completed", refusal=False):
        text = (
            value
            if isinstance(value, str)
            else json.dumps(value if value is not None else self.prediction())
        )
        raw_usage = {
            "input_tokens": 20,
            "input_tokens_details": {"cached_tokens": 5},
            "output_tokens": 2,
            "total_tokens": 22,
        }
        output = (
            [
                {
                    "type": "message",
                    "content": [{"type": "refusal", "refusal": "Refused"}],
                }
            ]
            if refusal
            else []
        )
        raw = {
            "id": "resp-fixture",
            "status": status,
            "output": output,
            "usage": raw_usage,
            "incomplete_details": (
                {"reason": "max_output_tokens"} if status != "completed" else None
            ),
        }
        return SimpleNamespace(
            id="resp-fixture",
            status=status,
            output_text=text,
            _request_id="request-fixture",
            usage=SimpleNamespace(model_dump=lambda **kwargs: raw_usage),
            model_dump=lambda **kwargs: raw,
        )

    def execute(self, responses=(), **kwargs):
        self.client.responses.create.side_effect = list(responses)
        with patch(
            "m1_quadgraph.prediction._preflight", return_value=self.prepared
        ), patch("openai.OpenAI", return_value=self.client), patch(
            "socket.create_connection",
            side_effect=AssertionError("Real network calls forbidden"),
        ):
            return run_answers(self.cfg, **kwargs)

    def test_cached_tokens_are_subset_of_input_not_extra_tokens(self):
        usage = usage_dict(
            self.response(), self.cfg["answer"]["pricing_per_million_tokens"]
        )
        self.assertEqual(usage["total_tokens"], 22)
        self.assertEqual(usage["cached_input_tokens"], 5)
        self.assertAlmostEqual(
            usage["estimated_cost_usd"], (15 * 0.15 + 5 * 0.075 + 2 * 0.6) / 1e6
        )

    def test_resumes_and_through_finishes_first_n_instead_of_n_more(self):
        first = self.execute([self.response()], limit=1)
        self.assertEqual((first["predictions"], first["usage"]["llm_calls"]), (1, 1))
        second = self.execute([self.response()], through=2)
        self.assertEqual((second["predictions"], second["processed_this_run"]), (2, 1))
        again = self.execute(through=2)
        self.assertEqual(again["processed_this_run"], 0)
        final = self.execute([self.response(self.prediction("event"))])
        self.assertEqual(final["status"], "COMPLETED")
        self.assertEqual(final["usage"]["llm_calls"], 3)
        self.assertEqual(self.client.responses.create.call_count, 3)
        self.assertEqual(final["parse_failures"], 0)
        self.assertEqual(
            len(read_jsonl(self.root / "05_predictions/parsed_predictions.jsonl")), 3
        )

    def test_strict_schema_and_fixed_model_budget_sent_on_every_call(self):
        self.execute([self.response()], limit=1)
        params = self.client.responses.create.call_args.kwargs
        self.assertEqual(params["text"], self.prompts[0]["response_text_config"])
        self.assertEqual(params["input"], self.prompts[0]["messages"])
        self.assertEqual(params["model"], "gpt-4o-mini-2024-07-18")
        self.assertEqual(params["max_output_tokens"], 512)
        self.assertEqual(params["temperature"], 0)
        self.assertFalse(params["store"])
        self.assertEqual(params["tools"], [])

    def test_invalid_output_not_automatically_retried_and_original_is_preserved(self):
        initial = self.execute([self.response('{"answer":')], limit=1)
        path = self.root / "05_predictions/direct_checkpoint.jsonl"
        original_digest = sha256_file(path)
        self.assertEqual(initial["parse_failures"], 1)
        self.assertEqual(initial["retry_calls"], 0)
        repaired = self.execute([self.response()], retry_invalid=True)
        self.assertEqual(repaired["parse_failures"], 0)
        self.assertEqual(repaired["usage"]["llm_calls"], 2)
        self.assertEqual(repaired["usage"]["total_tokens"], 44)
        self.assertEqual(sha256_file(path), original_digest)
        self.assertEqual(self.execute(retry_invalid=True)["processed_this_run"], 0)
        self.assertEqual(
            self.client.responses.create.call_args.kwargs["input"][:-1],
            self.prompts[0]["messages"],
        )

    def test_failed_retry_is_counted_and_retry_limit_is_enforced(self):
        self.execute([self.response("bad")], limit=1)
        result = self.execute([self.response("still bad")], retry_invalid=True)
        self.assertEqual(result["usage"]["llm_calls"], 2)
        self.assertEqual(result["retry_exhausted"], 1)
        self.assertEqual(result["retry_pending"], 0)
        self.assertEqual(self.execute(retry_invalid=True)["processed_this_run"], 0)

    def test_event_inconsistent_probability_does_not_flip_label(self):
        prediction = self.prediction("event")
        prediction["answer"] = False
        result = self.execute(
            [self.response(), self.response(), self.response(prediction)]
        )
        row = read_jsonl(self.root / "05_predictions/parsed_predictions.jsonl")[-1]
        self.assertFalse(row["answer"])
        self.assertEqual(row["probability_true"], 0.8)
        self.assertIn("EVENT_ANSWER_PROBABILITY_DISAGREEMENT", row["validation_flags"])

    def test_api_error_stops_without_marking_question_complete_or_exposing_key(self):
        result = self.execute(
            [RuntimeError("request failed offline-test-key")], limit=1
        )
        self.assertEqual(result["status"], "INTERRUPTED")
        self.assertEqual(result["predictions"], 0)
        self.assertEqual(result["unmetered_api_errors"], 1)
        self.assertNotIn(
            "offline-test-key",
            (self.root / "05_predictions/api_errors.jsonl").read_text(),
        )
        again = self.execute([self.response()], limit=1)
        self.assertEqual(again["predictions"], 1)
        self.assertEqual(again["usage"]["llm_calls"], 1)

    def test_incomplete_and_refusal_preserve_usage_and_are_not_valid_answers(self):
        for status, refusal, expected in (
            ("incomplete", False, "INCOMPLETE_RESPONSE"),
            ("completed", True, "REFUSAL"),
        ):
            with self.subTest(status=status, refusal=refusal):
                record = _response_record(
                    self.response(status=status, refusal=refusal),
                    self.prompts[0],
                    self.prepared,
                    self.cfg,
                    0,
                )
                self.assertEqual(record["parse_status"], expected)
                self.assertIsNone(record["parsed"])
                self.assertEqual(record["usage"]["total_tokens"], 22)

    def test_json_parser_rejects_nonfinite_duplicate_keys_types_and_omitted_citations(
        self,
    ):
        schema = self.prompts[0]["response_text_config"]["format"]["schema"]
        for text in (
            '{"answer":NaN}',
            '{"answer":1,"answer":2}',
            '{"answer":1e999}',
            '{"answer":' + "9" * 400 + "}",
        ):
            self.assertNotEqual(parse_prediction(text, schema)[1], "OK")
        for answer, ids in ((True, ["E1"]), (123, ["E999"])):
            value = self.prediction()
            value.update(answer=answer, evidence_ids=ids)
            self.assertEqual(
                parse_prediction(json.dumps(value), schema)[1], "INVALID_SCHEMA"
            )

    def test_resume_refuses_mixed_run_signatures_before_any_api_call(self):
        self.execute([self.response()], limit=1)
        self.prepared["signature"] = "changed-run"
        with self.assertRaisesRegex(ValueError, "inputs/model/code differ"):
            self.execute(dry_run=True)
        self.assertEqual(self.client.responses.create.call_count, 1)

    def test_dry_run_and_missing_key_do_not_create_predictions_or_call_api(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
            result = self.execute(limit=1, dry_run=True)
            self.assertEqual(result["api_calls"], 0)
            self.assertEqual(result["api_key"], "MISSING")
            with self.assertRaisesRegex(RuntimeError, "API key missing"):
                self.execute(limit=1)
        self.assertFalse((self.root / "05_predictions").exists())
        self.client.responses.create.assert_not_called()

    def test_parallel_runner_lock_is_exclusive_and_released(self):
        directory = self.root / "05_predictions"
        with _run_lock(directory):
            with self.assertRaisesRegex(RuntimeError, "already running"):
                with _run_lock(directory):
                    self.fail("Second lock unexpectedly acquired")
        with _run_lock(directory):
            pass

    def test_interrupt_during_request_records_unknown_usage_and_keeps_resume_possible(
        self,
    ):
        result = self.execute([KeyboardInterrupt()], limit=1)
        self.assertEqual(result["status"], "INTERRUPTED")
        self.assertEqual(result["predictions"], 0)
        self.assertEqual(result["unmetered_api_errors"], 1)
        self.assertEqual(self.execute([self.response()], limit=1)["predictions"], 1)


if __name__ == "__main__":
    unittest.main()
