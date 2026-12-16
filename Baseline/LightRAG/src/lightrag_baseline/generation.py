from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .common import append_jsonl, read_jsonl, write_json, write_jsonl
from .provider import answer_completion, configure_provider, reset_usage, usage_snapshot


SYSTEM_PROMPT = """You are performing a historical financial forecasting experiment.
Use only the LightRAG context supplied by the user. Do not use later information, external tools, web search, or claim that a future outcome is already known. Provide the best forecast even when evidence is indirect. Return one valid JSON object and no other text."""

ANSWER_NUMBER_RE = re.compile(
    r'("answer"\s*:\s*)'
    r'(-?\d(?:[\d_]*\d)?(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?)'
)


def _schema(answer_format: str) -> tuple[str, dict[str, Any]]:
    common = {
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "evidence_ids": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 5,
        },
        "rationale": {"type": "string"},
    }
    if answer_format.lower() == "number":
        properties = {
            "answer": {"type": "number"},
            "unit": {"type": "string"},
            **common,
        }
        required = ["answer", "unit", "confidence", "evidence_ids", "rationale"]
        name = "financial_forecast_numeric"
    else:
        properties = {
            "answer": {"type": "boolean"},
            "probability_true": {"type": "number", "minimum": 0, "maximum": 1},
            **common,
        }
        required = [
            "answer",
            "probability_true",
            "confidence",
            "evidence_ids",
            "rationale",
        ]
        name = "financial_forecast_boolean"
    return name, {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def _prompt(row: dict[str, Any], graph_as_of: str) -> list[dict[str, Any]]:
    shape = (
        '{"answer": number, "unit": string, "confidence": number, '
        '"evidence_ids": [string], "rationale": string}'
        if str(row["answer_format"]).lower() == "number"
        else '{"answer": true_or_false, "probability_true": number, '
        '"confidence": number, "evidence_ids": [string], "rationale": string}'
    )
    user = f"""Company: {row['company']}
Source quarter: {row['source_quarter']}
Information cutoff: {graph_as_of}
Target quarter: {row.get('answer_source_quarter')}

Question: {row['question']}
Required unit: {row.get('unit') or 'not applicable'}
Answer format: {row['answer_format']}

LightRAG hybrid context:
{row.get('context') or '[NO RETRIEVED CONTEXT]'}

Return exactly this JSON shape:
{shape}
"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def parse_json(text: str) -> tuple[dict[str, Any] | None, str, dict[str, str] | None]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I)
    candidate = cleaned
    try:
        value = json.loads(candidate)
        return (value, "OK", None) if isinstance(value, dict) else (None, "INVALID_JSON", None)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return None, "INVALID_JSON", None
        candidate = match.group(0)
        try:
            value = json.loads(candidate)
            return (value, "OK", None) if isinstance(value, dict) else (None, "INVALID_JSON", None)
        except json.JSONDecodeError:
            pass
    number_match = ANSWER_NUMBER_RE.search(candidate)
    if number_match:
        original = number_match.group(2)
        normalized = original.replace("_", "").replace(",", "")
        repaired = candidate[: number_match.start(2)] + normalized + candidate[number_match.end(2) :]
        try:
            value = json.loads(repaired)
            if isinstance(value, dict):
                return value, "REPAIRED_JSON", {
                    "repair_type": "normalize_answer_number_separators",
                    "original_answer_literal": original,
                    "normalized_answer_literal": normalized,
                }
        except json.JSONDecodeError:
            pass
    return None, "INVALID_JSON", None


def _load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {row["sample_id"]: row for row in read_jsonl(path)}


def _materialize(rows: list[dict[str, Any]], output_root: Path) -> tuple[int, int]:
    raw_rows: list[dict[str, Any]] = []
    parsed_rows: list[dict[str, Any]] = []
    for row in rows:
        raw_rows.append(
            {
                key: row.get(key)
                for key in (
                    "sample_id",
                    "company",
                    "source_quarter",
                    "question_id",
                    "prompt_version",
                    "model_id",
                    "usage",
                    "response",
                    "status",
                    "error",
                )
            }
        )
        parsed, parse_status, repair = parse_json(str(row.get("response") or ""))
        parsed_rows.append(
            {
                "sample_id": row["sample_id"],
                "company": row["company"],
                "source_quarter": row["source_quarter"],
                "question_id": row.get("question_id"),
                "prompt_version": row.get("prompt_version"),
                "model_id": row.get("model_id"),
                "parse_status": parse_status,
                "repair": repair,
                **(parsed or {}),
            }
        )
    prediction_dir = output_root / "05_predictions"
    write_jsonl(prediction_dir / "raw_predictions.jsonl", raw_rows)
    write_jsonl(prediction_dir / "parsed_predictions.jsonl", parsed_rows)
    failures = sum(row["parse_status"] == "INVALID_JSON" for row in parsed_rows)
    return len(parsed_rows), failures


def run_answers(
    cfg: dict[str, Any],
    *,
    limit: int | None = None,
    dry_run: bool = False,
    retry_parse_failures: bool = False,
) -> dict[str, Any]:
    output_root = Path(cfg["project"]["output_root"])
    contexts_path = output_root / "03_retrieval" / "hybrid_contexts.jsonl"
    checkpoint_path = output_root / "05_predictions" / "direct_checkpoint.jsonl"
    usage_log = output_root / "07_logs" / "api_usage.jsonl"
    contexts = read_jsonl(contexts_path)
    expected = int(cfg["experiment"]["expected_total_questions"])
    if len(contexts) != expected or any(row.get("status") != "OK" for row in contexts):
        raise RuntimeError("Step 04 must contain 1200 successful retrieval contexts")

    existing = _load_checkpoint(checkpoint_path)
    candidates = []
    for row in contexts:
        previous = existing.get(row["sample_id"])
        should_retry = False
        if previous and retry_parse_failures:
            _, status, _ = parse_json(str(previous.get("response") or ""))
            should_retry = status == "INVALID_JSON"
        if previous is None or should_retry:
            candidates.append(row)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be at least 1")
        candidates = candidates[:limit]
    if dry_run:
        return {
            "status": "DRY_RUN",
            "queries": expected,
            "already_answered": len(existing),
            "selected_new_answers": len(candidates),
            "api_calls": 0,
        }

    reset_usage()
    candidate_ids = {row["sample_id"] for row in candidates}
    processed = 0
    stopped_on_error = False
    for absolute, row in enumerate(contexts, start=1):
        if row["sample_id"] not in candidate_ids:
            continue
        manifest_path = output_root / "01_input" / row["company"] / row["source_quarter"] / "manifest.json"
        graph_as_of = json.loads(manifest_path.read_text(encoding="utf-8-sig"))["graph_as_of"]
        configure_provider(
            cfg,
            phase="answer",
            company=row["company"],
            quarter=row["source_quarter"],
            usage_log_path=usage_log,
            max_output_tokens=int(cfg["llm"]["answer_max_output_tokens"]),
        )
        schema_name, schema = _schema(str(row["answer_format"]))
        try:
            response, usage = asyncio.run(
                answer_completion(
                    _prompt(row, graph_as_of),
                    schema_name=schema_name,
                    schema=schema,
                    max_output_tokens=int(cfg["llm"]["answer_max_output_tokens"]),
                )
            )
            status = "OK"
            error = None
        except Exception as exc:
            response = ""
            usage = {}
            status = "ERROR"
            error = f"{type(exc).__name__}: {exc}"
        record = {
            **{key: row.get(key) for key in row if key != "context"},
            "prompt_version": cfg["experiment"]["prompt_version"],
            "model_id": cfg["llm"]["model_id"],
            "status": status,
            "usage": usage,
            "response": response,
            "error": error,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        append_jsonl(checkpoint_path, record)
        existing[row["sample_id"]] = record
        processed += 1
        _, parse_status, _ = parse_json(response)
        print(
            f"[{absolute}/{expected}] {row['company']} {row['source_quarter']} "
            f"{row['question_id']} {parse_status if status == 'OK' else status}"
        )
        if status == "ERROR":
            stopped_on_error = True
            break

    ordered = [existing[row["sample_id"]] for row in contexts if row["sample_id"] in existing]
    predictions, parse_failures = _materialize(ordered, output_root)
    result = {
        "status": "FAILED" if stopped_on_error else ("COMPLETED" if predictions == expected else "PARTIAL"),
        "baseline": "LightRAG",
        "retrieval_method": "LightRAG_hybrid",
        "execution_mode": "retrieval_then_direct_answer",
        "model_id": cfg["llm"]["model_id"],
        "temperature": cfg["llm"]["temperature"],
        "max_output_tokens": cfg["llm"]["answer_max_output_tokens"],
        "prompts": expected,
        "predictions": predictions,
        "remaining": expected - predictions,
        "parse_failures": parse_failures,
        "processed_this_run": processed,
        "usage": usage_snapshot(),
        "checkpoint_path": str(checkpoint_path),
    }
    write_json(output_root / "05_predictions" / "manifest.json", result)
    return result
