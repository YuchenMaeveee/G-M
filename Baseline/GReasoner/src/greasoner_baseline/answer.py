from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from openai import OpenAI

from .common import append_jsonl, read_jsonl, write_json, write_jsonl


ANSWER_NUMBER_RE = re.compile(
    r'("answer"\s*:\s*)'
    r'(-?\d(?:[\d_]*\d)?(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?)'
)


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


def response_text_config(prompt: dict[str, Any]) -> dict[str, Any]:
    user_text = str(prompt["messages"][-1]["content"])
    numeric = bool(re.search(r"Answer format:\s*number", user_text, flags=re.I))
    common = {
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    }
    if numeric:
        properties = {"answer": {"type": "number"}, "unit": {"type": "string"}, **common}
        required = ["answer", "unit", "confidence", "evidence_ids", "rationale"]
        name = "financial_forecast_numeric"
    else:
        properties = {
            "answer": {"type": "boolean"},
            "probability_true": {"type": "number", "minimum": 0, "maximum": 1},
            **common,
        }
        required = ["answer", "probability_true", "confidence", "evidence_ids", "rationale"]
        name = "financial_forecast_boolean"
    return {
        "format": {
            "type": "json_schema",
            "name": name,
            "strict": True,
            "schema": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        }
    }


def _usage_dict(response: Any, pricing: dict[str, Any]) -> dict[str, Any]:
    raw = response.usage.model_dump() if response.usage is not None else {}
    input_tokens = int(raw.get("input_tokens") or 0)
    output_tokens = int(raw.get("output_tokens") or 0)
    details = raw.get("input_tokens_details") or {}
    cached = int(details.get("cached_tokens") or 0)
    uncached = max(0, input_tokens - cached)
    cost = (
        uncached * float(pricing["input"])
        + cached * float(pricing.get("cached_input", pricing["input"]))
        + output_tokens * float(pricing["output"])
    ) / 1_000_000
    return {
        **raw,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached,
        "output_tokens": output_tokens,
        "total_tokens": int(raw.get("total_tokens") or input_tokens + output_tokens),
        "estimated_cost_usd": round(cost, 9),
    }


def _materialize(prompts: list[dict[str, Any]], checkpoint_path: Path, output_dir: Path) -> tuple[int, int, int]:
    results = {row["sample_id"]: row for row in read_jsonl(checkpoint_path)}
    ordered = [results[prompt["sample_id"]] for prompt in prompts if prompt["sample_id"] in results]
    parsed_rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    repairs: list[dict[str, Any]] = []
    for row in ordered:
        parsed, status, repair = parse_json(str(row["response"]))
        metadata = {
            "sample_id": row["sample_id"],
            "company": row["company"],
            "source_quarter": row["source_quarter"],
            "question_id": row.get("question_id"),
            "prompt_version": row["prompt_version"],
        }
        raw_rows.append({**metadata, "model_id": row["model_id"], "usage": row.get("usage"), "response": row["response"]})
        parsed_rows.append({**metadata, "parse_status": status, **(parsed or {})})
        if repair:
            repairs.append({**metadata, **repair})
    write_jsonl(output_dir / "raw_generations.jsonl", raw_rows)
    write_jsonl(output_dir / "parsed_predictions.jsonl", parsed_rows)
    write_jsonl(output_dir / "json_repair_audit.jsonl", repairs)
    return len(ordered), sum(row["parse_status"] == "INVALID_JSON" for row in parsed_rows), len(repairs)


def run_answers(cfg: dict[str, Any], *, limit: int | None = None) -> dict[str, Any]:
    output_root = Path(cfg["project"]["output_root"])
    prompts_path = output_root / "04_prompts" / "prompts.jsonl"
    if not prompts_path.exists():
        raise FileNotFoundError("Run scripts/04_build_prompts.py first")
    prompts = read_jsonl(prompts_path)
    prediction_dir = output_root / "05_predictions"
    checkpoint_path = prediction_dir / "direct_checkpoint.jsonl"
    existing = read_jsonl(checkpoint_path) if checkpoint_path.exists() else []
    completed_ids = {row["sample_id"] for row in existing}
    pending = [row for row in prompts if row["sample_id"] not in completed_ids]
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be at least 1")
        pending = pending[:limit]

    model_cfg = cfg["answer"]
    model_id = str(model_cfg["model_id"])
    client = OpenAI(max_retries=5, timeout=180.0) if pending else None
    initial = len(completed_ids)
    for index, prompt in enumerate(pending, start=1):
        assert client is not None
        response = client.responses.create(
            model=model_id,
            input=prompt["messages"],
            temperature=float(model_cfg["temperature"]),
            max_output_tokens=int(model_cfg["max_output_tokens"]),
            store=bool(model_cfg["store"]),
            text=response_text_config(prompt),
        )
        response_text = response.output_text.strip()
        parsed, status, repair = parse_json(response_text)
        usage = _usage_dict(response, model_cfg["pricing_per_million_tokens"])
        row = {
            **{key: value for key, value in prompt.items() if key != "messages"},
            "model_id": model_id,
            "response_id": response.id,
            "request_id": getattr(response, "_request_id", None),
            "usage": usage,
            "response_format": "json_schema_strict",
            "response": response_text,
            "parse_status": status,
            "parsed": parsed,
            "repair": repair,
        }
        append_jsonl(checkpoint_path, row)
        completed_ids.add(prompt["sample_id"])
        print(
            f"[{initial + index}/{len(prompts)}] {prompt['company']} {prompt['source_quarter']} "
            f"{prompt.get('question_id')} {status} tokens={usage['total_tokens']:,} "
            f"cost=${usage['estimated_cost_usd']:.6f}",
            flush=True,
        )

    predictions, failures, repaired = _materialize(prompts, checkpoint_path, prediction_dir)
    all_rows = read_jsonl(checkpoint_path)
    usage = {
        "llm_calls": len(all_rows),
        "input_tokens": sum(int(row.get("usage", {}).get("input_tokens", 0)) for row in all_rows),
        "cached_input_tokens": sum(int(row.get("usage", {}).get("cached_input_tokens", 0)) for row in all_rows),
        "output_tokens": sum(int(row.get("usage", {}).get("output_tokens", 0)) for row in all_rows),
        "total_tokens": sum(int(row.get("usage", {}).get("total_tokens", 0)) for row in all_rows),
        "estimated_cost_usd": round(sum(float(row.get("usage", {}).get("estimated_cost_usd", 0.0)) for row in all_rows), 9),
    }
    result = {
        "status": "COMPLETED" if predictions == len(prompts) else "PARTIAL",
        "baseline": cfg["experiment"]["baseline"],
        "retrieval_method": cfg["retrieval"]["retrieval_method"],
        "execution_mode": "greasoner_retrieval_then_direct_answer",
        "model_id": model_id,
        "temperature": model_cfg["temperature"],
        "max_output_tokens": model_cfg["max_output_tokens"],
        "store": model_cfg["store"],
        "prompts": len(prompts),
        "predictions": predictions,
        "remaining": len(prompts) - predictions,
        "parse_failures": failures,
        "repaired_json": repaired,
        "usage": usage,
        "checkpoint_path": str(checkpoint_path),
    }
    write_json(prediction_dir / "prediction_manifest.json", result)
    return result

