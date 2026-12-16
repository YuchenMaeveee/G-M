from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from openai import OpenAI

import _bootstrap  # noqa: F401
from raptor_baseline.common import load_config, read_jsonl, write_json, write_jsonl


ANSWER_NUMBER_RE = re.compile(
    r'("answer"\s*:\s*)'
    r'(-?\d(?:[\d_]*\d)?(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?)'
)


def parse_json(text: str) -> tuple[dict[str, Any] | None, str, dict[str, str] | None]:
    """Parse model JSON and transparently repair separators in numeric answers."""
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
        original_number = number_match.group(2)
        normalized_number = original_number.replace("_", "").replace(",", "")
        repaired = (
            candidate[: number_match.start(2)]
            + normalized_number
            + candidate[number_match.end(2) :]
        )
        try:
            value = json.loads(repaired)
            if isinstance(value, dict):
                return value, "REPAIRED_JSON", {
                    "repair_type": "normalize_answer_number_separators",
                    "original_answer_literal": original_number,
                    "normalized_answer_literal": normalized_number,
                }
        except json.JSONDecodeError:
            pass

    return None, "INVALID_JSON", None


def response_text_config(prompt: dict[str, Any]) -> dict[str, Any]:
    user_text = str(prompt["messages"][-1]["content"])
    is_numeric = bool(re.search(r"Answer format:\s*number", user_text, flags=re.I))
    common_properties: dict[str, Any] = {
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    }
    if is_numeric:
        properties = {
            "answer": {"type": "number"},
            "unit": {"type": "string"},
            **common_properties,
        }
        required = ["answer", "unit", "confidence", "evidence_ids", "rationale"]
        name = "financial_forecast_numeric"
    else:
        properties = {
            "answer": {"type": "boolean"},
            "probability_true": {"type": "number", "minimum": 0, "maximum": 1},
            **common_properties,
        }
        required = [
            "answer",
            "probability_true",
            "confidence",
            "evidence_ids",
            "rationale",
        ]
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


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def materialize_outputs(
    prompts: list[dict[str, Any]], checkpoint_path: Path, prediction_dir: Path
) -> tuple[int, int, int, int]:
    results = {row["sample_id"]: row for row in read_jsonl(checkpoint_path)}
    ordered = [
        results[prompt["sample_id"]]
        for prompt in prompts
        if prompt["sample_id"] in results
    ]

    raw_rows = [
        {
            "sample_id": row["sample_id"],
            "company": row["company"],
            "source_quarter": row["source_quarter"],
            "question_id": row.get("question_id"),
            "prompt_version": row["prompt_version"],
            "retrieval_method": row["retrieval_method"],
            "model_id": row["model_id"],
            "response_id": row.get("response_id"),
            "request_id": row.get("request_id"),
            "usage": row.get("usage"),
            "response_format": row.get("response_format", "prompt_json"),
            "response": row["response"],
        }
        for row in ordered
    ]
    parsed_rows: list[dict[str, Any]] = []
    repair_audit: list[dict[str, Any]] = []
    for row in ordered:
        parsed, final_status, repair = parse_json(row["response"])
        parsed_rows.append(
            {
                "sample_id": row["sample_id"],
                "company": row["company"],
                "source_quarter": row["source_quarter"],
                "question_id": row.get("question_id"),
                "prompt_version": row["prompt_version"],
                "retrieval_method": row["retrieval_method"],
                "parse_status": final_status,
                **(parsed or {}),
            }
        )
        if repair is not None:
            repair_audit.append(
                {
                    "sample_id": row["sample_id"],
                    "company": row["company"],
                    "source_quarter": row["source_quarter"],
                    "question_id": row.get("question_id"),
                    "original_parse_status": row.get("parse_status", "UNKNOWN"),
                    "final_parse_status": final_status,
                    **repair,
                }
            )
    write_jsonl(prediction_dir / "raw_generations.jsonl", raw_rows)
    write_jsonl(prediction_dir / "parsed_predictions.jsonl", parsed_rows)
    write_jsonl(prediction_dir / "json_repair_audit.jsonl", repair_audit)
    final_failures = sum(row["parse_status"] == "INVALID_JSON" for row in parsed_rows)
    raw_failures = sum(row.get("parse_status") == "INVALID_JSON" for row in ordered)
    return len(ordered), final_failures, len(repair_audit), raw_failures


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run RAPTOR prompts with the OpenAI Responses API"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--limit", type=int, help="Process at most this many new prompts")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg = cfg["answer_model"]
    output_root = Path(cfg["project"]["output_root"])
    prompts_path = output_root / "05_prompts" / "prompts.jsonl"
    prediction_dir = output_root / "06_predictions"
    checkpoint_path = prediction_dir / "direct_checkpoint.jsonl"
    manifest_path = prediction_dir / "prediction_manifest.json"

    prompts = read_jsonl(prompts_path)
    expected = int(cfg["experiment"]["expected_total_questions"])
    if len(prompts) != expected:
        raise ValueError(f"Expected {expected} prompts, got {len(prompts)}")
    if len({row["sample_id"] for row in prompts}) != len(prompts):
        raise ValueError("Prompt sample_id values are not unique")
    completed_rows = read_jsonl(checkpoint_path) if checkpoint_path.exists() else []
    completed_ids = {row["sample_id"] for row in completed_rows}
    pending = [prompt for prompt in prompts if prompt["sample_id"] not in completed_ids]
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be at least 1")
        pending = pending[: args.limit]

    model_id = str(model_cfg["model_id"])
    initial_completed = len(completed_ids)
    client = OpenAI(max_retries=5, timeout=180.0) if pending else None

    for index, prompt in enumerate(pending, start=1):
        assert client is not None
        response = client.responses.create(
            model=model_id,
            input=prompt["messages"],
            temperature=float(model_cfg.get("temperature", 0)),
            max_output_tokens=int(model_cfg.get("max_output_tokens", 512)),
            store=bool(model_cfg.get("store", False)),
            text=response_text_config(prompt),
        )
        response_text = response.output_text.strip()
        parsed, parse_status, repair = parse_json(response_text)
        usage = response.usage.model_dump() if response.usage is not None else None
        result = {
            **{key: value for key, value in prompt.items() if key != "messages"},
            "model_id": model_id,
            "response_id": response.id,
            "request_id": getattr(response, "_request_id", None),
            "usage": usage,
            "response_format": "json_schema_strict",
            "response": response_text,
            "parse_status": parse_status,
            "parsed": parsed,
            "repair": repair,
        }
        append_jsonl(checkpoint_path, result)
        completed_ids.add(prompt["sample_id"])
        completed_count = initial_completed + index
        print(
            f"[{completed_count}/{len(prompts)}] "
            f"{prompt['company']} {prompt['source_quarter']} "
            f"{prompt.get('question_id')} {result['parse_status']}",
            flush=True,
        )

    predictions, parse_failures, repaired_json, raw_parse_failures = materialize_outputs(
        prompts, checkpoint_path, prediction_dir
    )
    checkpoint_rows = read_jsonl(checkpoint_path)
    response_formats = sorted(
        {row.get("response_format", "prompt_json") for row in checkpoint_rows}
    )
    manifest = {
        "status": "COMPLETED" if predictions == len(prompts) else "PARTIAL",
        "baseline": "RAPTOR",
        "retrieval_method": "RAPTOR_collapsed_tree",
        "execution_mode": "direct",
        "model_id": model_id,
        "temperature": model_cfg.get("temperature", 0),
        "max_output_tokens": model_cfg.get("max_output_tokens", 512),
        "store": model_cfg.get("store", False),
        "tools_enabled": model_cfg.get("tools_enabled", False),
        "response_formats": response_formats,
        "structured_outputs_applied_to_all": response_formats == [
            "json_schema_strict"
        ],
        "prompts": len(prompts),
        "predictions": predictions,
        "remaining": len(prompts) - predictions,
        "parse_failures": parse_failures,
        "raw_parse_failures": raw_parse_failures,
        "repaired_json": repaired_json,
        "checkpoint_path": str(checkpoint_path),
    }
    write_json(manifest_path, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
