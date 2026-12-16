from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path
from typing import Any

from .common import model_reference, read_jsonl, write_json, write_jsonl


SYSTEM_PROMPT = """You are performing a historical financial forecasting experiment.
Use only the evidence supplied by the user. Do not use later information, external tools, web search, or claim that a future outcome is already known. Provide the best forecast even when evidence is indirect. Cite only supplied evidence unit IDs. Return one valid JSON object and no other text."""


def _user_prompt(row: dict[str, Any]) -> str:
    evidence_blocks: list[str] = []
    for evidence in row["retrieved"]:
        evidence_blocks.append(
            "\n".join(
                [
                    f"[E{evidence['rank']} | {evidence.get('document_type')} | {evidence['unit_id']}]",
                    f"Available: {evidence.get('available_time')}",
                    f"Source: {evidence.get('title') or evidence.get('source_document_id')}",
                    f"Locator: {evidence.get('provenance_locator')}",
                    str(evidence.get("content") or ""),
                ]
            )
        )
    if str(row["answer_format"]).lower() == "number":
        output_schema = (
            '{"answer": number, "unit": string, "confidence": number, '
            '"evidence_ids": [string], "rationale": string}'
        )
    else:
        output_schema = (
            '{"answer": true_or_false, "probability_true": number, '
            '"confidence": number, "evidence_ids": [string], "rationale": string}'
        )
    evidence_text = "\n".join(evidence_blocks) if evidence_blocks else "[NO RETRIEVED EVIDENCE]"
    return f"""Company: {row['company']}
Source quarter: {row['source_quarter']}
Information cutoff: {row['information_cutoff']}
Target start: {row.get('target_start')}
Target end: {row.get('target_end')}
Target as-of date: {row.get('target_as_of_date')}

Question: {row['question']}
Required unit: {row.get('unit') or 'not applicable'}
Answer format: {row['answer_format']}
Resolution rule: {row.get('resolution_rule') or 'not supplied'}

Evidence:
{evidence_text}

Return exactly this JSON shape:
{output_schema}
"""


def build_prompts(rows: list[dict[str, Any]], prompt_version: str) -> list[dict[str, Any]]:
    return [
        {
            "sample_id": row["sample_id"],
            "company": row["company"],
            "source_quarter": row["source_quarter"],
            "question_id": row.get("question_id"),
            "prompt_version": prompt_version,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _user_prompt(row)},
            ],
        }
        for row in rows
    ]


def _extract_json(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def run_generation(
    cfg: dict[str, Any], retrieval_path: str | Path, build_prompts_only: bool = False
) -> dict[str, Any]:
    retrieval_rows = read_jsonl(retrieval_path)
    output_root = Path(cfg["project"]["output_root"])
    prompts = build_prompts(retrieval_rows, cfg["experiment"]["prompt_version"])
    prompts_path = output_root / "04_prompts" / "prompts.jsonl"
    write_jsonl(prompts_path, prompts)
    if build_prompts_only:
        result = {"status": "PROMPTS_BUILT_ONLY", "prompts": len(prompts), "path": str(prompts_path)}
        write_json(output_root / "04_prompts" / "prompt_manifest.json", result)
        return result

    model_cfg = cfg["model"]
    if not bool(model_cfg.get("local_files_only", True)):
        raise ValueError("Formal backtest requires model.local_files_only=true")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    seed = int(model_cfg.get("seed", 42))
    random.seed(seed)
    set_seed(seed)
    model_ref = model_reference(model_cfg, "answer LLM")
    tokenizer = AutoTokenizer.from_pretrained(
        model_ref,
        local_files_only=True,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_ref,
        local_files_only=True,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
        torch_dtype="auto",
        device_map="auto",
    )
    model.eval()

    raw_rows: list[dict[str, Any]] = []
    parsed_rows: list[dict[str, Any]] = []
    for prompt in prompts:
        rendered = tokenizer.apply_chat_template(
            prompt["messages"], tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(rendered, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=int(model_cfg["max_new_tokens"]),
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = output_ids[0][inputs["input_ids"].shape[-1] :]
        response = tokenizer.decode(generated, skip_special_tokens=True).strip()
        parsed = _extract_json(response)
        metadata = {key: prompt[key] for key in prompt if key != "messages"}
        raw_rows.append({**metadata, "response": response})
        parsed_rows.append(
            {
                **metadata,
                "parse_status": "OK" if parsed is not None else "INVALID_JSON",
                **(parsed or {}),
            }
        )

    prediction_dir = output_root / "05_predictions"
    write_jsonl(prediction_dir / "raw_generations.jsonl", raw_rows)
    write_jsonl(prediction_dir / "parsed_predictions.jsonl", parsed_rows)
    manifest = {
        "status": "COMPLETED",
        "model_id": model_cfg["model_id"],
        "model_ref": str(model_ref),
        "offline": True,
        "do_sample": False,
        "seed": seed,
        "predictions": len(parsed_rows),
        "parse_failures": sum(row["parse_status"] != "OK" for row in parsed_rows),
    }
    write_json(prediction_dir / "prediction_manifest.json", manifest)
    return manifest

