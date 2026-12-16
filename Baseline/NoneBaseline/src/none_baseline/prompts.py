from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .common import (
    assert_no_forbidden_keys,
    make_sample_id,
    normalize_answer_format,
    question_path,
    read_jsonl,
    selected_pairs,
    write_json,
    write_jsonl,
)


SYSTEM_PROMPT = """You are performing a historical financial forecasting experiment.
This is the no-retrieval baseline: no documents, corpus passages, graph facts, or other evidence are supplied. Use only the question, task metadata, and your pretrained knowledge available before the stated information cutoff. Do not use external tools or web search, and do not claim that a future outcome is already known. Provide the best forecast even under uncertainty. The evidence_ids array must be empty. Return one valid JSON object and no other text."""


def _company_config(cfg: dict[str, Any], company: str) -> dict[str, Any]:
    for row in cfg["companies"]:
        if str(row["name"]) == company:
            return row
    raise ValueError(f"Company is missing from config: {company}")


def information_cutoff(cfg: dict[str, Any], company: str, quarter: str) -> str:
    company_cfg = _company_config(cfg, company)
    path = (
        Path(cfg["project"]["quadgraph_root"])
        / str(company_cfg["graph_folder"])
        / quarter
        / "00_配置与说明"
        / "quarter_config.json"
    )
    if path.exists():
        with path.open("r", encoding="utf-8-sig") as handle:
            metadata = json.load(handle)
        cutoff = metadata.get("quarter", {}).get("graph_as_of")
        if cutoff:
            return str(cutoff)

    # Some older QuadGraphs have no quarter_config.json. The BM25 corpus audit
    # freezes the same graph_as_of field as metadata; it contains no retrieved
    # passage and is never included in the model prompt.
    fallback = (
        Path(cfg["project"]["cutoff_metadata_fallback_root"])
        / company
        / quarter
        / "corpus_audit.json"
    )
    with fallback.open("r", encoding="utf-8-sig") as handle:
        audit_metadata = json.load(handle)
    cutoff = audit_metadata.get("graph_as_of")
    if not cutoff:
        raise ValueError(
            f"Missing graph_as_of in both {path} and fallback {fallback}"
        )
    return str(cutoff)


def user_prompt(row: dict[str, Any], marker: str) -> str:
    if str(row["answer_format"]).lower() == "number":
        output_schema = (
            '{"answer": number, "unit": string, "confidence": number, '
            '"evidence_ids": [], "rationale": string}'
        )
    else:
        output_schema = (
            '{"answer": true_or_false, "probability_true": number, '
            '"confidence": number, "evidence_ids": [], "rationale": string}'
        )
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
{marker}

Return exactly this JSON shape:
{output_schema}
"""


def build_prompts(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    marker = str(cfg["none_baseline"]["evidence_marker"])
    prompt_version = str(cfg["experiment"]["prompt_version"])
    prompts: list[dict[str, Any]] = []
    repairs: list[dict[str, Any]] = []

    for company, quarter in selected_pairs(cfg):
        source_path = question_path(cfg, company, quarter, evaluation=False)
        cutoff = information_cutoff(cfg, company, quarter)
        for question in read_jsonl(source_path):
            assert_no_forbidden_keys(question, str(source_path))
            answer_format, repaired = normalize_answer_format(question)
            if repaired:
                repairs.append(
                    {
                        "company": company,
                        "source_quarter": quarter,
                        "question_id": question.get("id"),
                        "repair": "answer_format_inferred_from_category",
                        "inferred_answer_format": answer_format,
                    }
                )
            prompt_input = {
                "company": company,
                "source_quarter": quarter,
                "information_cutoff": cutoff,
                "target_start": question.get("target_start"),
                "target_end": question.get("target_end"),
                "target_as_of_date": question.get("as_of_date"),
                "question": question["question"],
                "unit": question.get("unit"),
                "answer_format": answer_format,
                "resolution_rule": question.get("resolution_rule"),
            }
            prompts.append(
                {
                    "sample_id": make_sample_id(company, quarter, question["question"]),
                    "company": company,
                    "source_quarter": quarter,
                    "question_id": question.get("id"),
                    "baseline": "None",
                    "prompt_version": prompt_version,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt(prompt_input, marker)},
                    ],
                }
            )

    output_root = Path(cfg["project"]["output_root"])
    prompts_path = output_root / "01_prompts" / "prompts.jsonl"
    write_jsonl(prompts_path, prompts)
    write_jsonl(output_root / "01_prompts" / "input_repairs.jsonl", repairs)
    write_json(
        output_root / "01_prompts" / "prompt_manifest.json",
        {
            "status": "PROMPTS_BUILT_ONLY",
            "baseline": "None",
            "retrieval_enabled": False,
            "prompts": len(prompts),
            "repairs": len(repairs),
            "path": str(prompts_path),
        },
    )
    return prompts

