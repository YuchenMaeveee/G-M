from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import (
    assert_no_forbidden_keys,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)


SYSTEM_PROMPT = """You are performing a historical financial forecasting experiment.
Use only the evidence supplied by the user. Do not use later information, external tools, web search, or claim that a future outcome is already known. Provide the best forecast even when evidence is indirect. Cite only supplied evidence unit IDs. Return one valid JSON object and no other text."""


def _evidence_reference(evidence: dict[str, Any]) -> str:
    return str(evidence.get("unit_id") or evidence["node_id"])


def _evidence_block(evidence: dict[str, Any]) -> str:
    rank = int(evidence["rank"])
    node_type = str(evidence["node_type"])
    layer = int(evidence["layer"])
    lines = [
        f"[E{rank} | {evidence.get('document_type')} | {_evidence_reference(evidence)}]",
        f"RAPTOR node: {node_type}; layer: {layer}; node_id: {evidence['node_id']}",
    ]
    if node_type == "leaf":
        lines.extend(
            [
                f"Available: {evidence.get('available_time')}",
                f"Source: {evidence.get('title') or evidence.get('source_document_id')}",
                f"Locator: {evidence.get('provenance_locator')}",
            ]
        )
    else:
        children = ", ".join(str(value) for value in evidence.get("children", []))
        lines.append(f"Children: {children}")
    lines.append(str(evidence.get("content") or ""))
    return "\n".join(lines)


def _user_prompt(row: dict[str, Any]) -> str:
    evidence_blocks = [_evidence_block(item) for item in row["retrieved"]]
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


def _validate_retrieval_rows(rows: list[dict[str, Any]], expected: int) -> None:
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} retrieval rows, got {len(rows)}")
    sample_ids = [str(row["sample_id"]) for row in rows]
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Retrieval sample_id values are not unique")
    for row in rows:
        assert_no_forbidden_keys(row, f"retrieval row {row.get('sample_id')}")
        if row.get("retrieval_method") != "RAPTOR_collapsed_tree":
            raise ValueError(
                f"Unexpected retrieval method for {row.get('sample_id')}: "
                f"{row.get('retrieval_method')}"
            )
        retrieved = list(row.get("retrieved") or [])
        if not retrieved:
            raise ValueError(f"No retrieved nodes for {row.get('sample_id')}")
        if int(row.get("retrieved_tokens") or 0) > int(row["retrieval_max_tokens"]):
            raise ValueError(f"Retrieval token budget exceeded for {row.get('sample_id')}")
        for evidence in retrieved:
            assert_no_forbidden_keys(
                evidence, f"retrieved node in {row.get('sample_id')}"
            )


def build_prompts(
    rows: list[dict[str, Any]], prompt_version: str
) -> list[dict[str, Any]]:
    return [
        {
            "sample_id": row["sample_id"],
            "company": row["company"],
            "source_quarter": row["source_quarter"],
            "question_id": row.get("question_id"),
            "prompt_version": prompt_version,
            "retrieval_method": row["retrieval_method"],
            "retrieved_node_ids": [item["node_id"] for item in row["retrieved"]],
            "retrieved_tokens": int(row["retrieved_tokens"]),
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _user_prompt(row)},
            ],
        }
        for row in rows
    ]


def build_and_write_prompts(
    cfg: dict[str, Any], retrieval_path: str | Path
) -> dict[str, Any]:
    source_path = Path(retrieval_path)
    rows = read_jsonl(source_path)
    expected = int(cfg["experiment"]["expected_total_questions"])
    _validate_retrieval_rows(rows, expected)
    prompt_version = str(cfg["experiment"]["prompt_version"])
    prompts = build_prompts(rows, prompt_version)

    output_dir = Path(cfg["project"]["output_root"]) / "05_prompts"
    output_path = output_dir / "prompts.jsonl"
    write_jsonl(output_path, prompts)
    answer_cfg = cfg["answer_model"]
    manifest = {
        "status": "PROMPTS_BUILT_ONLY",
        "api_called": False,
        "prompts": len(prompts),
        "prompt_version": prompt_version,
        "retrieval_method": "RAPTOR_collapsed_tree",
        "source_retrieval_path": str(source_path),
        "source_retrieval_sha256": sha256_file(source_path),
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
        "answer_model_id": answer_cfg["model_id"],
        "temperature": answer_cfg["temperature"],
        "max_output_tokens": answer_cfg["max_output_tokens"],
        "structured_outputs": bool(answer_cfg["structured_outputs"]),
        "store": bool(answer_cfg["store"]),
        "tools_enabled": bool(answer_cfg["tools_enabled"]),
        "retrieved_nodes": sum(len(row["retrieved"]) for row in rows),
        "retrieved_tokens": sum(int(row["retrieved_tokens"]) for row in rows),
    }
    write_json(output_dir / "prompt_manifest.json", manifest)
    return manifest
