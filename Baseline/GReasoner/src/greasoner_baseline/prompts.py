from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import read_jsonl, write_json, write_jsonl


SYSTEM_PROMPT = """You are performing a historical financial forecasting experiment.
Use only the evidence supplied by the user. Do not use later information, external tools, web search, or claim that a future outcome is already known. Provide the best forecast even when evidence is indirect. Cite only supplied evidence IDs. Return one valid JSON object and no other text."""


def _truncate(text: str, limit: int) -> str:
    value = str(text or "").strip()
    if len(value) <= limit:
        return value
    head = int(limit * 0.75)
    tail = limit - head
    return value[:head] + "\n[...DETERMINISTIC HEAD/TAIL TRUNCATION...]\n" + value[-tail:]


def _user_prompt(row: dict[str, Any], cfg: dict[str, Any]) -> str:
    per_node = int(cfg["prompt"]["max_chars_per_node"])
    total_limit = int(cfg["prompt"]["max_context_chars"])
    blocks: list[str] = []
    consumed = 0
    for evidence in row.get("retrieved", []):
        evidence_id = f"E{evidence['rank']}"
        text = _truncate(str(evidence.get("search_text") or evidence.get("label") or ""), per_node)
        block = "\n".join(
            [
                f"[{evidence_id} | {evidence.get('canonical_type')} | {evidence.get('node_id')}]",
                f"Layer: {evidence.get('layer')}; node type: {evidence.get('original_node_type')}",
                f"Available: {evidence.get('available_time')}; score: {evidence.get('score')}",
                f"Label: {evidence.get('label')}",
                text,
            ]
        )
        if blocks and consumed + len(block) > total_limit:
            break
        blocks.append(block)
        consumed += len(block)

    edge_lines = [
        f"{edge.get('source_id')} --{edge.get('relation_type')}--> {edge.get('target_id')}"
        for edge in row.get("selected_subgraph_edges", [])
    ]
    evidence_text = "\n\n".join(blocks) if blocks else "[NO RETRIEVED EVIDENCE]"
    edges_text = "\n".join(edge_lines[:100]) if edge_lines else "[NO SELECTED-SUBGRAPH EDGES]"
    if str(row["answer_format"]).lower() == "number":
        schema = (
            '{"answer": number, "unit": string, "confidence": number, '
            '"evidence_ids": [string], "rationale": string}'
        )
    else:
        schema = (
            '{"answer": true_or_false, "probability_true": number, '
            '"confidence": number, "evidence_ids": [string], "rationale": string}'
        )
    return f"""Company: {row['company']}
Source quarter: {row['source_quarter']}
Information cutoff: {row['information_cutoff']}

Question: {row['question']}
Required unit: {row.get('unit') or 'not applicable'}
Answer format: {row['answer_format']}

G-Reasoner selected nodes:
{evidence_text}

Edges among selected nodes:
{edges_text}

Return exactly this JSON shape:
{schema}
"""


def build_prompts(cfg: dict[str, Any]) -> dict[str, Any]:
    output_root = Path(cfg["project"]["output_root"])
    retrieval_path = output_root / "03_retrieval" / "retrieval_results.jsonl"
    if not retrieval_path.exists():
        raise FileNotFoundError("Run scripts/03_retrieve_greasoner.py first")
    retrieval_rows = read_jsonl(retrieval_path)
    prompt_version = str(cfg["prompt"]["version"])
    prompts = [
        {
            "sample_id": row["sample_id"],
            "company": row["company"],
            "source_quarter": row["source_quarter"],
            "question_id": row.get("question_id"),
            "prompt_version": prompt_version,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _user_prompt(row, cfg)},
            ],
        }
        for row in retrieval_rows
    ]
    prompts_path = output_root / "04_prompts" / "prompts.jsonl"
    write_jsonl(prompts_path, prompts)
    result = {
        "status": "PROMPTS_BUILT_ONLY",
        "baseline": cfg["experiment"]["baseline"],
        "prompt_version": prompt_version,
        "prompts": len(prompts),
        "path": str(prompts_path),
    }
    write_json(output_root / "04_prompts" / "prompt_manifest.json", result)
    return result

