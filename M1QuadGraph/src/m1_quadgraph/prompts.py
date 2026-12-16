"""Render literal evidence and structured prompts for numeric and event prediction."""

from __future__ import annotations
import json
from collections import Counter
from pathlib import Path
from typing import Any
from .common import (
    PROJECT_ROOT,
    ensure_output_layout,
    is_available_by,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    write_json,
    write_jsonl,
)
from . import numeric, events


def compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _quote_candidates(
    node: dict[str, Any], policy: dict[str, Any]
) -> list[dict[str, Any]]:
    result = []
    for passage in node.get("matched_passages", []):
        if "start" in passage:
            result.append(
                {
                    "text": passage["text"],
                    "origin": "retrieval_search_text",
                    "source_char_start": passage["start"],
                    "source_char_end": passage["end"],
                    "source_document_id": (
                        node["node_id"]
                        if node["canonical_type"] == "document"
                        else None
                    ),
                    "available_time": node["available_time"],
                    "focus_text": passage.get("matched_line"),
                    "unverified_table": node["evidence_role"] == "anchor_candidate",
                    "upstream_truncated": False,
                }
            )
        else:
            result.append(
                {
                    "text": passage["text"],
                    "origin": "stage02_evidence_span",
                    "source_evidence_id": passage["source_evidence_id"],
                    "source_document_id": passage.get("source_document_id"),
                    "source_unit_id": passage.get("source_unit_id"),
                    "available_time": passage.get("available_time")
                    or node["available_time"],
                    "provenance_locator": passage.get("provenance_locator"),
                    "source_file": passage.get("source_file"),
                    "source_csv_row": passage.get("source_csv_row"),
                    "upstream_truncated": False,
                }
            )
    if not result and node.get("attribute_metadata"):
        evidence = sorted(
            node["attribute_metadata"]["source_evidence"],
            key=lambda e: (
                e.get("evidence_role") != "PRIMARY",
                e["source_evidence_id"],
            ),
        )
        for quote in evidence:
            result.append(
                {
                    "text": quote["evidence_text"],
                    "origin": "stage02_evidence_span",
                    **{
                        key: quote.get(key)
                        for key in (
                            "source_evidence_id",
                            "source_document_id",
                            "source_unit_id",
                            "available_time",
                            "provenance_locator",
                            "source_file",
                            "source_csv_row",
                        )
                    },
                    "upstream_truncated": False,
                }
            )
    if not result:
        text = node.get("search_text") or node.get("label") or ""
        # Keep deterministic head/tail fallback as separately traceable spans.
        if len(text) > 5000:
            spans = [(0, 3750), (len(text) - 1250, len(text))]
        else:
            spans = [(0, len(text))]
        for start, end in spans:
            result.append(
                {
                    "text": text[start:end],
                    "origin": "retrieval_search_text",
                    "source_char_start": start,
                    "source_char_end": end,
                    "source_document_id": (
                        node["node_id"]
                        if node["canonical_type"] == "document"
                        else None
                    ),
                    "available_time": node["available_time"],
                    "upstream_truncated": len(spans) > 1,
                    "budget_fraction": 0.75 if len(spans) > 1 and start == 0 else 1.0,
                }
            )
    return result[: policy["max_quotes_per_node"]]


def _crop(candidate: dict[str, Any], length: int) -> tuple[str, int]:
    text = candidate["text"]
    if length >= len(text):
        return text, 0
    focus = text.find(candidate.get("focus_text") or "")
    if focus <= 0:
        start = 0
    else:
        before = int(length * 0.65)
        start = max(0, min(focus - before, len(text) - length))
        if (
            candidate.get("focus_text")
            and focus + len(candidate["focus_text"]) > start + length
        ):
            start = max(0, focus + len(candidate["focus_text"]) - length)
    return text[start : start + length], start


def _quote_payload(
    candidate: dict[str, Any],
    text: str,
    quote_id: str,
    local_start: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    truncated = candidate.get("upstream_truncated", False) or len(text) < len(
        candidate["text"]
    )
    display = {
        "quote_id": quote_id,
        **{
            key: candidate[key]
            for key in (
                "source_document_id",
                "source_unit_id",
                "available_time",
                "provenance_locator",
            )
            if candidate.get(key)
        },
        "text": text,
        "truncated_context": truncated,
    }
    if candidate.get("unverified_table"):
        display["table_interpretation"] = (
            "metric_unit_period_and_column_must_be_verified"
        )
    audit = {
        "quote_id": quote_id,
        "origin": candidate["origin"],
        "text_sha256": sha256_text(text),
        "text_chars": len(text),
        "local_char_start": local_start,
        "local_char_end": local_start + len(text),
        "truncated_context": truncated,
        **{
            key: candidate[key]
            for key in (
                "source_evidence_id",
                "source_document_id",
                "source_unit_id",
                "available_time",
                "source_file",
                "source_csv_row",
            )
            if candidate.get(key) is not None
        },
    }
    if candidate["origin"] == "retrieval_search_text":
        audit["source_char_start"] = candidate["source_char_start"] + local_start
        audit["source_char_end"] = audit["source_char_start"] + len(text)
    return display, audit


def render_evidence(
    node: dict[str, Any],
    maximum: int,
    policy: dict[str, Any],
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    eid = node["evidence_id"]
    body: dict[str, Any] = {
        "evidence_id": eid,
        "node_id": node["node_id"],
        "type": node["canonical_type"],
        "role": node["evidence_role"],
        "role_is_rule_inferred": True,
        "available_time": node["available_time"],
        "label": node["label"][: policy["max_label_chars"]],
        "source_status": node["status"],
        "candidate_only": node["candidate_only"],
    }
    if len(node["label"]) > policy["max_label_chars"]:
        body["label_truncated"] = True
    attr = node.get("attribute_metadata")
    if attr:
        body["observation"] = {
            key: attr.get(key)
            for key in (
                "metric_id",
                "source_metric_name",
                "value_type",
                "canonical_value",
                "canonical_unit",
                "raw_value",
                "raw_unit",
                "scope_type",
                "scope_name",
                "period_key",
                "period_type",
                "as_of_date",
                "period_start",
                "period_end",
                "scenario",
                "comparison_role",
                "available_time",
                "primary_source_document_id",
                "primary_source_unit_id",
            )
        }
        body["verified_target_anchor"] = node["evidence_role"] == "anchor"
    event = node.get("event_metadata")
    if event:
        body["event_annotation"] = {
            key: event.get(key)
            for key in (
                "event_family",
                "event_stage",
                "stage_status",
                "stage_candidates",
                "signal_polarity",
                "participant_entity_ids",
                "argument_status",
            )
        }
        body["event_annotation"]["grammatical_subject_object_verified"] = False
    if node["evidence_role"] == "anchor_candidate":
        body["document_candidate_is_verified_anchor"] = False
    if node["target_alignment"].get("directional_role_deferred"):
        body["directional_role_deferred"] = True
    body["quotes"] = []
    if len(compact(body)) + 1 > maximum:
        raise ValueError(f"Evidence metadata exceeds per-node limit: {eid}")
    quote_audit = []
    for candidate in _quote_candidates(node, policy):
        quote_id = f"{eid}.Q{len(body['quotes']) + 1}"
        available = maximum - len(compact(body)) - 1
        if available < policy["min_quote_chars"]:
            break
        cap = len(compact(body)) + int(available * candidate.get("budget_fraction", 1))
        full_text, local_start = _crop(candidate, len(candidate["text"]))
        display, audit = _quote_payload(candidate, full_text, quote_id, local_start)
        if len(compact({**body, "quotes": [*body["quotes"], display]})) + 1 <= cap:
            body["quotes"].append(display)
            quote_audit.append(audit)
            continue
        low, high = 0, len(candidate["text"])
        best = None
        while low <= high:
            size = (low + high) // 2
            text, start = _crop(candidate, size)
            display, audit = _quote_payload(candidate, text, quote_id, start)
            encoded = compact({**body, "quotes": [*body["quotes"], display]})
            if len(encoded) + 1 <= cap:
                best = (display, audit)
                low = size + 1
            else:
                high = size - 1
        if best and len(best[0]["text"]) >= policy["min_quote_chars"]:
            body["quotes"].append(best[0])
            quote_audit.append(best[1])
    text = compact(body) + "\n"
    if len(text) > maximum:
        raise AssertionError("Evidence serialization exceeded the declared limit")
    citation = {
        "evidence_id": eid,
        "node_id": node["node_id"],
        "role": node["evidence_role"],
        "canonical_type": node["canonical_type"],
        "available_time": node["available_time"],
        "metric_id": attr["metric_id"] if attr else None,
        "unit": attr["canonical_unit"] if attr else None,
        "value": attr["canonical_value"] if attr else None,
        "verified_target_anchor": node["evidence_role"] == "anchor",
        "has_literal_quotes": bool(body["quotes"]),
        "source_document_id": attr.get("primary_source_document_id") if attr else None,
        "source_unit_id": attr.get("primary_source_unit_id") if attr else None,
    }
    audit = {
        "evidence_id": eid,
        "node_id": node["node_id"],
        "role": node["evidence_role"],
        "rendered_chars": len(text),
        "rendered_sha256": sha256_text(text),
        "quotes": quote_audit,
    }
    return text, citation, audit


def render_prompt(
    row: dict[str, Any],
    cfg: dict[str, Any],
    policy: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    task = row["target"]["task_type"]
    if task == "numeric":
        policy = read_json(PROJECT_ROOT / cfg["prompt"]["numeric_policy_file"])[
            "prompt"
        ]
    per_node = int(cfg["prompt"]["max_chars_per_node"])
    maximum = int(cfg["prompt"]["max_context_chars"])
    node_budget = maximum - policy["max_edge_chars"]
    if node_budget <= 0:
        raise ValueError("Context limit is smaller than the edge reserve")
    texts, citations, audits = [], [], []
    used = 0
    for node in row["retrieved"]:
        if not is_available_by(node["available_time"], row["information_cutoff"]):
            raise ValueError(f"Future prompt evidence: {node['node_id']}")
        if node["evidence_id"] != f"E{node['rank']}":
            raise ValueError("Retrieval evidence ID and rank disagree")
        if node["evidence_role"] == "anchor":
            attr = node.get("attribute_metadata")
            if (
                not attr
                or not attr["anchor_eligible"]
                or attr["metric_id"] != row["target"].get("metric_id")
                or attr["canonical_unit"] != row["target"].get("canonical_unit")
            ):
                raise ValueError(
                    "Wrong metric or unit cannot be rendered as a verified anchor"
                )
        block, citation, audit = render_evidence(node, per_node, policy)
        for quote in audit["quotes"]:
            if quote.get("available_time") and not is_available_by(
                quote["available_time"], row["information_cutoff"]
            ):
                raise ValueError("Future source quotation in prompt")
        if used + len(block) > node_budget:
            break
        texts.append(block)
        citations.append(citation)
        audits.append(audit)
        used += len(block)
    ids = [c["evidence_id"] for c in citations]
    node_ids = {c["node_id"] for c in citations}
    if not ids:
        raise ValueError(
            f"No evidence fits in the configured context: {row['sample_id']}"
        )
    edge_lines = []
    edge_chars = 0
    for edge in row["selected_subgraph_edges"]:
        if edge["source_id"] not in node_ids or edge["target_id"] not in node_ids:
            continue
        line = (
            compact(
                {key: edge[key] for key in ("source_id", "relation_type", "target_id")}
            )
            + "\n"
        )
        if (
            len(edge_lines) >= policy["max_edges"]
            or edge_chars + len(line) > policy["max_edge_chars"]
        ):
            break
        edge_lines.append(line)
        edge_chars += len(line)
    context = "".join(texts) + "".join(edge_lines)
    if len(context) > maximum:
        raise AssertionError("Context exceeded the declared limit")
    target = row["target"]
    task = target["task_type"]
    status = {
        "numeric": {
            "verified_anchor_evidence_ids": [
                c["evidence_id"] for c in citations if c["verified_target_anchor"]
            ],
            "document_candidate_evidence_ids": [
                c["evidence_id"]
                for c in citations
                if c["role"] == "anchor_candidate" and c["has_literal_quotes"]
            ],
            "retrieval_anchor_status": row["diagnostics"].get(
                "structured_anchor_status"
            ),
        },
        "event": {
            "retrieval_alignment_status": row["diagnostics"].get("alignment_status"),
            "event_family_unresolved": target.get("event_family") is None,
            "role_counts_in_prompt": dict(Counter(c["role"] for c in citations)),
        },
    }[task]
    references = (
        numeric.numeric_references(
            [json.loads(text) for text in texts], target, row["information_cutoff"]
        )[: policy["max_reference_candidates"]]
        if task == "numeric"
        else []
    )
    response = (
        numeric.payload_schema(task, ids, target, row.get("unit"), policy, references)
        if task == "numeric"
        else events.response_text_config(task, ids, target, row.get("unit"), policy)
    )
    target_context = {
        key: target.get(key)
        for key in (
            "task_type",
            "target_metric_text",
            "metric_id",
            "canonical_unit",
            "event_family",
            "family_status",
            "target_quarter_text",
        )
        if target.get(key) is not None
    }
    instructions = (
        numeric.NUMERIC_INSTRUCTIONS if task == "numeric" else events.EVENT_INSTRUCTIONS
    )
    reference_context = (
        (
            f"Reference facts (already in the required unit): {compact(references)}\n"
            "Event binding (citation scope, not an outcome): {}\n\n"
        )
        if task == "numeric"
        else ""
    )
    user = (
        f"Company: {row['company']}\nSource quarter: {row['source_quarter']}\n"
        f"Information cutoff: {row['information_cutoff']}\n"
        f"Question: {row['question']}\n"
        f"Required unit: {row.get('unit') or 'not applicable'}\n"
        f"Answer format: {row['answer_format']}\n"
        f"Target context: {compact(target_context)}\n"
        f"Input coverage: {compact(status)}\n\n"
        + reference_context
        + f"{instructions}\n\n"
        "BEGIN_EVIDENCE_JSONL\n" + "".join(texts) + "END_EVIDENCE_JSONL\n\n"
        "BEGIN_SELECTED_EDGES_JSONL\n"
        + "".join(edge_lines)
        + "END_SELECTED_EDGES_JSONL\n\n"
        "Edges show retrieval connections, not proof of causation or future outcomes.\n"
        "Return only JSON matching this structured-output schema:\n"
        + compact(response["format"]["schema"])
    )
    prompt = {
        key: row.get(key)
        for key in (
            "sample_id",
            "company",
            "source_quarter",
            "question_id",
            "question",
            "category",
            "answer_format",
            "unit",
            "information_cutoff",
        )
    }
    prompt.update(
        {
            "baseline": "M1QuadGraph",
            "task_type": task,
            "retrieval_method": cfg["retrieval"]["retrieval_method"],
            "prompt_version": cfg["prompt"]["version"],
            "messages": [
                {
                    "role": "system",
                    "content": (
                        numeric.SYSTEM_PROMPT
                        if task == "numeric"
                        else events.SYSTEM_PROMPT
                    ),
                },
                {"role": "user", "content": user},
            ],
            "response_text_config": response,
            "included_evidence_ids": ids,
            "citation_map": citations,
            "input_coverage": status,
            "context_chars": used + edge_chars,
            "included_edge_count": len(edge_lines),
        }
    )
    if task == "numeric":
        prompt.update(
            numeric_references=references,
            event_binding={},
            target_metric_id=target.get("metric_id"),
        )
    audit = {
        "sample_id": row["sample_id"],
        "task_type": task,
        "retrieved_nodes": len(row["retrieved"]),
        "included_nodes": len(citations),
        "omitted_evidence_ids": [
            n["evidence_id"] for n in row["retrieved"][len(citations) :]
        ],
        "context_chars": used + edge_chars,
        "edge_chars": edge_chars,
        "included_edges": len(edge_lines),
        "messages_sha256": sha256_text(compact(prompt["messages"])),
        "response_schema_sha256": sha256_text(compact(response)),
        "evidence": audits,
    }
    return prompt, audit


def build_prompts(cfg):
    root = ensure_output_layout(cfg)
    questions = read_jsonl(root / "01_inputs/questions.jsonl")
    retrieval = root / "03_retrieval/retrieval_results.jsonl"
    rows = read_jsonl(retrieval)
    if [q["sample_id"] for q in questions] != [r["sample_id"] for r in rows]:
        raise ValueError("Complete stage03 before stage04")
    policy = read_json(PROJECT_ROOT / cfg["prompt"]["policy_file"])
    signature = sha256_text(
        json.dumps(
            {
                "retrieval": sha256_file(retrieval),
                "prompt": cfg["prompt"],
                "model": cfg["answer"]["model_id"],
            },
            sort_keys=True,
        )
    )
    prompts = []
    audits = []
    for row in rows:
        prompt, audit = render_prompt(row, cfg, policy)
        prompt["prompt_signature"] = signature
        prompts.append(prompt)
        audits.append(audit)
    write_jsonl(root / "04_prompts/prompts.jsonl", prompts)
    write_jsonl(root / "04_prompts/prompt_evidence_audit.jsonl", audits)
    report = {
        "status": "PROMPTS_BUILT",
        "prompts": len(prompts),
        "task_counts": dict(Counter(p["task_type"] for p in prompts)),
        "prompt_signature": signature,
        "api_calls": 0,
        "prompts_sha256": sha256_file(root / "04_prompts/prompts.jsonl"),
    }
    write_json(root / "04_prompts/prompt_manifest.json", report)
    return report
