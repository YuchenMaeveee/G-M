"""TF-IDF Top12/two-hop candidates followed by target alignment and evidence roles."""

from __future__ import annotations
import json
from collections import Counter
from pathlib import Path
from typing import Any
from .common import (
    PROJECT_ROOT,
    append_jsonl,
    canonical_available_time,
    ensure_output_layout,
    is_available_by,
    read_csv,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    write_json,
    write_jsonl,
)
from .normalization import MetricRegistry
from .evidence_roles import classify_evidence
from .candidate_search import GraphSearch

LAYER_TYPES = {
    "DOCUMENT": "document",
    "KNOWLEDGE": "entity",
    "ATTRIBUTE": "attribute",
    "COMMUNITY": "summary",
}


def _retrieve_one(
    base: dict[str, Any],
    question: dict[str, Any],
    target: dict[str, Any],
    runtime: dict[str, Any],
    prepared: dict[str, Any],
    cfg: dict[str, Any],
    source_lineno: int,
    source_row_sha256: str,
) -> dict[str, Any]:
    enriched = []
    for original in base["retrieved"]:
        node = dict(original)
        identifier = node["node_id"]
        attr = runtime["attributes"].get(identifier)
        event = runtime["events"].get(identifier)
        roles = classify_evidence(
            node,
            target,
            attribute=attr,
            event=event,
            context_company_id=runtime["company_id"],
            company_aliases=runtime["company_aliases"],
            registry=prepared["registry"],
            policy=prepared["policy"],
        )
        for quote in roles["matched_passages"]:
            if quote.get("available_time") and not is_available_by(
                quote["available_time"], question["information_cutoff"]
            ):
                raise ValueError(f"Future aligned quote: {identifier}")
        node.update(
            {
                **roles,
                "candidate_rank": original["rank"],
                "candidate_score": original["score"],
                "evidence_role_status": "RULE_INFERRED",
                "attribute_metadata": attr,
                "event_metadata": (
                    {
                        k: v
                        for k, v in event.items()
                        if k
                        not in {"source_evidence", "stage_signals", "source_variants"}
                    }
                    if event
                    else None
                ),
            }
        )
        enriched.append(node)
    enriched.sort(
        key=lambda n: (
            -n["role_priority"],
            -len(n["target_alignment"]["matched_specific_terms"]),
            -n["candidate_score"],
            n["candidate_rank"],
            n["node_id"],
        )
    )
    for rank, node in enumerate(enriched, start=1):
        node["rank"] = rank
        node["evidence_id"] = f"E{rank}"
    roles = Counter(n["evidence_role"] for n in enriched)
    diagnostics: dict[str, Any] = {"role_counts": dict(roles)}
    if target["task_type"] == "numeric":
        anchors = [n for n in enriched if n["evidence_role"] == "anchor"]
        if len({n["attribute_metadata"]["canonical_value"] for n in anchors}) > 1:
            anchor_status = "AMBIGUOUS_VALUES"
        elif anchors:
            anchor_status = "AVAILABLE"
        elif target["anchor_status"] == "AVAILABLE":
            anchor_status = "MISSING_FROM_FROZEN_CANDIDATES"
        else:
            anchor_status = "NO_STRICT_STRUCTURED_ANCHOR_IN_GRAPH"
        diagnostics.update(
            {
                "structured_anchor_status": anchor_status,
                "anchor_evidence_ids": [n["evidence_id"] for n in anchors],
                "document_candidate_evidence_ids": [
                    n["evidence_id"]
                    for n in enriched
                    if n["evidence_role"] == "anchor_candidate"
                ],
                "document_candidates_are_numeric_anchors": False,
            }
        )
    else:
        diagnostics.update(
            {
                "event_family_unresolved": target["event_family"] is None,
                "directional_roles_are_probabilities": False,
                "alignment_status": (
                    "TARGET_ALIGNED_EVIDENCE_FOUND"
                    if sum(
                        roles[role]
                        for role in ("precursor", "support", "counter", "related")
                    )
                    else "NO_TARGET_ALIGNED_EVIDENCE"
                ),
            }
        )
    return {
        **question,
        "baseline": "M1QuadGraph",
        "retrieval_method": cfg["retrieval"]["retrieval_method"],
        "candidate_source_method": cfg["retrieval"]["base_method"],
        "run_signature": prepared["signature"],
        "target": target,
        "view": base["view"],
        "expanded_query": base["expanded_query"],
        "seed_nodes": base["seed_nodes"],
        "candidate_node_ids": [n["node_id"] for n in base["retrieved"]],
        "retrieved": enriched,
        "selected_subgraph_edges": base["selected_subgraph_edges"],
        "layer_counts": dict(Counter(n["layer"] for n in enriched)),
        "diagnostics": diagnostics,
        "warnings": [
            *base["warnings"],
            "Evidence roles are deterministic diagnostics, not verified target entailment.",
            "Document metric passages do not establish a verified prior value.",
        ],
        "model_calls": 0,
        "api_calls": 0,
    }


def _runtime(record):
    contents = {
        name: read_jsonl(info["path"]) for name, info in record["sidecars"].items()
    }
    graph = Path(record["graph_source_paths"]["root"])
    entities = read_csv(graph / "entities.csv")
    owner = next(iter({n["company_id"] for n in contents["node_metadata.jsonl"]}))
    aliases = [record["company"]]
    for entity in entities:
        if entity["entity_id"] == owner:
            aliases.append(entity["canonical_name"])
            aliases.extend(json.loads(entity.get("aliases_json") or "[]"))
    return {
        "record": record,
        "company_id": owner,
        "company_aliases": aliases,
        "nodes": {r["node_id"]: r for r in contents["node_metadata.jsonl"]},
        "attributes": {r["node_id"]: r for r in contents["attribute_metadata.jsonl"]},
        "events": {r["node_id"]: r for r in contents["event_metadata.jsonl"]},
        "search": {r["node_id"]: r for r in read_csv(graph / "node_search_index.csv")},
    }


def _collection_results(arguments):
    """Independent collection worker; numerical/library threads are bounded."""
    from threadpoolctl import threadpool_limits

    cfg, record, questions, targets, signature = arguments
    graph = Path(record["graph_source_paths"]["root"])
    engine = GraphSearch(graph, graph / "retrieval_settings.json")
    runtime = _runtime(record)
    prepared = {
        "signature": signature,
        "policy": read_json(PROJECT_ROOT / cfg["retrieval"]["policy_file"]),
        "registry": MetricRegistry(
            read_json(PROJECT_ROOT / cfg["normalization"]["metric_registry"])
        ),
    }
    results = []
    with threadpool_limits(limits=1):
        for question in questions:
            found = engine.search(
                question["question"],
                as_of=question["information_cutoff"],
                candidate_policy=cfg["retrieval"]["candidate_policy"],
            )
            nodes = [
                {
                    **node,
                    "canonical_type": LAYER_TYPES[node["layer"]],
                    "original_node_type": node["node_type"],
                    "available_time": node["effective_available_time"],
                    "search_text": engine.node_by_id[node["node_id"]]["search_text"],
                }
                for node in found["context_nodes"]
            ]
            base = {
                **question,
                "retrieved": nodes,
                "selected_subgraph_edges": found["context_edges"],
                "seed_nodes": found["seed_nodes"],
                "expanded_query": found["expanded_query"],
                "view": found["view"],
                "warnings": found["warnings"],
            }
            result = _retrieve_one(
                base,
                question,
                targets[question["sample_id"]],
                runtime,
                prepared,
                cfg,
                0,
                "",
            )
            for node in result["retrieved"]:
                if not is_available_by(
                    node["available_time"], question["information_cutoff"]
                ):
                    raise ValueError("Future evidence detected")
            results.append(result)
    return results


def run_retrieval(cfg, *, limit=None, workers=3):
    """Resume pending questions; worker count does not change the search method."""
    from collections import defaultdict
    from concurrent.futures import ProcessPoolExecutor

    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive")
    if workers < 1:
        raise ValueError("--workers must be positive")
    root = ensure_output_layout(cfg)
    questions = read_jsonl(root / "01_inputs/questions.jsonl")
    manifest = read_json(root / "02_indexes/index_manifest.json")
    records = {(r["company"], r["quarter"]): r for r in manifest["records"]}
    targets = {
        r["sample_id"]: r
        for r in read_jsonl(root / "02_indexes/question_targets.jsonl")
    }
    policy = read_json(PROJECT_ROOT / cfg["retrieval"]["policy_file"])
    signature = sha256_text(
        json.dumps(
            {
                "method": cfg["retrieval"],
                "indexes": sha256_file(root / "02_indexes/index_manifest.json"),
                "policy": policy,
            },
            sort_keys=True,
        )
    )
    checkpoint = root / "03_retrieval/retrieval_checkpoint.jsonl"
    existing = read_jsonl(checkpoint) if checkpoint.exists() else []
    if any(r["run_signature"] != signature for r in existing):
        raise ValueError("Retrieval inputs changed; use a new output directory")
    completed = {r["sample_id"]: r for r in existing}
    if len(completed) != len(existing):
        raise ValueError("Duplicate retrieval checkpoint IDs")
    pending = [q for q in questions if q["sample_id"] not in completed]
    if limit is not None:
        pending = pending[:limit]
    groups = defaultdict(list)
    for question in pending:
        groups[(question["company"], question["source_quarter"])].append(question)
    arguments = [
        (
            cfg,
            records[key],
            group,
            {q["sample_id"]: targets[q["sample_id"]] for q in group},
            signature,
        )
        for key, group in groups.items()
    ]

    def consume(batches):
        for batch in batches:
            for row in batch:
                append_jsonl(checkpoint, row)
                completed[row["sample_id"]] = row
            print(
                f"[{len(completed)}/{len(questions)}] retrievals complete", flush=True
            )

    if workers == 1 or len(arguments) < 2:
        consume(map(_collection_results, arguments))
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(arguments))) as pool:
            consume(pool.map(_collection_results, arguments))
    ordered = [
        completed[q["sample_id"]] for q in questions if q["sample_id"] in completed
    ]
    write_jsonl(root / "03_retrieval/retrieval_results.jsonl", ordered)
    report = {
        "status": "COMPLETED" if len(ordered) == len(questions) else "PARTIAL",
        "questions": len(questions),
        "completed": len(ordered),
        "remaining": len(questions) - len(ordered),
        "api_calls": 0,
        "run_signature": signature,
    }
    write_json(root / "03_retrieval/retrieval_manifest.json", report)
    return report
