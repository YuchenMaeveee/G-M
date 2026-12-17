from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path
from typing import Any

from .common import (
    canonical_available_time,
    graph_paths,
    is_available_by,
    read_csv,
    read_json,
    read_jsonl,
    selected_pairs,
    sha256_file,
    write_json,
    write_jsonl,
)


def metadata_path(cfg: dict[str, Any]) -> Path:
    return Path(cfg["project"]["output_root"]) / "00_config" / "node_available_times.jsonl"


def export_source_times(cfg: dict[str, Any]) -> dict[str, Any]:
    """Freeze source availability without changing the already queried graph."""
    root = Path(cfg["project"]["output_root"])
    questions = read_jsonl(root / "01_inputs" / "questions.jsonl")
    cutoffs: dict[tuple[str, str], str] = {}
    for question in questions:
        key = (str(question["company"]), str(question["source_quarter"]))
        cutoff = str(question["information_cutoff"])
        if key in cutoffs and cutoffs[key] != cutoff:
            raise ValueError(f"Conflicting information cutoffs for {key}")
        cutoffs[key] = cutoff

    exported: list[dict[str, str]] = []
    collections: list[dict[str, Any]] = []
    fields: Counter[str] = Counter()
    for company, quarter in selected_pairs(cfg):
        key = (company, quarter)
        cutoff = cutoffs[key]
        index_root = root / "02_indexes" / company / quarter
        index_manifest = read_json(index_root / "index_manifest.json")
        search_path = graph_paths(cfg, company, quarter)["search"]
        search_hash = sha256_file(search_path)
        if search_hash != index_manifest["source_sha256"]["search"]:
            raise ValueError(f"Search source changed since indexing: {company}/{quarter}")

        expected_ids = {row["node_id"] for row in read_jsonl(index_root / "node_mapping.jsonl")}
        source_by_id: dict[str, dict[str, str]] = {}
        for row in read_csv(search_path):
            node_id = str(row["node_id"])
            if node_id in source_by_id:
                if source_by_id[node_id] != row:
                    raise ValueError(f"Conflicting source rows for {company}/{quarter}/{node_id}")
                continue
            source_by_id[node_id] = row
        if set(source_by_id) != expected_ids:
            raise ValueError(f"Indexed node IDs differ from source search index: {company}/{quarter}")

        for node_id, source in source_by_id.items():
            available_time, field = canonical_available_time(source)
            if not is_available_by(available_time, cutoff):
                raise ValueError(f"Future node in source: {company}/{quarter}/{node_id}")
            exported.append(
                {
                    "company": company,
                    "source_quarter": quarter,
                    "node_id": node_id,
                    "available_time": available_time,
                    "source_field": field,
                    "temporal_basis": str(source.get("temporal_basis") or ""),
                }
            )
            fields[field] += 1
        collections.append(
            {
                "company": company,
                "quarter": quarter,
                "nodes": len(source_by_id),
                "source_search_sha256": search_hash,
                "information_cutoff": cutoff,
            }
        )

    path = metadata_path(cfg)
    write_jsonl(path, exported)
    manifest = {
        "status": "EXPORTED",
        "path": str(path),
        "sha256": sha256_file(path),
        "nodes": len(exported),
        "collections": collections,
        "source_fields": dict(fields),
        "model_calls": 0,
    }
    write_json(path.with_name("node_available_times_manifest.json"), manifest)
    return manifest


def load_source_times(cfg: dict[str, Any]) -> dict[tuple[str, str, str], str]:
    path = metadata_path(cfg)
    if not path.exists():
        return {}
    manifest_path = path.with_name("node_available_times_manifest.json")
    manifest = read_json(manifest_path)
    if sha256_file(path) != manifest["sha256"]:
        raise ValueError(f"Temporal metadata hash mismatch: {path}")
    times: dict[tuple[str, str, str], str] = {}
    for row in read_jsonl(path):
        key = (str(row["company"]), str(row["source_quarter"]), str(row["node_id"]))
        if key in times:
            raise ValueError(f"Duplicate node availability metadata: {key}")
        times[key] = str(row["available_time"])
    if len(times) != int(manifest["nodes"]):
        raise ValueError("Temporal metadata node count differs from manifest")
    return times


def _without_times(row: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(row)
    for evidence in result.get("retrieved", []):
        evidence.pop("available_time", None)
    return result


def _repair_rows(
    rows: list[dict[str, Any]], times: dict[tuple[str, str, str], str]
) -> tuple[list[dict[str, Any]], int]:
    repaired = copy.deepcopy(rows)
    changes = 0
    for row in repaired:
        company = str(row["company"])
        quarter = str(row["source_quarter"])
        for evidence in row.get("retrieved", []):
            key = (company, quarter, str(evidence["node_id"]))
            if key not in times:
                raise ValueError(f"Retrieved node has no frozen source timestamp: {key}")
            source_time = times[key]
            current = str(evidence.get("available_time") or "").strip()
            if current and current != source_time:
                raise ValueError(f"Retrieved timestamp conflicts with source: {key}")
            if not is_available_by(source_time, row["information_cutoff"]):
                raise ValueError(f"Future evidence: {key}")
            if not current:
                evidence["available_time"] = source_time
                changes += 1
    if [_without_times(row) for row in repaired] != [_without_times(row) for row in rows]:
        raise AssertionError("Repair changed a field other than available_time")
    return repaired, changes


def repair_retrieval_times(cfg: dict[str, Any]) -> dict[str, Any]:
    """Repair only exported timestamps; preserve rankings, scores, and model output."""
    root = Path(cfg["project"]["output_root"])
    if (root / "05_predictions" / "direct_checkpoint.jsonl").exists():
        raise RuntimeError("Answers already started; stop and review prompt provenance before repair")
    times = load_source_times(cfg)
    if not times:
        raise FileNotFoundError(f"Export and transfer {metadata_path(cfg)} first")

    checkpoint_path = root / "03_retrieval" / "greasoner_checkpoint.jsonl"
    results_path = root / "03_retrieval" / "retrieval_results.jsonl"
    checkpoint = read_jsonl(checkpoint_path)
    results = read_jsonl(results_path)
    expected = int(cfg["experiment"]["expected_total_questions"])
    for name, rows in (("checkpoint", checkpoint), ("results", results)):
        ids = [str(row["sample_id"]) for row in rows]
        if len(rows) != expected or len(set(ids)) != expected:
            raise ValueError(f"{name} must have {expected} unique questions")
    checkpoint_by_id = {str(row["sample_id"]): row for row in checkpoint}
    results_by_id = {str(row["sample_id"]): row for row in results}
    if set(checkpoint_by_id) != set(results_by_id):
        raise ValueError("Checkpoint and result sample IDs differ")
    for sample_id in checkpoint_by_id:
        if _without_times(checkpoint_by_id[sample_id]) != _without_times(results_by_id[sample_id]):
            raise ValueError(f"Checkpoint and retrieval result differ for {sample_id}")

    fixed_checkpoint, checkpoint_changes = _repair_rows(checkpoint, times)
    fixed_results, result_changes = _repair_rows(results, times)
    if checkpoint_changes != result_changes:
        raise ValueError("Checkpoint and result timestamp repair counts differ")

    before = {"checkpoint": sha256_file(checkpoint_path), "results": sha256_file(results_path)}
    write_jsonl(checkpoint_path, fixed_checkpoint)
    write_jsonl(results_path, fixed_results)
    after = {"checkpoint": sha256_file(checkpoint_path), "results": sha256_file(results_path)}
    report = {
        "status": "REPAIRED" if checkpoint_changes else "ALREADY_VALID",
        "questions": expected,
        "repaired_evidence_per_file": checkpoint_changes,
        "future_evidence": 0,
        "fields_changed": ["retrieved[].available_time"],
        "model_calls": 0,
        "source_metadata_sha256": sha256_file(metadata_path(cfg)),
        "before_sha256": before,
        "after_sha256": after,
        "prompts_must_be_rebuilt": (root / "04_prompts" / "prompts.jsonl").exists(),
    }
    write_json(root / "03_retrieval" / "timestamp_repair_manifest.json", report)
    return report
