from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import read_jsonl, write_json, write_jsonl
from .global_query import RETRIEVAL_METHOD, aggregate_usage, load_query_manifest


def materialize_predictions(cfg: dict[str, Any]) -> dict[str, Any]:
    root = Path(cfg["project"]["output_root"])
    checkpoint_path = root / "03_retrieval" / "global_search_checkpoint.jsonl"
    prediction_dir = root / "05_predictions"
    manifest = load_query_manifest(cfg)
    checkpoint_rows = read_jsonl(checkpoint_path) if checkpoint_path.exists() else []
    checkpoint_by_id = {
        str(row["sample_id"]): row
        for row in checkpoint_rows
        if row.get("status") == "OK"
    }
    if len(checkpoint_by_id) != sum(row.get("status") == "OK" for row in checkpoint_rows):
        raise ValueError("Checkpoint contains duplicate successful sample_id values")

    ordered = [
        checkpoint_by_id[row["sample_id"]]
        for row in manifest
        if row["sample_id"] in checkpoint_by_id
    ]
    raw_rows = [
        {
            "sample_id": row["sample_id"],
            "company": row["company"],
            "source_quarter": row["source_quarter"],
            "question_id": row.get("question_id"),
            "prompt_version": row["prompt_version"],
            "retrieval_method": row["retrieval_method"],
            "query_method": row["query_method"],
            "community_level": row["community_level"],
            "dynamic_community_selection": row["dynamic_community_selection"],
            "model_id": row["model_id"],
            "usage": row["usage"],
            "response": row["response"],
        }
        for row in ordered
    ]
    parsed_rows: list[dict[str, Any]] = []
    for row in ordered:
        parsed_rows.append(
            {
                "sample_id": row["sample_id"],
                "company": row["company"],
                "source_quarter": row["source_quarter"],
                "question_id": row.get("question_id"),
                "prompt_version": row["prompt_version"],
                "retrieval_method": row["retrieval_method"],
                "parse_status": row["parse_status"],
                **(row.get("parsed") or {}),
            }
        )

    write_jsonl(prediction_dir / "raw_generations.jsonl", raw_rows)
    write_jsonl(prediction_dir / "parsed_predictions.jsonl", parsed_rows)
    parse_failures = sum(
        row["parse_status"] not in {"OK", "REPAIRED_JSON"} for row in parsed_rows
    )
    expected = int(cfg["experiment"]["expected_total_questions"])
    result = {
        "status": "COMPLETED" if len(parsed_rows) == expected else "PARTIAL",
        "baseline": "GraphRAGMS",
        "retrieval_method": RETRIEVAL_METHOD,
        "execution_mode": "GraphRAG_global_map_reduce",
        "model_id": cfg["answer_model"]["model_id"],
        "temperature": cfg["answer_model"].get("temperature", 0),
        "community_level": cfg["global_query"]["community_level"],
        "dynamic_community_selection": cfg["global_query"].get(
            "dynamic_community_selection", False
        ),
        "queries": expected,
        "predictions": len(parsed_rows),
        "remaining": expected - len(parsed_rows),
        "parse_failures": parse_failures,
        "usage": aggregate_usage(ordered),
        "checkpoint_path": str(checkpoint_path),
    }
    write_json(prediction_dir / "prediction_manifest.json", result)
    return result
