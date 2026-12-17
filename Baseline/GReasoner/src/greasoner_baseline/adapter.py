from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from .common import (
    canonical_available_time,
    graph_paths,
    read_csv,
    selected_pairs,
    sha256_file,
    write_csv,
    write_json,
    write_jsonl,
)


def _canonical_names(search_rows: list[dict[str, str]]) -> dict[str, str]:
    bases = [str(row.get("label") or row.get("node_id") or "").strip() for row in search_rows]
    counts = Counter(bases)
    mapping: dict[str, str] = {}
    for row, base in zip(search_rows, bases, strict=True):
        node_id = str(row["node_id"])
        if not base:
            base = node_id
        mapping[node_id] = base if counts[base] == 1 else f"{base} [{node_id}]"
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Canonical node names are not unique after deterministic disambiguation")
    return mapping


def _deduplicate_exact_rows(
    rows: list[dict[str, str]], key: str
) -> tuple[list[dict[str, str]], int]:
    kept: dict[str, dict[str, str]] = {}
    duplicates = 0
    for row in rows:
        value = str(row.get(key) or "")
        if not value:
            raise ValueError(f"Missing {key} in adapted source row")
        if value in kept:
            if kept[value] != row:
                raise ValueError(f"Conflicting rows share {key}={value}")
            duplicates += 1
            continue
        kept[value] = row
    return list(kept.values()), duplicates


def _literal(value: dict[str, Any]) -> str:
    # Official v2.0.0 parses attributes with ast.literal_eval.
    return repr(value)


def prepare_indexes(
    cfg: dict[str, Any], *, limit: int | None = None, force: bool = False
) -> dict[str, Any]:
    pairs = selected_pairs(cfg)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be at least 1")
        pairs = pairs[:limit]
    output_root = Path(cfg["project"]["output_root"])
    validation_path = output_root / "01_inputs" / "input_validation.json"
    if not validation_path.exists():
        raise FileNotFoundError("Run scripts/01_validate_inputs.py before preparing indexes")
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if validation.get("status") != "PASS":
        raise RuntimeError("Input validation is not PASS; index preparation stopped")

    type_map = {str(k).upper(): str(v) for k, v in cfg["adapter"]["canonical_type_by_layer"].items()}
    records: list[dict[str, Any]] = []
    for position, (company, quarter) in enumerate(pairs, start=1):
        source = graph_paths(cfg, company, quarter)
        dataset_root = output_root / "02_indexes" / company / quarter
        stage1 = dataset_root / "processed" / "stage1"
        raw = dataset_root / "raw"
        manifest_path = dataset_root / "index_manifest.json"
        source_hashes = {
            "nodes": sha256_file(source["nodes"]),
            "edges": sha256_file(source["edges"]),
            "search": sha256_file(source["search"]),
        }
        if manifest_path.exists() and not force:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if existing.get("source_sha256") == source_hashes and existing.get("status") == "PREPARED":
                records.append({
                    "position": position,
                    "company": company,
                    "quarter": quarter,
                    "status": "SKIPPED_COMPLETE",
                    "index_root": str(dataset_root),
                })
                print(f"[{position}/{len(pairs)}] {company} {quarter}: SKIPPED_COMPLETE", flush=True)
                continue

        search_rows, exact_duplicate_node_rows = _deduplicate_exact_rows(
            read_csv(source["search"]), "node_id"
        )
        edge_rows = read_csv(source["edges"])
        name_by_id = _canonical_names(search_rows)

        nodes: list[dict[str, Any]] = []
        mapping_rows: list[dict[str, Any]] = []
        documents: dict[str, str] = {}
        for row in search_rows:
            node_id = str(row["node_id"])
            layer = str(row.get("layer") or "").upper()
            if layer not in type_map:
                raise ValueError(f"Unmapped QuadGraph layer {layer!r} in {company}/{quarter}")
            canonical_name = name_by_id[node_id]
            canonical_type = type_map[layer]
            attributes = {
                "node_id": node_id,
                "label": str(row.get("label") or ""),
                "layer": layer,
                "original_node_type": str(row.get("node_type") or ""),
                "search_text": str(row.get("search_text") or ""),
                "company_id": str(row.get("company_id") or ""),
                "quarter_id": str(row.get("quarter_id") or ""),
                "available_time": canonical_available_time(row)[0],
                "status": str(row.get("status") or ""),
                "source_table": str(row.get("source_table") or ""),
                "dataset_version": str(row.get("dataset_version") or ""),
            }
            nodes.append({"name": canonical_name, "type": canonical_type, "attributes": _literal(attributes)})
            mapping_rows.append({
                "node_id": node_id,
                "canonical_name": canonical_name,
                "canonical_type": canonical_type,
                "layer": layer,
            })
            if canonical_type == "document":
                documents[canonical_name] = attributes["search_text"]

        relation_names = sorted({str(row.get("relation_type") or "").strip() for row in edge_rows})
        if "" in relation_names:
            raise ValueError(f"Empty relation_type in {company}/{quarter}")
        relations = [
            {
                "name": name,
                "attributes": _literal({"description": name.replace("_", " ").lower()}),
            }
            for name in relation_names
        ]
        edges: list[dict[str, Any]] = []
        for row in edge_rows:
            source_id = str(row["source_id"])
            target_id = str(row["target_id"])
            if source_id not in name_by_id or target_id not in name_by_id:
                raise ValueError(f"Orphan edge {row.get('edge_id')} in {company}/{quarter}")
            attrs = {
                "edge_id": str(row.get("edge_id") or ""),
                "source_layer": str(row.get("source_layer") or ""),
                "target_layer": str(row.get("target_layer") or ""),
                "confidence": str(row.get("confidence") or ""),
                "status": str(row.get("status") or ""),
                "source_table": str(row.get("source_table") or ""),
                "dataset_version": str(row.get("dataset_version") or ""),
            }
            edges.append(
                {
                    "source": name_by_id[source_id],
                    "relation": str(row["relation_type"]),
                    "target": name_by_id[target_id],
                    "attributes": _literal(attrs),
                }
            )

        write_csv(stage1 / "nodes.csv", nodes, ["name", "type", "attributes"])
        write_csv(stage1 / "relations.csv", relations, ["name", "attributes"])
        write_csv(stage1 / "edges.csv", edges, ["source", "relation", "target", "attributes"])
        write_json(raw / "documents.json", documents)
        write_jsonl(dataset_root / "node_mapping.jsonl", mapping_rows)
        manifest = {
            "status": "PREPARED",
            "baseline": cfg["experiment"]["baseline"],
            "data_policy": cfg["adapter"]["data_policy"],
            "text_transformation": cfg["adapter"]["text_transformation"],
            "company": company,
            "quarter": quarter,
            "source_graph_root": str(source["root"]),
            "source_sha256": source_hashes,
            "nodes": len(nodes),
            "edges": len(edges),
            "relations": len(relations),
            "documents": len(documents),
            "exact_duplicate_node_rows_normalized": exact_duplicate_node_rows,
            "canonical_type_counts": dict(Counter(row["type"] for row in nodes)),
            "stage1_root": str(stage1),
        }
        write_json(manifest_path, manifest)
        records.append({"position": position, **manifest, "index_root": str(dataset_root)})
        print(
            f"[{position}/{len(pairs)}] {company} {quarter}: PREPARED "
            f"nodes={len(nodes)} edges={len(edges)}",
            flush=True,
        )

    result = {
        "status": "PREPARED",
        "selected": len(pairs),
        "prepared": sum(row.get("status") == "PREPARED" for row in records),
        "skipped_complete": sum(row.get("status") == "SKIPPED_COMPLETE" for row in records),
        "records": records,
    }
    write_json(output_root / "02_indexes" / "preparation_manifest.json", result)
    return result

