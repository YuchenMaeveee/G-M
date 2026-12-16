#!/usr/bin/env python3
"""Query the completed Apple FY2025 Q1 four-layer QuadGraph."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list-communities", action="store_true")
    group.add_argument("--community-id")
    group.add_argument("--document-id")
    group.add_argument("--node-id")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    stage4 = args.project_root / "07_社区层与四层整合"
    communities = read_csv(stage4 / "community_nodes.csv")
    assignments = read_csv(stage4 / "document_community_assignments.csv")
    document_edges = read_csv(stage4 / "community_document_edges.csv")
    member_edges = read_csv(stage4 / "community_member_edges.csv")
    relation_edges = read_csv(stage4 / "community_relation_edges.csv")
    nodes = read_csv(stage4 / "unified_node_registry.csv")
    edges = read_csv(stage4 / "unified_edge_registry.csv")
    summaries = read_jsonl(stage4 / "community_summaries.jsonl")
    community_by_id = {row["community_id"]: row for row in communities}
    node_by_id = {row["node_id"]: row for row in nodes}

    if args.list_communities:
        payload = [{
            "community_id": row["community_id"],
            "title_zh": row["title_zh"],
            "title_en": row["title_en"],
            "document_count": int(row["document_count"]),
            "knowledge_member_count": int(row["knowledge_member_count"]),
            "attribute_member_count": int(row["attribute_member_count"]),
            "needs_review": bool(int(row["needs_review"])),
        } for row in communities]
    elif args.community_id:
        community_id = args.community_id
        if community_id not in community_by_id:
            raise SystemExit(f"Unknown community_id: {community_id}")
        documents = [row for row in assignments if row["community_id"] == community_id]
        members = [row for row in member_edges if row["source_id"] == community_id]
        related = [row for row in relation_edges if row["source_id"] == community_id or row["target_id"] == community_id]
        payload = {
            "community": community_by_id[community_id],
            "summary": next(row for row in summaries if row["community_id"] == community_id),
            "documents": documents[: args.limit],
            "members": [{**row, "member": node_by_id.get(row["target_id"], {})} for row in members[: args.limit]],
            "related_communities": related[: args.limit],
        }
    elif args.document_id:
        document_id = args.document_id
        if document_id not in node_by_id or node_by_id[document_id]["layer"] != "DOCUMENT":
            raise SystemExit(f"Unknown document_id: {document_id}")
        assignment = next((row for row in assignments if row["document_id"] == document_id), None)
        incident = [row for row in edges if row["source_id"] == document_id or row["target_id"] == document_id]
        payload = {
            "document": node_by_id[document_id],
            "assignment": assignment,
            "community": community_by_id.get(assignment["community_id"], {}) if assignment else {},
            "incident_edges": incident[: args.limit],
        }
    else:
        node_id = args.node_id
        if node_id not in node_by_id:
            raise SystemExit(f"Unknown node_id: {node_id}")
        incident = [row for row in edges if row["source_id"] == node_id or row["target_id"] == node_id]
        payload = {"node": node_by_id[node_id], "incident_edges": incident[: args.limit]}
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
