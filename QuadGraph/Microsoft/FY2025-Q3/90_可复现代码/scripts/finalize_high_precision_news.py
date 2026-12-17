from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(r"D:\G-M\outputs\Microsoft_QuadGraph\FY2025_Q3")
FILTER_SCRIPT = PROJECT_ROOT / "90_可复现代码" / "scripts" / "filter_quarter_news.py"
FILTER_CONFIG = PROJECT_ROOT / "00_配置与说明" / "news_filter_config.json"
SELECTION_CONFIG = PROJECT_ROOT / "00_配置与说明" / "high_precision_selection_config.json"
RAW_INPUT = Path(
    r"D:\G-M\outputs\Apple_Microsoft_news_2020_2025\Microsoft_Corporation_news.jsonl.gz"
)
CANDIDATES = PROJECT_ROOT / "03_审计与溯源" / "自动筛选中间结果" / "04_候选筛选" / "news_candidates.jsonl"
FILTER_SUMMARY = PROJECT_ROOT / "03_审计与溯源" / "自动筛选中间结果" / "07_审计报告" / "filter_summary.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, set)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, bool):
        return int(value)
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for row in rows:
            for key in row:
                if key not in fields:
                    fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key, "")) for key in fields})


def load_filter_module():
    spec = importlib.util.spec_from_file_location("microsoft_news_filter", FILTER_SCRIPT)
    if not spec or not spec.loader:
        raise RuntimeError(f"Cannot import filter module: {FILTER_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def drop_reason(row: dict[str, Any]) -> str:
    noise = set(row.get("noise_types") or [])
    if "INSTITUTIONAL_HOLDINGS" in noise:
        return "INSTITUTIONAL_HOLDINGS_NOT_A_MICROSOFT_CORPORATE_EVENT"
    if noise.intersection({"STOCK_COMMENTARY", "PRODUCT_REVIEW", "HOW_TO", "DEAL_OR_DISCOUNT"}):
        return "CONSUMER_GUIDE_STOCK_COMMENTARY_OR_LOW_MATERIALITY"
    if row.get("source_class") == "LOW_INDEPENDENCE":
        return "LOW_INDEPENDENCE_MARKET_REPORT_OR_PROMOTIONAL_CONTENT"
    if not (row.get("title_direct_company") or row.get("title_product")):
        return "INDIRECT_OR_INCIDENTAL_MICROSOFT_MENTION"
    if row.get("assertion_status") == "RUMOR":
        return "SPECULATIVE_OR_UNVERIFIED_FORWARD_LOOKING_CONTENT"
    return "LOW_INCREMENTAL_INFORMATION_OR_EVENT_REDUNDANCY"


def run(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    filter_config = json.loads(FILTER_CONFIG.read_text(encoding="utf-8"))
    selection_config = json.loads(SELECTION_CONFIG.read_text(encoding="utf-8"))
    filter_summary = json.loads(FILTER_SUMMARY.read_text(encoding="utf-8"))
    rows = load_jsonl(CANDIDATES)
    by_id = {row["raw_news_id"]: row for row in rows}
    selected_ids = list(selection_config["selected_raw_news_ids"])
    missing = [raw_id for raw_id in selected_ids if raw_id not in by_id]
    if missing:
        raise ValueError(f"Selected raw IDs missing from candidate ledger: {missing}")
    selected_rows = sorted(
        (by_id[raw_id] for raw_id in selected_ids),
        key=lambda row: (row["date"], row["title"], row["raw_news_id"]),
    )
    if any(row.get("selection_status") == "DUPLICATE" for row in selected_rows):
        raise ValueError("A selected row is a non-representative near duplicate.")

    filter_module = load_filter_module()
    finalized_at = utc_now()
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    for row in selected_rows:
        node = filter_module.build_formal_node(row, filter_config, RAW_INPUT)
        node.update(
            {
                "dataset_version": selection_config["dataset_version"],
                "selection_status": "FINAL_KEEP_HIGH_PRECISION",
                "review_status": "MODEL_ASSISTED_SEMANTIC_SELECTION_PENDING_OPTIONAL_HUMAN_SPOT_CHECK",
                "selection_basis": "DIRECT_MICROSOFT_EVENT_OR_MATERIAL_BUSINESS_IMPACT",
                "relevance_tier": "EXTREME",
                "fact_verification_required": bool(
                    row.get("assertion_status") == "RUMOR" or row.get("open_event_flag")
                ),
                "finalized_at_utc": finalized_at,
            }
        )
        nodes.append(node)
        for edge in filter_module.build_candidate_edges(node, row, filter_config):
            edge.update(
                {
                    "dataset_version": selection_config["dataset_version"],
                    "selection_status": "FINAL_KEEP_HIGH_PRECISION",
                }
            )
            edges.append(edge)

    selected_set = set(selected_ids)
    review_pool = [
        row
        for row in rows
        if row.get("selection_status") in {"AUTO_KEEP", "REVIEW"}
        or row.get("raw_news_id") in selected_set
    ]
    decisions = []
    for index, row in enumerate(sorted(review_pool, key=lambda item: (item["date"], item["title"])), 1):
        keep = row["raw_news_id"] in selected_set
        decisions.append(
            {
                "review_index": index,
                "raw_news_id": row["raw_news_id"],
                "publication_date": row["date"],
                "title": row["title"],
                "source": row.get("source", ""),
                "source_class": row.get("source_class", ""),
                "local_filter_status": row.get("selection_status", ""),
                "local_filter_score": row.get("local_filter_score", ""),
                "candidate_event_types": row.get("known_event_types", []),
                "noise_types": row.get("noise_types", []),
                "decision": "KEEP_HIGH_PRECISION" if keep else "DROP",
                "decision_reason": (
                    "DIRECT_MICROSOFT_EVENT_OR_MATERIAL_BUSINESS_IMPACT"
                    if keep
                    else drop_reason(row)
                ),
            }
        )

    final_dir = project_root / "01_最终新闻节点"
    next_dir = project_root / "02_后续知识抽取"
    audit_dir = project_root / "03_审计与溯源"
    node_jsonl = final_dir / "microsoft_fy2025_q3_news_nodes.jsonl"
    node_csv = final_dir / "microsoft_fy2025_q3_news_nodes.csv"
    edge_csv = next_dir / "news_relation_candidates.csv"
    write_jsonl(node_jsonl, nodes)
    write_csv(node_csv, nodes)
    write_csv(edge_csv, edges)
    write_csv(audit_dir / "high_precision_selection_decisions.csv", decisions)

    pre_nodes = [
        filter_module.build_formal_node(row, filter_config, RAW_INPUT)
        for row in review_pool
        if row.get("selection_status") != "DUPLICATE"
    ]
    write_jsonl(audit_dir / "pre_high_precision_candidate_nodes.jsonl", pre_nodes)
    write_csv(audit_dir / "pre_high_precision_candidate_nodes.csv", pre_nodes)

    event_counts = Counter(
        event_type for row in selected_rows for event_type in row.get("known_event_types", [])
    )
    source_counts = Counter(row.get("source", "") for row in selected_rows)
    decision_counts = Counter(row["decision_reason"] for row in decisions if row["decision"] == "DROP")
    summary = {
        "schema_version": "1.0.0",
        "dataset_version": selection_config["dataset_version"],
        "finalized_at_utc": finalized_at,
        "quarter_id": filter_config["graph"]["quarter_id"],
        "news_period_start": filter_config["graph"]["period_start"],
        "news_period_end": filter_config["graph"]["period_end"],
        "disclosure_date": filter_config["graph"]["graph_as_of"],
        "news_temporal_scope": filter_config["graph"]["news_temporal_scope"],
        "raw_input_rows": filter_summary["input"]["rows"],
        "quarter_scoped_rows": filter_summary["counts"]["scoped_rows"],
        "automated_auto_keep": filter_summary["counts"]["selection_status"].get("AUTO_KEEP", 0),
        "automated_review": filter_summary["counts"]["selection_status"].get("REVIEW", 0),
        "semantic_review_pool": len(review_pool),
        "authoritative_node_count": len(nodes),
        "relation_candidate_count": len(edges),
        "retained_min_date": min(node["publication_date"] for node in nodes),
        "retained_max_date": max(node["publication_date"] for node in nodes),
        "selected_source_counts": dict(sorted(source_counts.items())),
        "selected_event_type_counts": dict(sorted(event_counts.items())),
        "drop_reason_counts": dict(sorted(decision_counts.items())),
        "quality_checks": {
            "selected_raw_ids_all_found": not missing,
            "node_ids_unique": len({node["node_id"] for node in nodes}) == len(nodes),
            "all_nodes_inside_fiscal_period": all(
                filter_config["graph"]["period_start"] <= node["publication_date"] <= filter_config["graph"]["period_end"]
                for node in nodes
            ),
            "no_nonrepresentative_duplicate_selected": all(
                row.get("selection_status") != "DUPLICATE" for row in selected_rows
            ),
            "all_nodes_have_about_company_edge": all(
                any(edge["source_node_id"] == node["node_id"] and edge["relation"] == "ABOUT_COMPANY" for edge in edges)
                for node in nodes
            ),
        },
        "status": "HIGH_PRECISION_FINAL_FOR_AVAILABLE_LOCAL_CORPUS_PENDING_OPTIONAL_HUMAN_SPOT_CHECK",
        "note": "The final count is evidence-driven; low-relevance records were not added to reach an arbitrary quota.",
    }
    write_json(audit_dir / "final_news_summary.json", summary)
    manifest_paths = [
        FILTER_SCRIPT,
        Path(__file__).resolve(),
        FILTER_CONFIG,
        SELECTION_CONFIG,
        RAW_INPUT,
        CANDIDATES,
        node_jsonl,
        node_csv,
        edge_csv,
        audit_dir / "high_precision_selection_decisions.csv",
        audit_dir / "final_news_summary.json",
    ]
    manifest = {
        "schema_version": "1.0.0",
        "dataset_version": selection_config["dataset_version"],
        "generated_at_utc": finalized_at,
        "files": [
            {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in manifest_paths
        ],
    }
    write_json(audit_dir / "finalization_manifest.json", manifest)

    final_dir.joinpath("README.md").write_text(
        "# Microsoft FY2025 Q3 最终新闻节点\n\n"
        f"正式节点数：{len(nodes)}。新闻窗口严格限定为 2025-01-01 至 2025-03-31。\n\n"
        "JSONL 保留完整正文和溯源字段；CSV 便于人工查看。候选关系仅供后续知识抽取，尚不是规范知识图谱边。\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Finalize high-precision Microsoft FY2025 Q3 news nodes.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    summary = run(args.project_root)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
