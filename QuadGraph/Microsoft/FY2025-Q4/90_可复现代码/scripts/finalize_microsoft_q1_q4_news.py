from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


OUTPUTS = Path(r"D:\G-M\outputs")
SOURCE_NEWS = OUTPUTS / "Apple_Microsoft_news_2020_2025" / "Microsoft_Corporation_news.jsonl.gz"
FILTER_SCRIPT = (
    OUTPUTS / "Microsoft_QuadGraph" / "FY2025_Q3" / "90_可复现代码" / "scripts" / "filter_quarter_news.py"
)


# The lists below are an auditable event-level curation result.  IDs are stable
# hashes assigned by filter_quarter_news.py, so reruns do not depend on row order.
SELECTIONS: dict[str, dict[str, str]] = {
    "Q1": {
        "RAWNEWS:MSFT:4b0aa1b31f7f44e305dc": "EMPLOYMENT_LEGAL_SETTLEMENT",
        "RAWNEWS:MSFT:185527a93acbff55a2bd": "CARBON_CREDIT_AGREEMENT",
        "RAWNEWS:MSFT:82217bdddc2dfd14ef08": "OPENAI_BOARD_GOVERNANCE",
        "RAWNEWS:MSFT:fdbc53993550c881bdb1": "G42_REGULATORY_SCRUTINY",
        "RAWNEWS:MSFT:6fa9ee07df3d354974c9": "INFLECTION_UK_PROBE",
        "RAWNEWS:MSFT:1a8cf7356d538894ef0c": "GLOBAL_SERVICE_OUTAGE",
        "RAWNEWS:MSFT:dadd695a8dfc92f405d3": "LINKEDIN_AI_PRODUCT_STRATEGY",
        "RAWNEWS:MSFT:0fe015d18c4dd0e60fb2": "XBOX_CARD_PARTNERSHIP",
        "RAWNEWS:MSFT:2861c2a59fe1ecc3f1e0": "LINKEDIN_ADVERTISER_SETTLEMENT",
        "RAWNEWS:MSFT:9cd4415b3e2309ee8e95": "AI_CAPEX_EXPECTATIONS",
        "RAWNEWS:MSFT:7db6836d32f226c53b84": "FY2024_Q4_RESULTS_CLOUD_GROWTH",
        "RAWNEWS:MSFT:90cecc077aa644846bb8": "FY2024_Q4_RESULTS_CORROBORATION",
        "RAWNEWS:MSFT:15ed330602003bc8cd79": "AI_INVESTMENT_OUTLOOK",
        "RAWNEWS:MSFT:0dbc66e292f94ec261aa": "OPENAI_COMPETITOR_DISCLOSURE",
        "RAWNEWS:MSFT:ee9d0a90ff2ae8525769": "AI_PARTNERSHIP_DIVERSIFICATION",
        "RAWNEWS:MSFT:ff0dd52cdf1fa9191766": "ELECTION_CYBERSECURITY_REPORT",
        "RAWNEWS:MSFT:d9eb4f8cdd79fc3eabee": "SEGMENT_REPORTING_CHANGE",
        "RAWNEWS:MSFT:e7411b3de0b9bdb85883": "WINDOWS_SECURITY_OVERHAUL",
        "RAWNEWS:MSFT:8e748ba5da5181a14fa1": "AI_PC_COMPATIBILITY_RISK",
        "RAWNEWS:MSFT:5002d06508b679bffa43": "INFLECTION_UK_CLEARANCE",
        "RAWNEWS:MSFT:938711c942dbfd909691": "AI_CHIP_EXPORT_CONTROLS",
        "RAWNEWS:MSFT:06735baf48b28d414c9c": "SHARE_REPURCHASE_AUTHORIZATION",
        "RAWNEWS:MSFT:092593e951369fe11e96": "AI_INFRASTRUCTURE_FUND",
        "RAWNEWS:MSFT:ebacba86ac1fc65ce00f": "THREE_MILE_ISLAND_POWER_AGREEMENT",
        "RAWNEWS:MSFT:cf01288c6d7af7c31608": "THREE_MILE_ISLAND_PERMIT_RISK",
        "RAWNEWS:MSFT:991bde96077e6adec2e2": "MEXICO_AI_CLOUD_INVESTMENT",
        "RAWNEWS:MSFT:87c4652dbaf6b4e62d9e": "EU_CLOUD_COMPETITION_COMPLAINT",
        "RAWNEWS:MSFT:a0e31b9887492358355f": "BRAZIL_AI_CLOUD_INVESTMENT",
        "RAWNEWS:MSFT:618fb383ab62a7d37a8d": "GERMANY_ANTITRUST_SCRUTINY",
        "RAWNEWS:MSFT:28f9e9aa49a82868e3bf": "ITALY_AI_CLOUD_INVESTMENT",
        "RAWNEWS:MSFT:d4bcdc7bffe4439a83d2": "UK_INDUSTRIAL_COUNCIL_APPOINTMENT",
        "RAWNEWS:MSFT:83b21b49ce54805add6f": "GENAI_EXECUTIVE_DEPARTURE",
        "RAWNEWS:MSFT:c6c176547176282755ea": "AI_AGENT_PLATFORM_LAUNCH",
        "RAWNEWS:MSFT:3ba1f8d3e305bee98a69": "LINKEDIN_PRIVACY_FINE",
        "RAWNEWS:MSFT:14c20133b00daa7790d0": "CALL_OF_DUTY_RELEASE",
        "RAWNEWS:MSFT:b75e02d3ff7b4d9454a4": "GOOGLE_CLOUD_COMPETITION_DISPUTE",
        "RAWNEWS:MSFT:70d7be95617b935dbea1": "FY2025_Q1_RESULTS",
        "RAWNEWS:MSFT:4d2f160a12c63ef96b91": "FY2025_Q2_GUIDANCE_REACTION",
        "RAWNEWS:MSFT:e4e136c97401037945f0": "AI_SPENDING_REACTION",
    },
    "Q4": {
        "RAWNEWS:MSFT:5455ce369a3be8af541a": "DATA_CENTER_DEPLOYMENT_SLOWDOWN",
        "RAWNEWS:MSFT:aa58bdfe4a98556f523e": "EMPLOYEE_PROTEST_DISMISSALS",
        "RAWNEWS:MSFT:29f4275ce054b1d39e48": "CARBON_REMOVAL_AGREEMENT",
        "RAWNEWS:MSFT:d4aaeaa4ce268187ca9b": "WINDOWS_RECALL_ROLLOUT",
        "RAWNEWS:MSFT:aac6a85f2bdc15ca6fd8": "SURFACE_AI_DEVICE_LAUNCH",
        "RAWNEWS:MSFT:4dd296cb75f7aa2ccb66": "AZURE_OPENAI_MODEL_EXPANSION",
        "RAWNEWS:MSFT:b92e5e16a2b81c004fcc": "OPENAI_REVENUE_SHARING_NEGOTIATION",
        "RAWNEWS:MSFT:c7c55f833ed05e7eae4f": "OPENAI_COMPETITIVE_TENSION",
        "RAWNEWS:MSFT:ceb59aea0235b935fbe7": "ACTIVISION_FTC_APPEAL",
        "RAWNEWS:MSFT:155cbd28513854e10178": "MAY_WORKFORCE_REDUCTION",
        "RAWNEWS:MSFT:ee8cdb869fa904bb91ad": "LAYOFF_ROLE_COMPOSITION",
        "RAWNEWS:MSFT:527c68c5e8c009c1b8f7": "EU_DIGITAL_RULES_COMMITMENT",
        "RAWNEWS:MSFT:7859b9c922f9d175e119": "XAI_AZURE_PARTNERSHIP",
        "RAWNEWS:MSFT:d5741f275bcb31db7807": "BUILD_AI_AGENT_ANNOUNCEMENTS",
        "RAWNEWS:MSFT:8f57f5f43f38b7678797": "AZURE_AI_FOUNDRY_UPDATE",
        "RAWNEWS:MSFT:37e80a9f7ab70c024147": "LINKEDIN_CEO_ROLE_EXPANSION",
        "RAWNEWS:MSFT:a2a2e9dda398816c6531": "EUROPE_CYBERSECURITY_PROGRAM",
        "RAWNEWS:MSFT:5ed28c4778bc0129639b": "SKYPE_SERVICE_RETIREMENT",
        "RAWNEWS:MSFT:b7c72bb2458abeeb09f5": "JULY_WORKFORCE_REDUCTION",
        "RAWNEWS:MSFT:6b6f159b7638b4042990": "PAKISTAN_LOCAL_OPERATIONS_EXIT",
        "RAWNEWS:MSFT:1880056d23c0ad0aa926": "AI_TEACHER_TRAINING_FUND",
        "RAWNEWS:MSFT:30f22977bc55f877c337": "AI_PRODUCTIVITY_COST_SAVINGS",
        "RAWNEWS:MSFT:f8f72f9377980be97f2d": "MOVIES_TV_STORE_CLOSURE",
        "RAWNEWS:MSFT:07fce4d47d19b4a8c303": "PENTAGON_CHINA_ENGINEER_POLICY",
        "RAWNEWS:MSFT:ed5b6261da3ae0bc2918": "SHAREPOINT_CHINESE_THREAT_ACTORS",
        "RAWNEWS:MSFT:ba1b39f4fbb578e9f612": "SHAREPOINT_SECURITY_SUPPORT_RISK",
        "RAWNEWS:MSFT:a05e6d51467503b58223": "NAYARA_SERVICE_SUSPENSION_LAWSUIT",
        "RAWNEWS:MSFT:1d69118be601b2bff3fa": "EDGE_COPILOT_MODE_LAUNCH",
        "RAWNEWS:MSFT:52a4a0cfd90ad4c9f5be": "OPENAI_TECH_ACCESS_NEGOTIATION",
        "RAWNEWS:MSFT:51fba8490852d2cb8e7d": "BRAZIL_EDGE_ANTITRUST_COMPLAINT",
        "RAWNEWS:MSFT:17703fb6f5ff4daa0188": "FY2025_Q4_RESULTS",
        "RAWNEWS:MSFT:12c8d9fe8c2298f80775": "FY2025_Q4_SEGMENT_RESULTS",
        "RAWNEWS:MSFT:6bec3652a2eb253c56dc": "FY2025_Q4_GAMING_RESULTS",
        "RAWNEWS:MSFT:5169c976f0e602713cc5": "FY2026_Q1_CAPEX_GUIDANCE",
        "RAWNEWS:MSFT:630daa0979a7062a4d0c": "WORKFORCE_COMPOSITION_DISCLOSURE",
        "RAWNEWS:MSFT:85680ca7cb804c7498c1": "MARKET_CAP_MILESTONE",
        "RAWNEWS:MSFT:d3376308c1ca62edf333": "LINKEDIN_ENGAGEMENT_DISCLOSURE",
    },
}


SPECS = {
    "Q1": {
        "project": OUTPUTS / "Microsoft_QuadGraph" / "FY2025_Q1",
        "period_start": "2024-07-01", "period_end": "2024-09-30", "as_of": "2024-10-31",
        "quarter_id": "MICROSOFT_FY2025_Q1", "next_quarter": "MICROSOFT_FY2025_Q2",
    },
    "Q4": {
        "project": OUTPUTS / "Microsoft_QuadGraph" / "FY2025_Q4",
        "period_start": "2025-04-01", "period_end": "2025-06-30", "as_of": "2025-07-31",
        "quarter_id": "MICROSOFT_FY2025_Q4", "next_quarter": "MICROSOFT_FY2026_Q1",
    },
}


def load_filter_module() -> Any:
    spec = importlib.util.spec_from_file_location("microsoft_filter", FILTER_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {FILTER_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row}) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(row.get(k), ensure_ascii=False) if isinstance(row.get(k), (dict, list)) else row.get(k, "") for k in fields})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def temporal_role(day: str, period_end: str, as_of: str) -> str:
    if day <= period_end:
        return "IN_FISCAL_QUARTER"
    if day == as_of:
        return "DISCLOSURE_DAY"
    return "POST_QUARTER_PRE_DISCLOSURE"


def finalize(quarter: str, module: Any) -> dict[str, Any]:
    spec = SPECS[quarter]
    project: Path = spec["project"]
    config_path = project / "00_配置与说明" / "news_filter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    candidate_path = project / "03_审计与溯源" / "自动筛选中间结果" / "04_候选筛选" / "news_candidates.jsonl"
    candidates = read_jsonl(candidate_path)
    by_id = {row["raw_news_id"]: row for row in candidates}
    missing = sorted(set(SELECTIONS[quarter]) - set(by_id))
    if missing:
        raise ValueError(f"{quarter}: selected IDs missing from candidate file: {missing}")

    finalized_at = datetime.now(timezone.utc).isoformat()
    version = f"microsoft_fy2025_{quarter.lower()}_news_disclosure_aligned_v1.0"
    nodes: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    for raw_id, topic in SELECTIONS[quarter].items():
        source = by_id[raw_id]
        node = module.build_formal_node(source, config, SOURCE_NEWS)
        role = temporal_role(node["publication_date"], spec["period_end"], spec["as_of"])
        node.update({
            "quarter_id": spec["quarter_id"],
            "quarter_membership": spec["quarter_id"],
            "primary_fiscal_quarter": spec["quarter_id"] if role == "IN_FISCAL_QUARTER" else spec["next_quarter"],
            "temporal_role": role,
            "eligible_for_quarter_training": role == "IN_FISCAL_QUARTER",
            "graph_as_of": spec["as_of"],
            "news_temporal_scope": "FISCAL_START_TO_DISCLOSURE_DATE",
            "dataset_version": version,
            "selection_status": "FINAL_KEEP_HIGH_PRECISION",
            "selection_basis": f"MATERIAL_EVENT:{topic}",
            "review_status": "MODEL_ASSISTED_SELECTION_PENDING_OPTIONAL_HUMAN_SPOT_CHECK",
            "finalized_at_utc": finalized_at,
        })
        nodes.append(node)
        decisions.append({
            "raw_news_id": raw_id, "node_id": node["node_id"], "publication_date": node["publication_date"],
            "source": node["source"], "title": node["title"], "temporal_role": role,
            "selection_basis": f"MATERIAL_EVENT:{topic}", "original_filter_status": source.get("selection_status", ""),
            "local_filter_score": source.get("local_filter_score", ""),
        })

    nodes.sort(key=lambda row: (row["publication_date"], row.get("publication_datetime", ""), row["node_id"]))
    edges = [edge for node in nodes for edge in module.build_candidate_edges(node, by_id[node["raw_news_id"]], config)]
    for edge in edges:
        edge.update({"dataset_version": version, "selection_status": "FINAL_KEEP_HIGH_PRECISION"})

    base = f"microsoft_fy2025_{quarter.lower()}_news_nodes"
    final_dir = project / "01_最终新闻节点"
    audit_dir = project / "03_审计与溯源"
    write_jsonl(final_dir / f"{base}.jsonl", nodes)
    write_csv(final_dir / f"{base}.csv", nodes)
    write_csv(project / "02_后续知识抽取" / "news_relation_candidates.csv", edges)
    write_csv(audit_dir / "high_precision_selection_decisions.csv", decisions)

    roles = Counter(row["temporal_role"] for row in nodes)
    sources = Counter(row["source"] for row in nodes)
    checks = {
        "selected_count_quality_first_minimum_30": len(nodes) >= 30,
        "node_ids_unique": len({row["node_id"] for row in nodes}) == len(nodes),
        "raw_news_ids_unique": len({row["raw_news_id"] for row in nodes}) == len(nodes),
        "no_future_news": all(row["publication_date"] <= spec["as_of"] for row in nodes),
        "all_nodes_have_candidate_edges": len({edge["source_node_id"] for edge in edges}) == len(nodes),
        "training_eligibility_matches_temporal_role": all(row["eligible_for_quarter_training"] == (row["temporal_role"] == "IN_FISCAL_QUARTER") for row in nodes),
    }
    if not all(checks.values()):
        raise ValueError(f"{quarter}: quality gate failed: {checks}")
    summary = {
        "schema_version": "1.0.0", "quarter_id": spec["quarter_id"],
        "period_start": spec["period_start"], "period_end": spec["period_end"], "graph_as_of": spec["as_of"],
        "news_temporal_scope": "FISCAL_START_TO_DISCLOSURE_DATE", "selected_count": len(nodes),
        "candidate_edge_count": len(edges), "temporal_role_counts": dict(sorted(roles.items())),
        "source_counts": dict(sorted(sources.items())), "minimum_publication_date": nodes[0]["publication_date"],
        "maximum_publication_date": nodes[-1]["publication_date"], "quality_checks": checks,
        "finalized_at_utc": finalized_at,
    }
    write_json(audit_dir / "final_news_summary.json", summary)
    write_json(project / "00_配置与说明" / "high_precision_selection_config.json", {
        "schema_version": "1.0.0", "dataset_version": version,
        "selection_policy": "HIGH_PRECISION_MATERIAL_EVENT_SELECTION_WITH_STABLE_GLOBAL_NEWS_ID",
        "target_policy": "QUALITY_FIRST_NO_PADDING", "selected_count": len(nodes),
        "selected_raw_news_ids": [row["raw_news_id"] for row in nodes],
        "selection_notes": [
            "One representative, or at most two corroborating reports, is retained per material event.",
            "Post-quarter news is context-only and is excluded from current-quarter supervised labels.",
            "Chunks remain processing units and are not graph nodes.",
        ],
    })
    manifest_targets = [
        final_dir / f"{base}.jsonl", final_dir / f"{base}.csv",
        project / "02_后续知识抽取" / "news_relation_candidates.csv",
        audit_dir / "high_precision_selection_decisions.csv", audit_dir / "final_news_summary.json",
    ]
    write_json(audit_dir / "finalization_manifest.json", {
        "dataset_version": version, "generated_at_utc": finalized_at,
        "source": {"path": str(SOURCE_NEWS), "sha256": sha256_file(SOURCE_NEWS)},
        "inputs": {"news_filter_config": {"path": str(config_path), "sha256": sha256_file(config_path)},
                   "news_candidates": {"path": str(candidate_path), "sha256": sha256_file(candidate_path)}},
        "outputs": {str(p.relative_to(project)): sha256_file(p) for p in manifest_targets},
    })
    (final_dir / "README.md").write_text(
        f"# Microsoft FY2025 {quarter} 最终新闻节点\n\n"
        f"本目录包含 {len(nodes)} 个经自动筛选、事件级去重和高精度复核后保留的 NewsDocument 节点。\n\n"
        "- JSONL 保留全文、证据和完整元数据；CSV 便于人工审计。\n"
        "- 新闻切块仅用于检索和证据定位，不作为图节点。\n"
        "- `eligible_for_quarter_training=false` 的披露前上下文不得用于当前季度监督标签。\n",
        encoding="utf-8",
    )
    (audit_dir / "数据覆盖缺口.md").write_text(
        f"# Microsoft FY2025 {quarter} 新闻覆盖说明\n\n"
        f"- 目标窗口：{spec['period_start']} 至 {spec['as_of']}（含首尾）。\n"
        f"- 财务期截止日：{spec['period_end']}。\n"
        f"- 最终正式新闻节点：{len(nodes)} 条。\n"
        f"- 实际入选日期范围：{summary['minimum_publication_date']} 至 {summary['maximum_publication_date']}。\n"
        "- 采用质量优先策略，不用弱相关报道填充数量。\n"
        "- 季末后至披露日前新闻只作当时可见上下文。\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    module = load_filter_module()
    print(json.dumps({q: finalize(q, module) for q in ("Q1", "Q4")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
