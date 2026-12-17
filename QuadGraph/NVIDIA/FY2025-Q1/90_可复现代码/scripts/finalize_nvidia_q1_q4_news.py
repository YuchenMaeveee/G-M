"""Finalize high-precision NVIDIA FY2025 Q1/Q4 news nodes.

This script narrows the local NVIDIA AUTO_KEEP pool to source-grounded business,
product, supply-chain, regulatory and financial events.  Pure stock commentary,
portfolio disclosures and generic market wraps are excluded even when they name
NVIDIA.  The raw compressed news source and intermediate audit output are never
modified.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


OUTPUTS = Path(r"D:\G-M\outputs")

SPECS = {
    "Q1": {
        "project": OUTPUTS / "NVIDIA_QuadGraph" / "FY2025_Q1",
        "quarter_id": "NVIDIA_FY2025_Q1",
        "period_start": "2024-01-29",
        "period_end": "2024-04-28",
        "news_end": "2024-05-29",
        "filename": "nvidia_fy2025_q1_news_nodes",
    },
    "Q4": {
        "project": OUTPUTS / "NVIDIA_QuadGraph" / "FY2025_Q4",
        "quarter_id": "NVIDIA_FY2025_Q4",
        "period_start": "2024-10-28",
        "period_end": "2025-01-26",
        "news_end": "2025-02-26",
        "filename": "nvidia_fy2025_q4_news_nodes",
    },
}

TRUSTED = {"Reuters", "Financial Times", "The Wall Street Journal"}

EVENT_RE = re.compile(
    r"\b(?:revenue|sales|earnings|profit|results|forecast|guidance|launch|unveil|"
    r"introduc\w*|chips?|blackwell|hopper|h20|h100|h200|gb200|jetson|robot\w*|"
    r"partner\w*|deal|investment|invests?|backed|funding|raises?|acqui\w*|takeover|"
    r"approv\w*|probe|antitrust|export|curb\w*|china|supply|manufactur\w*|factory|"
    r"fab|orders?|custom|price cuts?|ship\w*|software|nemo|data cent\w*|automotive|"
    r"cars?|network|telecom|nokia|wayve|run:ai|deepseek|microsoft|amazon|samsung|"
    r"foxconn|tsmc|superchip|ai demand|capital spending|capex)\b",
    re.I,
)

NOISE_RE = re.compile(
    r"\b(?:sell nvidia|stock market|stock-market|market value|valuation|s&p|nasdaq|"
    r"portfolio|holdings?|stake|technical analyst|price target|stock to buy|"
    r"market wrap|weekly roundup|today in nvidia history|etfs?|fund manager|"
    r"stock funds?|shares? help lift|shares? electrify|shares? climb|shares? fall|"
    r"shares? drop|shares? surge|stock climbs|stock dips|stock faces|stock optimism|"
    r"stocks fall|stocks drop|stocks rise|stocks slip|market higher|market rally|"
    r"traders brace|everyday investors|more believers|bubble|\$2 trillion valuation)\b",
    re.I,
)

# Business-context articles whose titles are analytical rather than verb-led but
# whose full text is still useful for the quarter graph.
CONTEXT_RE = re.compile(
    r"\b(?:staying power|future|ai boom|ai chip market|chip demand|software dominance|"
    r"custom chip opportunity|whole new industry|investment strategy|competition|"
    r"competing|race to pack more chips|appeal to a bigger crowd|profit smorgasbord|"
    r"scaling problem|geopolitics of chips|fortunes|growth areas)\b",
    re.I,
)

ALWAYS_KEEP_RE = re.compile(
    r"(?:good luck catching up to nvidia|nvidia.?s ai party|nvidia and america.?s great advantage|"
    r"the nvidia chips inside powerful ai supercomputers|nvidia unveils latest chips|"
    r"nvidia plans to price newest ai chips|nvidia keeps its old chips selling hot|"
    r"nvidia.?s business is booming|dell should keep shining in nvidia.?s halo|"
    r"replace intel in dow jones|\$11bn debt market for ai groups buying nvidia chips|"
    r"nvidia.?s dizzying growth|nvidia is on top|broadcom.?s ai success)",
    re.I,
)

KEEP_LOW_TIER_RE = re.compile(
    r"\b(?:sales surge in the fourth quarter|latest earnings)\b", re.I
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value for key, value in row.items()})


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def keep_row(row: dict) -> tuple[bool, str]:
    title = str(row.get("title", ""))
    source = str(row.get("source", ""))
    event = bool(EVENT_RE.search(title) or ALWAYS_KEEP_RE.search(title))
    context = bool(CONTEXT_RE.search(title))
    noise = bool(NOISE_RE.search(title))

    if source not in TRUSTED and not KEEP_LOW_TIER_RE.search(title):
        return False, "LOWER_TIER_SOURCE_WITHOUT_UNIQUE_EARNINGS_EVIDENCE"
    if not (event or context):
        return False, "NO_DIRECT_BUSINESS_EVENT_OR_MATERIAL_CONTEXT"
    if noise and not re.search(
        r"\b(?:revenue|sales|earnings|profit|results|launch|unveil|introduc\w*|"
        r"partner\w*|probe|approv\w*|export|curb\w*|china|chip|robot\w*|takeover)\b",
        title,
        re.I,
    ):
        return False, "PURE_MARKET_OR_INVESTMENT_COMMENTARY"
    return True, "DIRECT_NVIDIA_EVENT_OR_MATERIAL_BUSINESS_CONTEXT"


def finalize(quarter: str) -> dict:
    spec = SPECS[quarter]
    root = spec["project"]
    auto_root = root / "03_审计与溯源" / "自动筛选中间结果"
    auto_nodes = read_jsonl(auto_root / "06_AUTO_KEEP候选新闻" / "news_nodes.jsonl")
    decisions = []
    selected = []
    for row in auto_nodes:
        keep, reason = keep_row(row)
        decisions.append({
            "raw_news_id": row["raw_news_id"],
            "publication_date": row["publication_date"],
            "source": row["source"],
            "title": row["title"],
            "final_decision": "KEEP" if keep else "DROP",
            "final_reason": reason,
        })
        if not keep:
            continue
        date = row["publication_date"]
        if date <= spec["period_end"]:
            temporal_role = "IN_FISCAL_QUARTER"
            eligible = True
        elif date == spec["news_end"]:
            temporal_role = "DISCLOSURE_DAY"
            eligible = False
        else:
            temporal_role = "POST_QUARTER_PRE_DISCLOSURE"
            eligible = False
        item = dict(row)
        item.update({
            "quarter_id": spec["quarter_id"],
            "dataset_version": f"nvda_fy2025_{quarter.lower()}_news_disclosure_aligned_v1.0",
            "review_status": "FINAL_HIGH_PRECISION_SELECTED",
            "selection_status": "FINAL_KEEP",
            "selection_basis": reason,
            "news_temporal_scope": "FISCAL_START_TO_DISCLOSURE_DATE",
            "temporal_role": temporal_role,
            "eligible_for_quarter_training": eligible,
            "fiscal_period_end": spec["period_end"],
            "news_window_end": spec["news_end"],
        })
        selected.append(item)

    selected.sort(key=lambda row: (row["publication_date"], row["title"], row["raw_news_id"]))
    if not selected:
        raise RuntimeError(f"No final news selected for {quarter}")
    if len({row["node_id"] for row in selected}) != len(selected):
        raise RuntimeError(f"Duplicate node IDs in {quarter}")

    selected_ids = {row["node_id"] for row in selected}
    edge_path = auto_root / "06_AUTO_KEEP候选新闻" / "news_candidate_edges.csv"
    with edge_path.open(encoding="utf-8-sig", newline="") as handle:
        edges = [row for row in csv.DictReader(handle) if row.get("source_node_id") in selected_ids]

    final_dir = root / "01_最终新闻节点"
    next_dir = root / "02_后续知识抽取"
    audit_dir = root / "03_审计与溯源"
    basename = spec["filename"]
    jsonl_path = final_dir / f"{basename}.jsonl"
    csv_path = final_dir / f"{basename}.csv"
    write_jsonl(jsonl_path, selected)
    write_csv(csv_path, selected)
    write_csv(next_dir / "news_relation_candidates.csv", edges)
    write_csv(audit_dir / "final_news_selection_decisions.csv", decisions)

    summary = {
        "schema_version": "2.0.0",
        "dataset_version": f"nvda_fy2025_{quarter.lower()}_news_disclosure_aligned_v1.0",
        "finalized_at_utc": datetime.now(timezone.utc).isoformat(),
        "quarter_id": spec["quarter_id"],
        "news_period_start": spec["period_start"],
        "fiscal_period_end": spec["period_end"],
        "news_period_end": spec["news_end"],
        "news_temporal_scope": "FISCAL_START_TO_DISCLOSURE_DATE",
        "selection_policy": "HIGH_PRECISION_EVENT_LEVEL_SELECTION_QUALITY_FIRST_NO_PADDING",
        "auto_keep_pool_count": len(auto_nodes),
        "authoritative_node_count": len(selected),
        "dropped_after_precision_review": len(auto_nodes) - len(selected),
        "relation_candidate_count": len(edges),
        "retained_min_date": min(row["publication_date"] for row in selected),
        "retained_max_date": max(row["publication_date"] for row in selected),
        "temporal_role_counts": dict(Counter(row["temporal_role"] for row in selected)),
        "training_eligibility_counts": {
            "eligible": sum(bool(row["eligible_for_quarter_training"]) for row in selected),
            "context_only": sum(not bool(row["eligible_for_quarter_training"]) for row in selected),
        },
        "selected_source_counts": dict(Counter(row["source"] for row in selected)),
        "quality_checks": {
            "node_ids_unique": len({row["node_id"] for row in selected}) == len(selected),
            "raw_news_ids_unique": len({row["raw_news_id"] for row in selected}) == len(selected),
            "all_nodes_inside_news_window": all(spec["period_start"] <= row["publication_date"] <= spec["news_end"] for row in selected),
            "all_post_quarter_nodes_context_only": all(row["eligible_for_quarter_training"] == (row["publication_date"] <= spec["period_end"]) for row in selected),
            "all_nodes_have_about_company_edge": all(any(edge.get("source_node_id") == row["node_id"] and edge.get("target_candidate_id") == "COMPANY:NVDA" for edge in edges) for row in selected),
        },
        "status": "FINAL_NEWS_READY_FOR_DOCUMENT_LAYER",
    }
    write_json(audit_dir / "final_news_summary.json", summary)
    write_json(audit_dir / "final_news_manifest.json", {
        "files": [
            {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}
            for path in (jsonl_path, csv_path, next_dir / "news_relation_candidates.csv", audit_dir / "final_news_selection_decisions.csv", audit_dir / "final_news_summary.json")
        ]
    })
    (final_dir / "README.md").write_text(
        f"# NVIDIA FY2025 {quarter} 最终新闻节点\n\n"
        f"正式节点数：{len(selected)}。新闻窗口为 {spec['period_start']} 至 {spec['news_end']}；"
        f"其中财季结束日 {spec['period_end']} 之后的新闻仅作为披露前语境，不参与当前季度标签训练。\n\n"
        "筛选坚持事件级高相关和质量优先，不为满足数量区间而填充股价评论、机构持仓或市场综述。\n",
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    print(json.dumps({quarter: finalize(quarter) for quarter in ("Q1", "Q4")}, ensure_ascii=False, indent=2))
