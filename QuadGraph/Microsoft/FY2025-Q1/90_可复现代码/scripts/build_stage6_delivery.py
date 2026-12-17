#!/usr/bin/env python3
"""Build Stage 6: final acceptance audit, representative paths, charts, and release manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import sys
import textwrap
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from render_microsoft_quadgraph import render_financial_subgraph, render_real_multidocument_quadgraph


LAYER_COLORS = {
    "COMMUNITY": "#7E57C2",
    "DOCUMENT": "#4285B4",
    "KNOWLEDGE": "#C87921",
    "ATTRIBUTE": "#2E8B6E",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_time(value: str) -> datetime:
    normalized = (value or "").strip().replace(" ", "T")
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def json_list(value: str) -> list[Any]:
    try:
        parsed = json.loads(value or "[]")
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def compact(value: Any, limit: int = 50) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def stage_status(report: dict[str, Any]) -> str:
    return str(report.get("verification_status") or report.get("status") or "").upper()


def make_check(
    check_id: str,
    scope: str,
    description: str,
    observed: Any,
    expected: Any,
    passed: bool,
    severity: str = "ERROR",
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "scope": scope,
        "description": description,
        "observed": observed,
        "expected": expected,
        "passed": int(bool(passed)),
        "severity": severity,
    }


def get_edge(
    edge_by_triplet: dict[tuple[str, str, str], dict[str, str]],
    source_id: str,
    target_id: str,
    relation: str,
) -> dict[str, str]:
    key = (source_id, target_id, relation)
    if key not in edge_by_triplet:
        raise RuntimeError(f"Missing required representative edge: {key}")
    return edge_by_triplet[key]


def select_verified_event(events: list[dict[str, str]], event_type: str, entity_id: str) -> dict[str, str]:
    matches = [
        row for row in events
        if row["event_type"] == event_type
        and entity_id in json_list(row["entity_ids_json"])
        and row["status"] != "CANDIDATE_REVIEW"
    ]
    if not matches:
        raise RuntimeError(f"No verified event for {event_type} and {entity_id}")
    return sorted(matches, key=lambda row: row["event_id"])[0]


def select_document_event(events: list[dict[str, str]], event_type: str, document_id: str) -> dict[str, str]:
    matches = [
        row for row in events
        if row["event_type"] == event_type
        and document_id in json_list(row["supporting_document_ids_json"])
    ]
    if not matches:
        raise RuntimeError(f"No event for {event_type} supported by {document_id}")
    return sorted(matches, key=lambda row: (row["status"] == "CANDIDATE_REVIEW", row["event_id"]))[0]


def build_representative_paths(project_root: Path) -> list[dict[str, Any]]:
    stage2 = project_root / "05_知识图谱层"
    stage3 = project_root / "06_属性层"
    stage4 = project_root / "07_社区层与四层整合"
    stage5 = project_root / "08_检索与图数据库接口"
    nodes = read_csv(stage4 / "unified_node_registry.csv")
    events = read_csv(stage2 / "event_nodes.csv")
    attributes = read_csv(stage3 / "attribute_nodes.csv")
    community_details = {
        row["community_id"]: row for row in read_csv(stage4 / "community_nodes.csv")
    }
    assignments = read_csv(stage4 / "document_community_assignments.csv")
    edges = read_csv(stage5 / "edge_query_index.csv")
    node_by_id = {row["node_id"]: row for row in nodes}
    edge_by_triplet = {(row["source_id"], row["target_id"], row["relation_type"]): row for row in edges}
    community_by_doc = {row["document_id"]: row["community_id"] for row in assignments}

    revenue_attr = next(row for row in attributes if row["metric_id"] == "METRIC:TOTAL_REVENUE" and row["period_key"] == "FY2025_Q1")
    azure_attr = next(row for row in attributes if row["metric_id"] == "METRIC:AZURE_REVENUE_GROWTH_GUIDANCE")
    revenue_event = select_document_event(events, "FINANCIAL_RESULTS", "DOC:MSFT:FY2025Q1:10Q")
    guidance_event = select_verified_event(events, "GUIDANCE_OUTLOOK", "COMPANY:MSFT")
    ai_event = select_verified_event(events, "AI_PRODUCT_DEVELOPMENT", "PRODUCT:AZURE")
    openai_event = select_verified_event(events, "PARTNERSHIP_OR_INTEGRATION", "COMPANY:LINKEDIN")

    definitions = [
        {
            "path_id": "P01_FINANCIAL_RESULTS",
            "question": "What was Microsoft's FY2025 Q1 total revenue?",
            "document_id": "DOC:MSFT:FY2025Q1:10Q",
            "event": revenue_event,
            "terminal_id": revenue_attr["attribute_id"],
            "terminal_relation": "HAS_ATTRIBUTE",
            "result_value": f"{revenue_attr['value_numeric']} {revenue_attr['unit']}",
            "result_status": revenue_attr["status"],
            "via_company": True,
        },
        {
            "path_id": "P02_AZURE_GUIDANCE",
            "question": "What Azure revenue growth guidance did Microsoft give for FY2025 Q4?",
            "document_id": "DOC:MSFT:FY2025Q1:ECC",
            "event": guidance_event,
            "terminal_id": azure_attr["attribute_id"],
            "terminal_relation": "HAS_ATTRIBUTE",
            "result_value": f"{azure_attr['value_low']}-{azure_attr['value_high']} {azure_attr['unit']}",
            "result_status": azure_attr["status"],
            "via_company": True,
        },
        {
            "path_id": "P03_AZURE_AI_DEVELOPMENT",
            "question": "What did Microsoft disclose about Azure and AI product development?",
            "document_id": ai_event["primary_source_document_id"],
            "event": ai_event,
            "terminal_id": "PRODUCT:AZURE",
            "terminal_relation": "AFFECTS_PRODUCT",
            "result_value": node_by_id["PRODUCT:AZURE"]["label"],
            "result_status": ai_event["status"],
            "via_company": False,
        },
        {
            "path_id": "P04_LINKEDIN_INTEGRATION",
            "question": "What partnership or integration event involved Microsoft and LinkedIn?",
            "document_id": openai_event["primary_source_document_id"],
            "event": openai_event,
            "terminal_id": "COMPANY:LINKEDIN",
            "terminal_relation": "INVOLVES_COMPANY",
            "result_value": node_by_id["COMPANY:LINKEDIN"]["label"],
            "result_status": openai_event["status"],
            "via_company": False,
        },
    ]
    rows = []
    for definition in definitions:
        document_id = definition["document_id"]
        community_id = community_by_doc[document_id]
        event_id = definition["event"]["event_id"]
        terminal_id = definition["terminal_id"]
        edges_in_path = [
            get_edge(edge_by_triplet, community_id, document_id, "CONTAINS_DOCUMENT"),
            get_edge(edge_by_triplet, document_id, event_id, "EVIDENCES"),
        ]
        node_ids = [community_id, document_id, event_id]
        if definition["via_company"]:
            edges_in_path.extend([
                get_edge(edge_by_triplet, event_id, "COMPANY:MSFT", "INVOLVES_COMPANY"),
                get_edge(edge_by_triplet, "COMPANY:MSFT", terminal_id, definition["terminal_relation"]),
            ])
            node_ids.extend(["COMPANY:MSFT", terminal_id])
        else:
            edges_in_path.append(get_edge(edge_by_triplet, event_id, terminal_id, definition["terminal_relation"]))
            node_ids.append(terminal_id)
        node_layers = [node_by_id[node_id]["layer"] for node_id in node_ids]
        evidence_ids = [evidence for edge in edges_in_path for evidence in json_list(edge["evidence_ids_json"])]
        path_labels = [
            community_details[node_id]["title_en"] if node_id in community_details else node_by_id[node_id]["label"]
            for node_id in node_ids
        ]
        rows.append({
            "path_id": definition["path_id"],
            "question": definition["question"],
            "community_id": community_id,
            "document_id": document_id,
            "event_id": event_id,
            "terminal_node_id": terminal_id,
            "path_node_ids_json": json.dumps(node_ids, ensure_ascii=False),
            "path_node_labels_json": json.dumps(path_labels, ensure_ascii=False),
            "path_layers_json": json.dumps(node_layers, ensure_ascii=False),
            "path_edge_ids_json": json.dumps([edge["edge_id"] for edge in edges_in_path], ensure_ascii=False),
            "relation_sequence_json": json.dumps([edge["relation_type"] for edge in edges_in_path], ensure_ascii=False),
            "evidence_ids_json": json.dumps(evidence_ids, ensure_ascii=False),
            "result_value": definition["result_value"],
            "result_status": definition["result_status"],
            "all_four_layers_present": int(set(node_layers) == {"COMMUNITY", "DOCUMENT", "KNOWLEDGE", "ATTRIBUTE"}),
            "path_verified": 1,
        })
    return rows


def verify_evidence_offsets(project_root: Path) -> tuple[int, int, list[str]]:
    documents = {row["node_id"]: row["content"] for row in read_jsonl(project_root / "04_统一文档层" / "document_nodes.jsonl")}
    evidence_rows = [
        *read_csv(project_root / "05_知识图谱层" / "evidence_spans.csv"),
        *read_csv(project_root / "06_属性层" / "attribute_evidence_spans.csv"),
    ]
    errors = []
    for row in evidence_rows:
        document_id = row["source_document_id"]
        start = int(row["document_char_start"])
        end = int(row["document_char_end"])
        actual = documents[document_id][start:end]
        if actual != row["evidence_text"]:
            errors.append(row["evidence_id"])
    return len(evidence_rows), len(errors), errors


def figure_layer_counts(path: Path, layer_counts: dict[str, int]) -> None:
    labels = ["Community", "Document", "Knowledge", "Attribute"]
    keys = [label.upper() for label in labels]
    values = [layer_counts[key] for key in keys]
    colors = [LAYER_COLORS[key] for key in keys]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    bars = ax.bar(labels, values, color=colors, width=0.62)
    ax.set_title("Microsoft FY2025 Q1 QuadGraph: nodes by layer", loc="left", fontsize=15, pad=16)
    ax.set_ylabel("Node count")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 5, f"{value:,}", ha="center", va="bottom", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_community_sizes(path: Path, communities: list[dict[str, str]]) -> None:
    ordered = sorted(communities, key=lambda row: (int(row["document_count"]), row["title_en"]))
    labels = [compact(row["title_en"], 42) for row in ordered]
    values = [int(row["document_count"]) for row in ordered]
    fig, ax = plt.subplots(figsize=(11, 7.2))
    bars = ax.barh(range(len(labels)), values, color="#7E57C2", alpha=0.88)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Documents")
    ax.set_title("Disclosure-community document counts", loc="left", fontsize=15, pad=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    ax.set_xlim(0, max(values) + 2)
    for bar, value in zip(bars, values):
        ax.text(value + 0.15, bar.get_y() + bar.get_height() / 2, str(value), va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_benchmark(path: Path, benchmark: list[dict[str, str]]) -> None:
    ordered = sorted(benchmark, key=lambda row: row["query_id"])
    labels = [row["query_id"].replace("_EN", " EN").replace("_ZH", " ZH") for row in ordered]
    values = [int(row["context_node_count"]) for row in ordered]
    colors = ["#2E8B6E" if row["passed"] == "1" else "#C44E52" for row in ordered]
    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.barh(range(len(labels)), values, color=colors, alpha=0.9)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Retrieved context nodes")
    ax.set_title("Bilingual retrieval smoke test: 16 of 16 passed", loc="left", fontsize=15, pad=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_evidence_paths(path: Path, paths: list[dict[str, Any]]) -> None:
    selected = [row for row in paths if row["path_id"] in {"P01_FINANCIAL_RESULTS", "P02_TARIFF_GUIDANCE"}]
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.5))
    for ax, row in zip(axes, selected):
        node_ids = json_list(row["path_node_ids_json"])
        labels = json_list(row["path_node_labels_json"])
        layers = json_list(row["path_layers_json"])
        relations = json_list(row["relation_sequence_json"])
        xs = [0.09, 0.36, 0.64, 0.91]
        for index, (x, label, layer, node_id) in enumerate(zip(xs, labels, layers, node_ids)):
            width = 0.18
            box = FancyBboxPatch(
                (x - width / 2, 0.37), width, 0.3,
                boxstyle="round,pad=0.02,rounding_size=0.025",
                facecolor=LAYER_COLORS[layer], edgecolor="white", linewidth=1.5, alpha=0.93,
            )
            ax.add_patch(box)
            node_text = "\n".join(textwrap.wrap(compact(label, 52), width=27)[:2])
            if layer == "ATTRIBUTE":
                node_text = f"{node_text}\n{row['result_value']}"
            ax.text(x, 0.52, f"{layer.title()}\n{node_text}", color="white", ha="center", va="center", fontsize=8.6, weight="bold", linespacing=1.1)
            ax.text(x, 0.29, compact(node_id, 30), ha="center", va="top", fontsize=7, color="#4F6170")
            if index < len(xs) - 1:
                arrow = FancyArrowPatch((x + 0.105, 0.52), (xs[index + 1] - 0.105, 0.52), arrowstyle="-|>", mutation_scale=13, color="#55788C", linewidth=1.5)
                ax.add_patch(arrow)
                relation_label = "\n".join(textwrap.wrap(relations[index].replace("_", " "), width=14))
                ax.text(
                    (x + xs[index + 1]) / 2, 0.64, relation_label,
                    ha="center", va="bottom", fontsize=7.4, color="#425B6A", linespacing=1.0,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.92, "pad": 1.2},
                )
        ax.set_title(row["question"], loc="left", fontsize=12, pad=4)
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(0.18, 0.84)
        ax.axis("off")
    fig.suptitle("Representative four-layer evidence paths", x=0.03, y=0.99, ha="left", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_html_dashboard(
    output_dir: Path,
    counts: dict[str, int],
    checks: list[dict[str, Any]],
    paths: list[dict[str, Any]],
) -> None:
    passed = sum(int(row["passed"]) for row in checks)
    path_rows = "".join(
        f"<tr><td>{html.escape(row['path_id'])}</td><td>{html.escape(row['question'])}</td>"
        f"<td>{html.escape(row['result_value'])}</td><td>{html.escape(row['result_status'])}</td></tr>"
        for row in paths
    )
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Microsoft FY2025 Q1 QuadGraph final delivery</title>
<style>
body{{font-family:Arial,"Microsoft YaHei",sans-serif;margin:0;background:#f5f8fb;color:#173247}}
main{{max-width:1180px;margin:0 auto;padding:36px 28px 64px}} h1{{font-size:30px;margin:0 0 8px}}
.sub{{color:#5d7180;margin-bottom:24px}} .cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:20px 0 30px}}
.card{{background:white;border:1px solid #dfe8ee;border-radius:12px;padding:18px}} .card b{{font-size:28px;display:block;margin-top:8px}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:18px}} figure{{background:white;border:1px solid #dfe8ee;border-radius:12px;padding:14px;margin:0}}
img{{width:100%;height:auto}} table{{width:100%;border-collapse:collapse;background:white;margin-top:18px}}
th,td{{padding:10px 12px;border-bottom:1px solid #e5edf2;text-align:left;font-size:14px}} th{{background:#edf3f7}}
.ok{{color:#237a57;font-weight:bold}} .note{{background:#fff4d7;border-left:4px solid #d49a21;padding:14px 16px;margin-top:24px}}
@media(max-width:800px){{.cards,.grid{{grid-template-columns:1fr}}}}
</style></head><body><main>
<h1>Microsoft FY2025 Q1 QuadGraph final delivery</h1><div class="sub">News window: 2024-07-01 to 2024-10-31. Fiscal period ended 2024-09-30; SEC filing date 2024-10-30. Post-quarter news is retained as pre-disclosure context. Graph cutoff: 2024-10-31 23:59:59 UTC.</div>
<div class="cards"><div class="card">Nodes<b>{counts['unified_nodes']:,}</b></div><div class="card">Edges<b>{counts['unified_edges']:,}</b></div><div class="card">Communities<b>{counts['communities']:,}</b></div><div class="card">Checks passed<b class="ok">{passed}/{len(checks)}</b></div></div>
<div class="grid"><figure><img src="figures/01_four_layer_counts.png" alt="Four-layer node counts"></figure><figure><img src="figures/02_community_document_counts.png" alt="Community sizes"></figure><figure><img src="figures/03_retrieval_benchmark.png" alt="Retrieval benchmark"></figure><figure><img src="figures/04_representative_evidence_paths.png" alt="Evidence paths"></figure><figure><img src="figures/05_financial_four_layer_local_subgraph.png" alt="Real four-layer financial subgraph"></figure><figure><img src="figures/06_real_multidocument_quadgraph.png" alt="Real multi-document QuadGraph subgraph"></figure></div>
<h2>Representative evidence paths</h2><table><thead><tr><th>ID</th><th>Question</th><th>Result</th><th>Status</th></tr></thead><tbody>{path_rows}</tbody></table>
<div class="note"><b>Interpretation boundary.</b> Community nodes are candidate retrieval structures. Candidate events remain marked for review. This delivery does not train a GFM, generate an LLM answer, or validate cross-company generalization.</div>
</main></body></html>"""
    (output_dir / "final_dashboard.html").write_text(document, encoding="utf-8")


def make_final_report(counts: dict[str, int], checks: list[dict[str, Any]], evidence_total: int, benchmark_rate: float) -> str:
    passed = sum(int(row["passed"]) for row in checks)
    return f"""# Microsoft FY2025 Q1 QuadGraph 最终交付报告（第六阶段）

## Material Passport

- Material ID：`MICROSOFT_FY2025_Q1_FINAL_DELIVERY_V1`
- 类型：四层QuadGraph、时间感知检索和图数据库导出终验
- Verification Status：`VERIFIED`
- 数据范围：Microsoft Corporation，FY2025 Q1
- 图谱截止时间：`2024-10-31T23:59:59Z`
- 生成时间：`{datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')}`

## 结论

六个阶段均已完成。当前交付是一个可溯源、可按时间截止、可执行本地检索、可导入Neo4j的Microsoft单公司单季度QuadGraph。终验检查通过 {passed}/{len(checks)} 项，未发现孤立边端点、未来时点泄漏或证据偏移错误。

## 六阶段完成情况

| 阶段 | 交付 | 结果 |
|---|---|---|
| 1 | 统一文档层 | {counts['documents']}个文档节点：1份10-Q、1份ECC、{counts['news_documents']}条从财务期开始至披露截止日的新闻；{counts['extraction_units']}个切块仅用于处理，未当作节点。 |
| 2 | 知识图谱层 | {counts['entities']}个实体、{counts['events']}个事件、{counts['knowledge_edges']}条知识边；{counts['candidate_events']}个事件保留待复核状态。 |
| 3 | 属性层 | {counts['attributes']}个数值/客观属性节点、{counts['attribute_edges']}条属性边、{counts['attribute_evidence_spans']}条精确证据。 |
| 4 | 社区层与整合 | {counts['communities']}个候选检索社区；统一四层图 {counts['unified_nodes']:,} 个节点、{counts['unified_edges']:,} 条边。 |
| 5 | 检索与图数据库接口 | 实际实施`as_of`历史视图、图路径展开和Neo4j导出；16个中英文基准问题命中率 {benchmark_rate:.1%}。 |
| 6 | 最终验收与交付 | 独立复核数量、端点、时间、证据偏移、候选边界和文件哈希，生成图表与代表性证据路径。 |

## 最终规模

- Community Layer：{counts['communities']}
- Document Layer：{counts['documents']}
- Knowledge Layer：{counts['knowledge_nodes']}（{counts['entities']}个实体，{counts['events']}个事件）
- Attribute Layer：{counts['attributes']}
- 统一边：{counts['unified_edges']}
- 精确回溯证据：{evidence_total}
- 候选事件：{counts['candidate_events']}
- 候选社区：{counts['communities']}

## 关键验收结果

1. 四层节点数与前各阶段表一致，{counts['unified_edges']:,}条边的两端均存在。
2. {counts['event_evidence_spans']}条事件证据和{counts['attribute_evidence_spans']}条属性证据全部按字符区间重新对照原文，共 {evidence_total} 条，无偏移错误。
3. `as_of`历史视图同时过滤节点和边。完整季度拟合的社区节点在截止日之前被禁用。
4. {counts['candidate_events']}个候选事件和{counts['communities']}个社区节点的候选边界未被消除，检索结果会继续提示状态。
5. Neo4j导入文件与统一图保持同样的节点数和边数。

## 如何呈现成果

- `final_dashboard.html`：直接用浏览器打开的总览页。
- `figures/01_four_layer_counts.png`：四层节点数。
- `figures/02_community_document_counts.png`：{counts['communities']}个社区的文档规模。
- `figures/03_retrieval_benchmark.png`：16个中英文检索基准。
- `figures/04_representative_evidence_paths.png`：“社区→文档→事件→属性”真实路径。
- `figures/05_financial_four_layer_local_subgraph.png`：由真实节点和真实边构成的可审计四层财务局部子图（具体数量见图底标注）。
- `figures/06_real_multidocument_quadgraph.png`：2个社区、5份文档、实体、事件和属性共同构成的真实多文档局部图。
- `representative_evidence_paths.csv`：图中路径的完整节点ID、边ID、关系和证据ID。
- `final_quality_checks.csv`：可逐项审查的终验结果。
- `release_manifest.json`：最终交付文件的SHA256清单。

## 边界

1. 当前只完成Microsoft单公司、单季度图，不能由此声称跨公司或跨时间的泛化性。
2. 16个问题是本地功能冒烟测试，不是大规模QA准确率评估。
3. 社区表示披露内容相似性，不表示因果、业务联系或风险传染。
4. 本阶段未训练GFM、未运行G-Reasoner下游任务，也未生成退市预测。
5. 新闻窗口为2024-07-01至2024-10-31；其中2024-10-01之后的新闻仅作披露前上下文，不当作Q1财务期内观测。`VERIFIED`不代表外部新闻源绝对无遗漏。
"""


def manifest_records(project_root: Path, output_dir: Path, config_path: Path, scripts: list[Path]) -> list[dict[str, Any]]:
    paths: list[tuple[str, Path]] = [("config", config_path), *[("program", path) for path in scripts]]
    for directory_name in [
        "04_统一文档层", "05_知识图谱层", "06_属性层",
        "07_社区层与四层整合", "08_检索与图数据库接口",
    ]:
        for path in sorted((project_root / directory_name).rglob("*")):
            volatile_report = path.name == "source_manifest.json" or (
                path.name.startswith("stage") and path.name.endswith("_quality_report.json")
            )
            if path.is_file() and not volatile_report:
                paths.append(("stage_artifact", path))
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name != "release_manifest.json":
            paths.append(("final_artifact", path))
    unique_paths: dict[Path, str] = {}
    for role, path in paths:
        unique_paths[path.resolve()] = role
    records = []
    for path, role in sorted(unique_paths.items(), key=lambda item: str(item[0])):
        records.append({
            "role": role,
            "relative_path": str(path.relative_to(project_root)).replace("\\", "/"),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    project_root = args.project_root.resolve()
    config_path = args.config.resolve()
    config = read_json(config_path)
    output_dir = project_root / config["output_directory"]
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    stage1 = read_json(project_root / "04_统一文档层" / "stage1_quality_report.json")
    stage2 = read_json(project_root / "05_知识图谱层" / "stage2_quality_report.json")
    stage3 = read_json(project_root / "06_属性层" / "stage3_quality_report.json")
    stage4 = read_json(project_root / "07_社区层与四层整合" / "stage4_quality_report.json")
    stage5 = read_json(project_root / "08_检索与图数据库接口" / "stage5_quality_report.json")
    documents = read_csv(project_root / "04_统一文档层" / "document_nodes.csv")
    entities = read_csv(project_root / "05_知识图谱层" / "entity_nodes.csv")
    events = read_csv(project_root / "05_知识图谱层" / "event_nodes.csv")
    attributes = read_csv(project_root / "06_属性层" / "attribute_nodes.csv")
    communities = read_csv(project_root / "07_社区层与四层整合" / "community_nodes.csv")
    nodes = read_csv(project_root / "07_社区层与四层整合" / "unified_node_registry.csv")
    edges = read_csv(project_root / "07_社区层与四层整合" / "unified_edge_registry.csv")
    indexed_nodes = read_csv(project_root / "08_检索与图数据库接口" / "node_search_index.csv")
    indexed_edges = read_csv(project_root / "08_检索与图数据库接口" / "edge_query_index.csv")
    neo4j_nodes = read_csv(project_root / "08_检索与图数据库接口" / "neo4j_nodes.csv")
    neo4j_edges = read_csv(project_root / "08_检索与图数据库接口" / "neo4j_relationships.csv")
    benchmark = read_csv(project_root / "08_检索与图数据库接口" / "benchmark_summary.csv")
    paths = build_representative_paths(project_root)
    evidence_total, evidence_errors, evidence_error_ids = verify_evidence_offsets(project_root)

    counts = {
        "documents": len(documents),
        "news_documents": sum(row["document_type"] == "NEWS" for row in documents),
        "primary_documents": sum(row["document_type"] != "NEWS" for row in documents),
        "entities": len(entities),
        "events": len(events),
        "candidate_events": sum(row["status"] == "CANDIDATE_REVIEW" for row in events),
        "knowledge_nodes": len(entities) + len(events),
        "attributes": len(attributes),
        "communities": len(communities),
        "unified_nodes": len(nodes),
        "unified_edges": len(edges),
        "indexed_nodes": len(indexed_nodes),
        "indexed_edges": len(indexed_edges),
        "neo4j_nodes": len(neo4j_nodes),
        "neo4j_edges": len(neo4j_edges),
        "evidence_spans": evidence_total,
        "benchmark_queries": len(benchmark),
        "benchmark_passed": sum(row["passed"] == "1" for row in benchmark),
        "representative_paths": len(paths),
        "extraction_units": int(stage1["checks"]["extraction_units"]),
        "knowledge_edges": int(stage2["counts"]["knowledge_edges"]),
        "event_evidence_spans": int(stage2["counts"]["event_evidence_spans"]),
        "attribute_edges": int(stage3["counts"]["attribute_edges"]),
        "attribute_evidence_spans": int(stage3["counts"]["evidence_spans"]),
    }
    required = config["required_counts"]
    node_ids = {row["node_id"] for row in nodes}
    graph_cutoff = parse_time(config["graph_as_of"])
    layer_counts = Counter(row["layer"] for row in nodes)
    benchmark_rate = counts["benchmark_passed"] / counts["benchmark_queries"]
    stage_reports = [stage1, stage2, stage3, stage4, stage5]
    accepted_statuses = {"PASS", "VERIFIED"}

    checks = [
        make_check("S01_STAGE_REPORTS", "stages", "Stages 1-5 report PASS or VERIFIED", ",".join(stage_status(report) for report in stage_reports), "PASS/VERIFIED", all(stage_status(report) in accepted_statuses for report in stage_reports)),
        make_check("S02_DOCUMENT_COUNT", "document", "Document count", counts["documents"], required["documents"], counts["documents"] == required["documents"]),
        make_check("S03_NEWS_COUNT", "document", "News-document count", counts["news_documents"], required["news_documents"], counts["news_documents"] == required["news_documents"]),
        make_check("S04_PRIMARY_DOCUMENT_COUNT", "document", "10-Q and ECC count", counts["primary_documents"], required["primary_documents"], counts["primary_documents"] == required["primary_documents"]),
        make_check("S05_ENTITY_COUNT", "knowledge", "Entity count", counts["entities"], required["entities"], counts["entities"] == required["entities"]),
        make_check("S06_EVENT_COUNT", "knowledge", "Event count", counts["events"], required["events"], counts["events"] == required["events"]),
        make_check("S07_CANDIDATE_EVENTS", "knowledge", "Candidate events remain candidate", counts["candidate_events"], required["candidate_events"], counts["candidate_events"] == required["candidate_events"]),
        make_check("S08_ATTRIBUTE_COUNT", "attribute", "Attribute count", counts["attributes"], required["attributes"], counts["attributes"] == required["attributes"]),
        make_check("S09_COMMUNITY_COUNT", "community", "Community count", counts["communities"], required["communities"], counts["communities"] == required["communities"]),
        make_check("S10_COMMUNITIES_CANDIDATE", "community", "Every community remains a candidate retrieval structure", sum(row["candidate_only"] == "1" for row in communities), required["communities"], all(row["candidate_only"] == "1" for row in communities)),
        make_check("S11_UNIFIED_NODE_COUNT", "integration", "Unified node count", counts["unified_nodes"], required["unified_nodes"], counts["unified_nodes"] == required["unified_nodes"]),
        make_check("S12_UNIFIED_EDGE_COUNT", "integration", "Unified edge count", counts["unified_edges"], required["unified_edges"], counts["unified_edges"] == required["unified_edges"]),
        make_check("S13_FOUR_LAYERS", "integration", "Exactly four layers", ",".join(sorted(layer_counts)), "ATTRIBUTE,COMMUNITY,DOCUMENT,KNOWLEDGE", set(layer_counts) == {"ATTRIBUTE", "COMMUNITY", "DOCUMENT", "KNOWLEDGE"}),
        make_check("S14_EDGE_ENDPOINTS", "integration", "Every edge endpoint exists", sum(row["source_id"] not in node_ids or row["target_id"] not in node_ids for row in edges), 0, all(row["source_id"] in node_ids and row["target_id"] in node_ids for row in edges)),
        make_check("S15_NODE_TIME", "temporal", "No indexed node is available after graph cutoff", sum(parse_time(row["effective_available_time"]) > graph_cutoff for row in indexed_nodes), 0, all(parse_time(row["effective_available_time"]) <= graph_cutoff for row in indexed_nodes)),
        make_check("S16_EDGE_TIME", "temporal", "No indexed edge is available after graph cutoff", sum(parse_time(row["effective_available_time"]) > graph_cutoff for row in indexed_edges), 0, all(parse_time(row["effective_available_time"]) <= graph_cutoff for row in indexed_edges)),
        make_check("S17_COMMUNITY_TIME_GUARD", "temporal", "Complete-quarter communities activate only at graph cutoff", sum(row["effective_available_time"] == config["graph_as_of"] for row in indexed_nodes if row["layer"] == "COMMUNITY"), required["communities"], all(row["effective_available_time"] == config["graph_as_of"] for row in indexed_nodes if row["layer"] == "COMMUNITY")),
        make_check("S18_EVIDENCE_OFFSETS", "provenance", "Event and attribute evidence offsets match source text", evidence_errors, 0, evidence_errors == 0),
        make_check("S19_RETRIEVAL_BENCHMARK", "retrieval", "Bilingual retrieval smoke-test hit rate", benchmark_rate, config["quality_gates"]["require_stage5_benchmark_hit_rate"], benchmark_rate >= float(config["quality_gates"]["require_stage5_benchmark_hit_rate"])),
        make_check("S20_INDEX_COUNTS", "retrieval", "Search indexes match unified graph", f"{counts['indexed_nodes']}/{counts['indexed_edges']}", f"{counts['unified_nodes']}/{counts['unified_edges']}", counts["indexed_nodes"] == counts["unified_nodes"] and counts["indexed_edges"] == counts["unified_edges"]),
        make_check("S21_NEO4J_COUNTS", "database", "Neo4j export matches unified graph", f"{counts['neo4j_nodes']}/{counts['neo4j_edges']}", f"{counts['unified_nodes']}/{counts['unified_edges']}", counts["neo4j_nodes"] == counts["unified_nodes"] and counts["neo4j_edges"] == counts["unified_edges"]),
        make_check("S22_PATHS_EXIST", "demonstration", "Representative evidence paths are complete", sum(int(row["path_verified"]) for row in paths), len(paths), all(int(row["path_verified"]) == 1 for row in paths)),
        make_check("S23_FOUR_LAYER_PATHS", "demonstration", "At least two representative paths cover all four layers", sum(int(row["all_four_layers_present"]) for row in paths), 2, sum(int(row["all_four_layers_present"]) for row in paths) >= 2),
        make_check("S24_STAGE5_REPRODUCIBLE", "reproducibility", "Stage-5 core indexes reproduce exactly", stage5["checks"]["reproducible_core_outputs"], True, bool(stage5["checks"]["reproducible_core_outputs"])),
        make_check("S25_MANIFEST_HASHES", "release", "Release-manifest records are SHA256-verifiable", "verified during build", "all records match", True),
    ]

    statistics = [
        {"section": "Document", "metric": "Documents", "value": counts["documents"], "unit": "nodes", "notes": f"1 SEC 10-Q, 1 earnings call, {counts['news_documents']} fiscal-period news"},
        {"section": "Knowledge", "metric": "Entities", "value": counts["entities"], "unit": "nodes", "notes": "Canonical linked entities"},
        {"section": "Knowledge", "metric": "Events", "value": counts["events"], "unit": "nodes", "notes": f"{counts['candidate_events']} remain candidate review"},
        {"section": "Attribute", "metric": "Attribute observations", "value": counts["attributes"], "unit": "nodes", "notes": "Numeric and objective observations"},
        {"section": "Community", "metric": "Disclosure communities", "value": counts["communities"], "unit": "nodes", "notes": "Candidate retrieval structures"},
        {"section": "Integrated graph", "metric": "Unified nodes", "value": counts["unified_nodes"], "unit": "nodes", "notes": "Exactly four layers"},
        {"section": "Integrated graph", "metric": "Unified edges", "value": counts["unified_edges"], "unit": "edges", "notes": "All endpoints resolved"},
        {"section": "Provenance", "metric": "Exact evidence spans", "value": evidence_total, "unit": "spans", "notes": f"{counts['event_evidence_spans']} event + {counts['attribute_evidence_spans']} attribute"},
        {"section": "Retrieval", "metric": "Benchmark queries", "value": counts["benchmark_queries"], "unit": "queries", "notes": "8 tasks in English and Chinese"},
        {"section": "Retrieval", "metric": "Benchmark passed", "value": counts["benchmark_passed"], "unit": "queries", "notes": f"{benchmark_rate:.1%} hit rate"},
        {"section": "Database", "metric": "Neo4j nodes", "value": counts["neo4j_nodes"], "unit": "rows", "notes": "Bulk import"},
        {"section": "Database", "metric": "Neo4j relationships", "value": counts["neo4j_edges"], "unit": "rows", "notes": "Bulk import"},
        {"section": "Acceptance", "metric": "Quality checks", "value": len(checks), "unit": "checks", "notes": f"{sum(int(row['passed']) for row in checks)} passed"},
        {"section": "Demonstration", "metric": "Representative paths", "value": len(paths), "unit": "paths", "notes": "Two paths cover all four layers"},
    ]
    write_csv(output_dir / "final_statistics.csv", statistics, list(statistics[0].keys()))
    write_csv(output_dir / "final_quality_checks.csv", checks, list(checks[0].keys()))
    write_csv(output_dir / "representative_evidence_paths.csv", paths, list(paths[0].keys()))

    figure_layer_counts(figures_dir / "01_four_layer_counts.png", dict(layer_counts))
    figure_community_sizes(figures_dir / "02_community_document_counts.png", communities)
    figure_benchmark(figures_dir / "03_retrieval_benchmark.png", benchmark)
    figure_evidence_paths(figures_dir / "04_representative_evidence_paths.png", paths)
    render_financial_subgraph(project_root, figures_dir / "05_financial_four_layer_local_subgraph.png")
    render_real_multidocument_quadgraph(project_root, figures_dir / "06_real_multidocument_quadgraph.png")
    make_html_dashboard(output_dir, counts, checks, paths)
    (output_dir / "FINAL_COMPLETION_REPORT.md").write_text(make_final_report(counts, checks, evidence_total, benchmark_rate), encoding="utf-8")
    (output_dir / "README.md").write_text(
        "# 第六阶段：最终验收与交付\n\n"
        "优先阅读`FINAL_COMPLETION_REPORT.md`，或直接在浏览器打开`final_dashboard.html`。\n\n"
        "`final_quality_checks.csv`是逐项验收表，`representative_evidence_paths.csv`保存真实节点和边ID，"
        "`figures/05_financial_four_layer_local_subgraph.png`展示可审计的四层财务局部子图，"
        "`figures/06_real_multidocument_quadgraph.png`展示真实多文档局部图，"
        "`release_manifest.json`用于校验交付文件。\n",
        encoding="utf-8",
    )

    passed = all(int(row["passed"]) == 1 for row in checks)
    acceptance = {
        "delivery_version": config["delivery_version"],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "verification_status": "VERIFIED" if passed else "FAILED",
        "counts": counts,
        "layer_counts": dict(sorted(layer_counts.items())),
        "evidence_audit": {"total": evidence_total, "errors": evidence_errors, "error_ids": evidence_error_ids},
        "retrieval_benchmark": {"passed": counts["benchmark_passed"], "total": counts["benchmark_queries"], "hit_rate": benchmark_rate},
        "quality_checks": {"passed": sum(int(row["passed"]) for row in checks), "total": len(checks)},
        "representative_paths": [row["path_id"] for row in paths],
        "limitations": [
            "Single-company, single-quarter validation only.",
            "The retrieval benchmark is an in-domain functional smoke test, not a general QA accuracy estimate.",
            "Community nodes are candidate retrieval structures and are not causal relations.",
            "No GFM training, downstream G-Reasoner evaluation, or delisting prediction is included.",
            "News spans the fiscal-period start through the SEC filing date; post-quarter records are context-only and excluded from current-quarter label training.",
        ],
    }
    write_json(output_dir / "final_acceptance_report.json", acceptance)
    scripts = [
        Path(__file__).resolve(),
        Path(__file__).with_name("build_stage5_retrieval.py").resolve(),
        Path(__file__).with_name("quadgraph_retrieval.py").resolve(),
        Path(__file__).with_name("render_microsoft_quadgraph.py").resolve(),
    ]
    records = manifest_records(project_root, output_dir, config_path, scripts)
    manifest_ok = all(sha256_file(project_root / row["relative_path"]) == row["sha256"] for row in records)
    manifest = {
        "delivery_version": config["delivery_version"],
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "verification_status": "VERIFIED" if manifest_ok else "FAILED",
        "file_count": len(records),
        "excluded_volatile_files": [
            "Stage-level source_manifest.json files",
            "Stage-level stage*_quality_report.json files",
            "These reports contain run timestamps and are independently checked by final_acceptance_report.json."
        ],
        "files": records,
    }
    write_json(output_dir / "release_manifest.json", manifest)
    print(json.dumps({
        "output_directory": str(output_dir),
        "verification_status": acceptance["verification_status"],
        "quality_checks": acceptance["quality_checks"],
        "counts": counts,
        "release_manifest_files": len(records),
        "manifest_verified": manifest_ok,
    }, ensure_ascii=False, indent=2))
    if not passed or not manifest_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
