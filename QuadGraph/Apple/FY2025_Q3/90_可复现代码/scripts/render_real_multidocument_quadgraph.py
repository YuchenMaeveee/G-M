#!/usr/bin/env python3
"""Render a presentation-style, real multi-document QuadGraph subgraph."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


COMMUNITIES = {
    "investment": "COMM:AAPL:a24172b2465290fa8297",
    "finance": "COMM:AAPL:48c92d844c98b83a4ee1",
}
DOCUMENTS = {
    "10q": "DOC:AAPL:FY2025Q3:10Q",
    "ecc": "DOC:AAPL:FY2025Q3:ECC",
    "news1": "NEWS:AAPL:20250515:c8b5a4d9ad82",
    "news2": "NEWS:AAPL:20250516:968141304c7a",
    "news3": "NEWS:AAPL:20250519:e392f056099d",
}
ENTITIES = {
    "apple": "COMPANY:AAPL",
    "iphone": "PRODUCT:IPHONE",
    "apple_intelligence": "GEO:CHINA",
    "ai": "GEO:INDIA",
    "us": "GEO:UNITED_STATES",
    "tariffs": "POLICY:TARIFFS",
}
EVENTS = {
    "financial": "EVENT:AAPL:cd747a84627dadc380c6",
    "capital": "EVENT:AAPL:eb68d11f50b500194de1",
    "investment": "EVENT:AAPL:be7af5bb10be282e3384",
    "tariff": "EVENT:AAPL:c1f0959d44f86ba44381",
    "guidance": "EVENT:AAPL:cc00c09dbd10f26781d4",
}
ATTRIBUTES = {
    "revenue": "ATTR:AAPL:359e54a99a5a03a15e92",
    "net_income": "ATTR:AAPL:769b04202548925a298d",
    "buyback": "ATTR:AAPL:bab817d94bc323371477",
    "tariff_cost": "ATTR:AAPL:af57928f1cbe84c774c2",
    "gross_margin": "ATTR:AAPL:52720dde90d1dd03a387",
}

LAYER_STYLE = {
    "COMMUNITY": {"edge": "#6845C6", "fill": "#F3EEFC", "band": "#F8F5FD"},
    "DOCUMENT": {"edge": "#1670B8", "fill": "#EAF4FC", "band": "#F1F8FD"},
    "KNOWLEDGE": {"edge": "#B8630B", "fill": "#FFF0DB", "band": "#FFF8ED"},
    "ATTRIBUTE": {"edge": "#07826D", "fill": "#E7F6F1", "band": "#F0FAF7"},
}
ENTITY_STYLE = {
    "company": ("#C83E67", "#FFF0F4"),
    "product": ("#2776B8", "#EDF6FD"),
    "geo": ("#C77A19", "#FFF5E8"),
    "policy": ("#6745A6", "#F4EFFB"),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def require_nodes(rows: list[dict[str, str]], node_ids: list[str]) -> dict[str, dict[str, str]]:
    index = {row["node_id"]: row for row in rows}
    missing = [node_id for node_id in node_ids if node_id not in index]
    if missing:
        raise RuntimeError(f"Missing selected nodes: {missing}")
    return {node_id: index[node_id] for node_id in node_ids}


def draw_arrow(
    ax: Any,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str,
    *,
    rad: float = 0.0,
    width: float = 1.4,
    alpha: float = 0.72,
    dashed: bool = False,
    zorder: int = 1,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=10,
            linewidth=width,
            linestyle="--" if dashed else "-",
            color=color,
            alpha=alpha,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
    )


def draw_edge_label(
    ax: Any,
    start: tuple[float, float],
    end: tuple[float, float],
    text: str,
    color: str,
    *,
    t: float = 0.5,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
) -> None:
    x = start[0] + (end[0] - start[0]) * t + offset_x
    y = start[1] + (end[1] - start[1]) * t + offset_y
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=6.0,
        color=color,
        bbox={"boxstyle": "round,pad=0.13", "fc": "white", "ec": "none", "alpha": 0.90},
        zorder=4,
    )


def draw_box(
    ax: Any,
    center: tuple[float, float],
    size: tuple[float, float],
    edge: str,
    fill: str,
    code: str,
    title: str,
    detail: str,
    node_id: str,
    *,
    dashed: bool = False,
    title_size: float = 9.2,
    detail_size: float = 7.4,
) -> None:
    x, y = center
    width, height = size
    ax.add_patch(
        FancyBboxPatch(
            (x - width / 2, y - height / 2),
            width,
            height,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            facecolor=fill,
            edgecolor=edge,
            linewidth=1.8,
            linestyle="--" if dashed else "-",
            zorder=5,
        )
    )
    ax.text(x, y + height * 0.25, f"{code}  {title}", ha="center", va="center", fontsize=title_size, weight="bold", color="#173247", zorder=6)
    ax.text(x, y - 0.002, detail, ha="center", va="center", fontsize=detail_size, color="#39576A", linespacing=1.22, zorder=6)
    ax.text(x, y - height * 0.34, node_id, ha="center", va="center", fontsize=4.7, color="#718591", zorder=6)


def render_real_multidocument_quadgraph(project_root: Path, output_path: Path) -> dict[str, int]:
    project_root = project_root.resolve()
    output_path = output_path.resolve()
    all_nodes = read_csv(project_root / "07_社区层与四层整合" / "unified_node_registry.csv")
    all_edges = read_csv(project_root / "07_社区层与四层整合" / "unified_edge_registry.csv")

    selected_ids = [*COMMUNITIES.values(), *DOCUMENTS.values(), *ENTITIES.values(), *EVENTS.values(), *ATTRIBUTES.values()]
    nodes = require_nodes(all_nodes, selected_ids)
    edge_index = {(row["source_id"], row["target_id"], row["relation_type"]): row for row in all_edges}

    selected_edges: list[dict[str, str]] = []

    def add_edge(source: str, target: str, relation: str) -> None:
        key = (source, target, relation)
        if key not in edge_index:
            raise RuntimeError(f"Missing selected edge: {key}")
        selected_edges.append(edge_index[key])

    community_document_pairs = [
        (COMMUNITIES["finance"], DOCUMENTS["10q"]),
        (COMMUNITIES["finance"], DOCUMENTS["ecc"]),
        (COMMUNITIES["investment"], DOCUMENTS["news1"]),
        (COMMUNITIES["investment"], DOCUMENTS["news2"]),
        (COMMUNITIES["investment"], DOCUMENTS["news3"]),
    ]
    for source, target in community_document_pairs:
        add_edge(source, target, "CONTAINS_DOCUMENT")

    document_event_pairs = [
        (DOCUMENTS["10q"], EVENTS["financial"]),
        (DOCUMENTS["10q"], EVENTS["capital"]),
        (DOCUMENTS["10q"], EVENTS["tariff"]),
        (DOCUMENTS["ecc"], EVENTS["financial"]),
        (DOCUMENTS["ecc"], EVENTS["tariff"]),
        (DOCUMENTS["ecc"], EVENTS["guidance"]),
        (DOCUMENTS["news1"], EVENTS["investment"]),
        (DOCUMENTS["news2"], EVENTS["investment"]),
        (DOCUMENTS["news3"], EVENTS["investment"]),
    ]
    for source, target in document_event_pairs:
        add_edge(source, target, "EVIDENCES")

    semantic_pairs = [
        (EVENTS["financial"], ENTITIES["apple"], "INVOLVES_COMPANY"),
        (EVENTS["financial"], ENTITIES["iphone"], "AFFECTS_PRODUCT"),
        (EVENTS["capital"], ENTITIES["apple"], "INVOLVES_COMPANY"),
        (EVENTS["investment"], ENTITIES["apple"], "INVOLVES_COMPANY"),
        (EVENTS["investment"], ENTITIES["iphone"], "AFFECTS_PRODUCT"),
        (EVENTS["investment"], ENTITIES["apple_intelligence"], "OCCURRED_IN_MARKET"),
        (EVENTS["investment"], ENTITIES["ai"], "OCCURRED_IN_MARKET"),
        (EVENTS["investment"], ENTITIES["us"], "OCCURRED_IN_MARKET"),
        (EVENTS["tariff"], ENTITIES["tariffs"], "INVOLVES_POLICY_OR_TECHNOLOGY"),
        (EVENTS["tariff"], ENTITIES["us"], "OCCURRED_IN_MARKET"),
        (EVENTS["guidance"], ENTITIES["apple"], "INVOLVES_COMPANY"),
    ]
    for source, target, relation in semantic_pairs:
        add_edge(source, target, relation)

    event_attribute_pairs = [
        (EVENTS["financial"], ATTRIBUTES["revenue"]),
        (EVENTS["financial"], ATTRIBUTES["net_income"]),
        (EVENTS["capital"], ATTRIBUTES["buyback"]),
        (EVENTS["tariff"], ATTRIBUTES["tariff_cost"]),
        (EVENTS["guidance"], ATTRIBUTES["gross_margin"]),
    ]
    for source, target in event_attribute_pairs:
        add_edge(source, target, "HAS_NUMERIC_EVIDENCE")

    pos = {
        COMMUNITIES["finance"]: (0.40, 0.74),
        COMMUNITIES["investment"]: (0.40, 0.28),
        DOCUMENTS["10q"]: (1.37, 0.84),
        DOCUMENTS["ecc"]: (1.37, 0.66),
        DOCUMENTS["news1"]: (1.37, 0.46),
        DOCUMENTS["news2"]: (1.37, 0.28),
        DOCUMENTS["news3"]: (1.37, 0.10),
        ENTITIES["apple"]: (2.28, 0.88),
        ENTITIES["iphone"]: (2.28, 0.72),
        ENTITIES["apple_intelligence"]: (2.28, 0.56),
        ENTITIES["ai"]: (2.28, 0.40),
        ENTITIES["us"]: (2.28, 0.24),
        ENTITIES["tariffs"]: (2.28, 0.08),
        EVENTS["financial"]: (3.28, 0.86),
        EVENTS["capital"]: (3.28, 0.67),
        EVENTS["investment"]: (3.28, 0.47),
        EVENTS["tariff"]: (3.28, 0.27),
        EVENTS["guidance"]: (3.28, 0.08),
        ATTRIBUTES["revenue"]: (4.53, 0.88),
        ATTRIBUTES["net_income"]: (4.53, 0.70),
        ATTRIBUTES["buyback"]: (4.53, 0.52),
        ATTRIBUTES["tariff_cost"]: (4.53, 0.31),
        ATTRIBUTES["gross_margin"]: (4.53, 0.10),
    }
    sizes = {
        "COMMUNITY": (0.67, 0.18),
        "DOCUMENT": (0.82, 0.145),
        "ENTITY": (0.55, 0.105),
        "EVENT": (0.80, 0.145),
        "ATTRIBUTE": (0.88, 0.145),
    }

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })
    fig, ax = plt.subplots(figsize=(24, 15), facecolor="white")
    ax.set_xlim(-0.04, 5.06)
    ax.set_ylim(-0.10, 1.20)
    ax.axis("off")

    bands = [
        ("COMMUNITY", 0.01, 0.77, "社区层", "按主题聚合相关披露"),
        ("DOCUMENT", 0.83, 1.02, "文档层", "真实原始证据来源"),
        ("KNOWLEDGE", 1.91, 1.83, "知识层", "实体、事件及语义关系"),
        ("ATTRIBUTE", 3.80, 1.22, "属性层", "带时间上下文的数值观察"),
    ]
    for layer, x, width, title, subtitle in bands:
        style = LAYER_STYLE[layer]
        ax.add_patch(FancyBboxPatch((x, 0.005), width, 1.01, boxstyle="round,pad=0.012,rounding_size=0.025", facecolor=style["band"], edgecolor="none", zorder=0))
        ax.text(x + 0.05, 0.985, title, fontsize=18, weight="bold", color=style["edge"], ha="left", va="top")
        ax.text(x + 0.05, 0.945, subtitle, fontsize=10.5, color="#587082", ha="left", va="top")
    ax.text(2.03, 0.905, "实体", fontsize=9.5, weight="bold", color="#8D632C", ha="center")
    ax.text(3.28, 0.945, "事件", fontsize=9.5, weight="bold", color="#8D632C", ha="center")

    widths = {}
    for node_id in selected_ids:
        layer = nodes[node_id]["layer"]
        if layer != "KNOWLEDGE":
            widths[node_id] = sizes[layer][0]
        elif node_id in ENTITIES.values():
            widths[node_id] = sizes["ENTITY"][0]
        else:
            widths[node_id] = sizes["EVENT"][0]

    relation_colors = {
        "CONTAINS_DOCUMENT": "#64558B",
        "EVIDENCES": "#A06125",
        "SEMANTIC": "#C17A28",
        "HAS_NUMERIC_EVIDENCE": "#07826D",
    }
    relation_labels = {
        "CONTAINS_DOCUMENT": "包含文档",
        "EVIDENCES": "证据支持",
        "INVOLVES_COMPANY": "涉及公司",
        "AFFECTS_PRODUCT": "影响产品",
        "OCCURRED_IN_MARKET": "发生市场",
        "INVOLVES_POLICY_OR_TECHNOLOGY": "涉及政策",
        "HAS_NUMERIC_EVIDENCE": "数值证据",
    }
    semantic_label_t = {
        EVENTS["financial"]: 0.42,
        EVENTS["capital"]: 0.58,
        EVENTS["investment"]: 0.42,
        EVENTS["tariff"]: 0.62,
        EVENTS["guidance"]: 0.50,
    }
    source_label_occurrence: dict[str, int] = {}
    for row in selected_edges:
        source = row["source_id"]
        target = row["target_id"]
        sx, sy = pos[source]
        tx, ty = pos[target]
        if row["relation_type"] == "CONTAINS_DOCUMENT":
            color, width, alpha = relation_colors["CONTAINS_DOCUMENT"], 1.45, 0.72
        elif row["relation_type"] == "EVIDENCES":
            color, width, alpha = relation_colors["EVIDENCES"], 1.25, 0.58
        elif row["relation_type"] == "HAS_NUMERIC_EVIDENCE":
            color, width, alpha = relation_colors["HAS_NUMERIC_EVIDENCE"], 1.65, 0.82
        else:
            color, width, alpha = relation_colors["SEMANTIC"], 1.05, 0.46
        direction = 1 if tx >= sx else -1
        start = (sx + direction * widths[source] / 2, sy)
        end = (tx - direction * widths[target] / 2, ty)
        delta = ty - sy
        rad = max(-0.16, min(0.16, -delta * 0.16))
        draw_arrow(ax, start, end, color, rad=rad, width=width, alpha=alpha)
        occurrence = source_label_occurrence.get(source, 0)
        source_label_occurrence[source] = occurrence + 1
        relation = row["relation_type"]
        if relation == "CONTAINS_DOCUMENT":
            label_t = 0.50
            label_offset_y = (occurrence - 1) * 0.004
        elif relation == "EVIDENCES":
            # Keep repeated evidence labels in the gap immediately after the document column.
            label_t = 0.16
            label_offset_y = (occurrence - 1) * 0.006
        elif relation == "HAS_NUMERIC_EVIDENCE":
            label_t = 0.50
            label_offset_y = (occurrence - 1) * 0.003
        else:
            label_t = semantic_label_t.get(source, 0.50)
            label_offset_y = (occurrence - 2) * 0.004
        draw_edge_label(
            ax,
            start,
            end,
            relation_labels[relation],
            color,
            t=label_t,
            offset_y=label_offset_y,
        )

    # Relation labels are placed once per bundle; the footer gives exact semantics.
    relation_badges = [
        (0.82, 1.035, "R1  CONTAINS_DOCUMENT"),
        (1.91, 1.035, "R2  EVIDENCES"),
        (2.77, 1.035, "R3  知识语义关系"),
        (3.78, 1.035, "R4  HAS_NUMERIC_EVIDENCE"),
    ]
    for x, y, label in relation_badges:
        ax.text(x, y, label, fontsize=8.2, color="#526A79", ha="center", va="center", bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#D7E0E6", "lw": 0.8}, zorder=9)

    # Community nodes.
    draw_box(ax, pos[COMMUNITIES["finance"]], sizes["COMMUNITY"], LAYER_STYLE["COMMUNITY"]["edge"], "white", "C1", "财务表现与资本配置", "收入、利润、回购、\n关税影响和业绩指引", COMMUNITIES["finance"], dashed=True, title_size=10.0)
    draw_box(ax, pos[COMMUNITIES["investment"]], sizes["COMMUNITY"], LAYER_STYLE["COMMUNITY"]["edge"], "white", "C2", "供应链调整", "中印美生产布局、关税\n与制造地点调整", COMMUNITIES["investment"], dashed=True, title_size=10.0)

    # Document nodes.
    document_labels = [
        ("D1", "SEC 10-Q · FY2025 Q3", "Apple公司季报\n2025-08-01", DOCUMENTS["10q"]),
        ("D2", "财报电话会 · FY2025 Q3", "管理层问答与Q4指引\n2025-08-01", DOCUMENTS["ecc"]),
        ("D3", "制造地点新闻", "Trump要求Apple在美国制造\n2025-05-15", DOCUMENTS["news1"]),
        ("D4", "供应链分析", "iPhone产能迁移的现实约束\n2025-05-16", DOCUMENTS["news2"]),
        ("D5", "供应链评论", "美国本土生产可行性讨论\n2025-05-19", DOCUMENTS["news3"]),
    ]
    for code, title, detail, node_id in document_labels:
        draw_box(ax, pos[node_id], sizes["DOCUMENT"], LAYER_STYLE["DOCUMENT"]["edge"], "white", code, title, detail, node_id, title_size=8.5, detail_size=7.2)

    # Entity nodes.
    entity_labels = [
        ("K1", "Apple Inc.", "公司", ENTITIES["apple"], "company"),
        ("K2", "iPhone", "产品", ENTITIES["iphone"], "product"),
        ("K3", "中国", "市场", ENTITIES["apple_intelligence"], "geo"),
        ("K4", "印度", "市场", ENTITIES["ai"], "geo"),
        ("K5", "美国", "市场", ENTITIES["us"], "geo"),
        ("K6", "关税", "政策", ENTITIES["tariffs"], "policy"),
    ]
    for code, title, detail, node_id, kind in entity_labels:
        edge, fill = ENTITY_STYLE[kind]
        draw_box(ax, pos[node_id], sizes["ENTITY"], edge, fill, code, title, detail, node_id, title_size=8.3, detail_size=6.8)

    # Event nodes.
    event_labels = [
        ("E1", "FY2025 Q3财务结果", "收入940.36亿美元\n净利润234.34亿美元", EVENTS["financial"]),
        ("E2", "资本回报", "本季度普通股回购\n211.66亿美元", EVENTS["capital"]),
        ("E3", "供应链调整", "中国、印度与美国\n制造地点变化", EVENTS["investment"]),
        ("E4", "关税影响", "Q3实际8亿美元\nQ4预计11亿美元", EVENTS["tariff"]),
        ("E5", "管理层指引", "Q4毛利率指引\n46%–47%", EVENTS["guidance"]),
    ]
    for code, title, detail, node_id in event_labels:
        draw_box(ax, pos[node_id], sizes["EVENT"], LAYER_STYLE["KNOWLEDGE"]["edge"], "#FFF1DC", code, title, detail, node_id, title_size=8.7, detail_size=7.1)

    # Attribute nodes.
    attribute_labels = [
        ("A1", "总净销售额", "940.36亿美元\nFY2025 Q3实际值", ATTRIBUTES["revenue"]),
        ("A2", "净利润", "234.34亿美元\nFY2025 Q3实际值", ATTRIBUTES["net_income"]),
        ("A3", "普通股回购", "211.66亿美元\nFY2025 Q3实际值", ATTRIBUTES["buyback"]),
        ("A4", "关税成本指引", "约11亿美元\nFY2025 Q4前瞻值", ATTRIBUTES["tariff_cost"]),
        ("A5", "毛利率指引", "46%–47%\nFY2025 Q4区间", ATTRIBUTES["gross_margin"]),
    ]
    for code, title, detail, node_id in attribute_labels:
        draw_box(ax, pos[node_id], sizes["ATTRIBUTE"], LAYER_STYLE["ATTRIBUTE"]["edge"], "white", code, title, detail, node_id, title_size=8.8, detail_size=7.2)

    ax.text(0.03, 1.155, "苹果 FY2025 Q3：真实多文档金融知识图谱", fontsize=25, weight="bold", color="#112F57", ha="left", va="top")
    ax.text(0.03, 1.107, "基于当前QuadGraph注册表：10-Q、财报电话会、财务期内供应链新闻、实体、事件与数值属性", fontsize=12.5, color="#557087", ha="left", va="top")
    ax.text(5.00, 1.145, f"{len(selected_ids)}个真实节点 · {len(selected_edges)}条真实关系 · 5份文档", fontsize=10.5, color="#173247", ha="right", va="top", bbox={"boxstyle": "round,pad=0.55", "fc": "#EDF3F7", "ec": "none"})

    legend_items = [
        (0.03, "#64558B", "R1：社区包含文档"),
        (1.18, "#A06125", "R2：文档为事件提供证据"),
        (2.55, "#C17A28", "R3：事件涉及公司/产品/市场/政策"),
        (4.12, "#07826D", "R4：事件具有数值证据"),
    ]
    for x, color, text in legend_items:
        ax.plot([x, x + 0.14], [-0.035, -0.035], color=color, linewidth=2.2, clip_on=False)
        ax.text(x + 0.17, -0.035, text, fontsize=8.8, color="#526A79", va="center", ha="left")
    ax.text(0.03, -0.077, "每条展示边均直接标注关系；实线对应统一边表中的真实关系。社区是候选检索结构，所选事件和属性均为自动核验状态。", fontsize=8.8, color="#7C5D20", ha="left", va="center")
    ax.text(5.00, -0.077, f"图中仅展示完整图谱的可读子图，不代表全部{len(all_nodes)}个节点和{len(all_edges):,}条边。", fontsize=8.8, color="#657B89", ha="right", va="center")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"nodes": len(selected_ids), "edges": len(selected_edges), "documents": len(DOCUMENTS)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output_path = args.output or args.project_root / "09_最终验收与交付" / "figures" / "06_real_multidocument_quadgraph.png"
    summary = render_real_multidocument_quadgraph(args.project_root, output_path)
    print(f"Rendered {summary['nodes']} nodes, {summary['edges']} edges, and {summary['documents']} documents to {output_path.resolve()}")


if __name__ == "__main__":
    main()
