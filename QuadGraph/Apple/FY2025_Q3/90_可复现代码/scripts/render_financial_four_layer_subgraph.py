#!/usr/bin/env python3
"""Render a compact, auditable four-layer Apple FY2025 Q3 subgraph."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


COMMUNITY_ID = "COMM:AAPL:48c92d844c98b83a4ee1"
DOCUMENT_IDS = ["DOC:AAPL:FY2025Q3:10Q", "DOC:AAPL:FY2025Q3:ECC"]
EVENT_IDS = [
    "EVENT:AAPL:cd747a84627dadc380c6",
    "EVENT:AAPL:eb68d11f50b500194de1",
    "EVENT:AAPL:c1f0959d44f86ba44381",
    "EVENT:AAPL:cc00c09dbd10f26781d4",
]
ATTRIBUTE_IDS = [
    "ATTR:AAPL:359e54a99a5a03a15e92",
    "ATTR:AAPL:769b04202548925a298d",
    "ATTR:AAPL:bab817d94bc323371477",
    "ATTR:AAPL:52720dde90d1dd03a387",
    "ATTR:AAPL:af57928f1cbe84c774c2",
]

LAYER_STYLE = {
    "COMMUNITY": {"edge": "#7652B5", "fill": "#F0EAF9", "band": "#F7F3FC"},
    "DOCUMENT": {"edge": "#347FAF", "fill": "#E8F2FA", "band": "#F1F7FC"},
    "KNOWLEDGE": {"edge": "#B66A17", "fill": "#FBEEDC", "band": "#FDF7EE"},
    "ATTRIBUTE": {"edge": "#21816A", "fill": "#E4F3EE", "band": "#EFF8F5"},
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def require_rows(rows: list[dict[str, str]], key: str, ids: list[str]) -> dict[str, dict[str, str]]:
    index = {row[key]: row for row in rows}
    missing = [node_id for node_id in ids if node_id not in index]
    if missing:
        raise RuntimeError(f"Missing required nodes in {key}: {missing}")
    return {node_id: index[node_id] for node_id in ids}


def value_label(row: dict[str, str]) -> str:
    if row["value_low"] and row["value_high"]:
        suffix = "%" if row["unit"] == "PERCENT" else f" {row['unit']}"
        return f"{float(row['value_low']):g}-{float(row['value_high']):g}{suffix}"
    if row["value_numeric"]:
        number = float(row["value_numeric"])
        if row["unit"] == "USD_MILLIONS":
            if abs(number) >= 1_000:
                return f"${number / 1_000:g}B"
            return f"${number:g}M"
        if row["unit"] == "PERCENT":
            return f"{number:g}%"
        return f"{number:g} {row['unit']}".strip()
    return row.get("value_text", "") or "n/a"


def draw_arrow(
    ax: Any,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str,
    *,
    width: float = 1.7,
    alpha: float = 0.85,
    dashed: bool = False,
    rad: float = 0.0,
    zorder: int = 2,
) -> None:
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=11,
        linewidth=width,
        linestyle="--" if dashed else "-",
        color=color,
        alpha=alpha,
        shrinkA=0,
        shrinkB=0,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(patch)


def render_financial_subgraph(project_root: Path, output_path: Path) -> dict[str, int]:
    project_root = project_root.resolve()
    output_path = output_path.resolve()
    node_rows = read_csv(project_root / "07_社区层与四层整合" / "unified_node_registry.csv")
    edge_rows = read_csv(project_root / "07_社区层与四层整合" / "unified_edge_registry.csv")
    attribute_rows = read_csv(project_root / "06_属性层" / "attribute_nodes.csv")

    chosen_ids = [COMMUNITY_ID, *DOCUMENT_IDS, *EVENT_IDS, *ATTRIBUTE_IDS]
    nodes = require_rows(node_rows, "node_id", chosen_ids)
    attributes = require_rows(attribute_rows, "attribute_id", ATTRIBUTE_IDS)

    positions = {
        COMMUNITY_ID: (0.43, 0.52),
        DOCUMENT_IDS[0]: (1.45, 0.70),
        DOCUMENT_IDS[1]: (1.45, 0.31),
        EVENT_IDS[0]: (2.55, 0.805),
        EVENT_IDS[1]: (2.55, 0.595),
        EVENT_IDS[2]: (2.55, 0.385),
        EVENT_IDS[3]: (2.55, 0.175),
        ATTRIBUTE_IDS[0]: (3.72, 0.82),
        ATTRIBUTE_IDS[1]: (3.72, 0.65),
        ATTRIBUTE_IDS[2]: (3.72, 0.48),
        ATTRIBUTE_IDS[3]: (3.72, 0.31),
        ATTRIBUTE_IDS[4]: (3.72, 0.14),
    }
    sizes = {
        "COMMUNITY": (0.78, 0.16),
        "DOCUMENT": (0.80, 0.14),
        "KNOWLEDGE": (0.92, 0.165),
        "ATTRIBUTE": (0.91, 0.13),
    }
    short_labels = {
        COMMUNITY_ID: ("C1", "Financial results, capital return\n& management guidance"),
        DOCUMENT_IDS[0]: ("D1", "Form 10-Q · FY2025 Q3"),
        DOCUMENT_IDS[1]: ("D2", "Earnings call · FY2025 Q3"),
        EVENT_IDS[0]: ("E1", "Financial results\nQ3 revenue USD 94.036B; net income USD 23.434B"),
        EVENT_IDS[1]: ("E2", "Capital return\nCommon-stock repurchases: USD 21.166B"),
        EVENT_IDS[2]: ("E3", "Tariff impact\nActual Q3 USD 800M; Q4 guidance USD 1.1B"),
        EVENT_IDS[3]: ("E4", "Guidance & outlook\nQ4 gross-margin guidance: 46%-47%"),
        ATTRIBUTE_IDS[0]: ("A1", f"Total net sales · {value_label(attributes[ATTRIBUTE_IDS[0]])}"),
        ATTRIBUTE_IDS[1]: ("A2", f"Net income · {value_label(attributes[ATTRIBUTE_IDS[1]])}"),
        ATTRIBUTE_IDS[2]: ("A3", f"Stock repurchased · {value_label(attributes[ATTRIBUTE_IDS[2]])}"),
        ATTRIBUTE_IDS[3]: ("A4", f"Gross margin guidance · {value_label(attributes[ATTRIBUTE_IDS[3]])}"),
        ATTRIBUTE_IDS[4]: ("A5", f"Tariff cost guidance · {value_label(attributes[ATTRIBUTE_IDS[4]])}"),
    }

    edge_lookup = {(row["source_id"], row["target_id"], row["relation_type"]): row for row in edge_rows}
    main_edges: list[dict[str, str]] = []
    direct_edges: list[dict[str, str]] = []

    for document_id in DOCUMENT_IDS:
        key = (COMMUNITY_ID, document_id, "CONTAINS_DOCUMENT")
        if key not in edge_lookup:
            raise RuntimeError(f"Missing required edge: {key}")
        main_edges.append(edge_lookup[key])

    for document_id in DOCUMENT_IDS:
        for event_id in EVENT_IDS:
            key = (document_id, event_id, "EVIDENCES")
            if key in edge_lookup:
                main_edges.append(edge_lookup[key])

    event_attribute_pairs = [
        (EVENT_IDS[0], ATTRIBUTE_IDS[0]),
        (EVENT_IDS[0], ATTRIBUTE_IDS[1]),
        (EVENT_IDS[1], ATTRIBUTE_IDS[2]),
        (EVENT_IDS[3], ATTRIBUTE_IDS[3]),
        (EVENT_IDS[2], ATTRIBUTE_IDS[4]),
    ]
    for event_id, attribute_id in event_attribute_pairs:
        key = (event_id, attribute_id, "HAS_NUMERIC_EVIDENCE")
        if key not in edge_lookup:
            raise RuntimeError(f"Missing required edge: {key}")
        main_edges.append(edge_lookup[key])

    for attribute_id in ATTRIBUTE_IDS:
        document_id = attributes[attribute_id]["primary_source_document_id"]
        key = (document_id, attribute_id, "EVIDENCES_ATTRIBUTE")
        if key not in edge_lookup:
            raise RuntimeError(f"Missing required edge: {key}")
        direct_edges.append(edge_lookup[key])

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })
    fig, ax = plt.subplots(figsize=(20, 11.5), facecolor="white")
    ax.set_xlim(-0.15, 4.30)
    ax.set_ylim(-0.10, 1.16)
    ax.axis("off")

    layer_columns = [
        ("COMMUNITY", 0.02, 0.86, "Community Layer", "retrieval aggregation"),
        ("DOCUMENT", 1.02, 0.86, "Document Layer", "10-Q and earnings call"),
        ("KNOWLEDGE", 2.08, 0.96, "Knowledge Layer", "verified corporate events"),
        ("ATTRIBUTE", 3.23, 1.02, "Attribute Layer", "numeric observations"),
    ]
    for layer, x, width, title, subtitle in layer_columns:
        style = LAYER_STYLE[layer]
        band = FancyBboxPatch(
            (x, 0.02), width, 0.93,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            facecolor=style["band"], edgecolor="none", zorder=0,
        )
        ax.add_patch(band)
        ax.text(x + 0.04, 0.925, title, ha="left", va="top", fontsize=15, weight="bold", color=style["edge"])
        ax.text(x + 0.04, 0.890, subtitle, ha="left", va="top", fontsize=9.5, color="#607685")

    relation_headers = [
        (0.94, "R1  CONTAINS_DOCUMENT"),
        (2.00, "R2  EVIDENCES"),
        (3.15, "R3  HAS_NUMERIC_EVIDENCE"),
    ]
    for x, label in relation_headers:
        ax.text(
            x, 0.985, label, ha="center", va="center", fontsize=8.2, color="#526A79",
            bbox={"boxstyle": "round,pad=0.25", "fc": "white", "ec": "#D7E0E6", "lw": 0.8},
            zorder=8,
        )

    # Light dashed shortcuts preserve the direct document-to-number provenance.
    for index, row in enumerate(direct_edges):
        source = positions[row["source_id"]]
        target = positions[row["target_id"]]
        source_width = sizes[nodes[row["source_id"]]["layer"]][0]
        target_width = sizes[nodes[row["target_id"]]["layer"]][0]
        draw_arrow(
            ax,
            (source[0] + source_width / 2, source[1]),
            (target[0] - target_width / 2, target[1]),
            "#8598A5",
            width=1.05,
            alpha=0.30,
            dashed=True,
            rad=(0.11 if index % 2 == 0 else -0.08),
            zorder=1,
        )

    relation_colors = {
        "CONTAINS_DOCUMENT": "#627E91",
        "EVIDENCES": "#8B6947",
        "HAS_NUMERIC_EVIDENCE": "#297E6B",
    }
    for row in main_edges:
        source = positions[row["source_id"]]
        target = positions[row["target_id"]]
        source_width = sizes[nodes[row["source_id"]]["layer"]][0]
        target_width = sizes[nodes[row["target_id"]]["layer"]][0]
        delta_y = target[1] - source[1]
        rad = max(-0.07, min(0.07, -delta_y * 0.12))
        draw_arrow(
            ax,
            (source[0] + source_width / 2, source[1]),
            (target[0] - target_width / 2, target[1]),
            relation_colors[row["relation_type"]],
            width=1.75,
            alpha=0.82,
            rad=rad,
            zorder=2,
        )

    for node_id in chosen_ids:
        row = nodes[node_id]
        layer = row["layer"]
        x, y = positions[node_id]
        width, height = sizes[layer]
        style = LAYER_STYLE[layer]
        code, label = short_labels[node_id]
        node = FancyBboxPatch(
            (x - width / 2, y - height / 2), width, height,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            facecolor="white" if layer == "COMMUNITY" else style["fill"],
            edgecolor=style["edge"], linewidth=2.0,
            linestyle="--" if layer == "COMMUNITY" else "-",
            zorder=5,
        )
        ax.add_patch(node)
        if layer == "KNOWLEDGE":
            event_title, event_summary = label.split("\n", 1)
            ax.text(x, y + 0.043, f"{code}  {event_title}", ha="center", va="center", fontsize=10.0, color="#173247", weight="semibold", zorder=6)
            ax.text(x, y - 0.002, event_summary, ha="center", va="center", fontsize=7.8, color="#314B5D", zorder=6)
            ax.text(x, y - 0.055, node_id, ha="center", va="center", fontsize=5.5, color="#687D8B", zorder=6)
        else:
            ax.text(x, y + 0.020, f"{code}  {label}", ha="center", va="center", fontsize=10.1, color="#173247", weight="semibold", zorder=6)
            ax.text(x, y - height * 0.30, node_id, ha="center", va="center", fontsize=5.8, color="#687D8B", zorder=6)

    ax.text(0.02, 1.115, "Apple FY2025 Q3: Real Four-Layer Financial Subgraph", fontsize=25, weight="bold", color="#173247", ha="left", va="top")
    ax.text(
        0.02, 1.067,
        f"A compact, auditable slice of the {len(node_rows)}-node / {len(edge_rows):,}-edge QuadGraph",
        fontsize=12.5, color="#5D7180", ha="left", va="top",
    )
    shown_edges = len(main_edges) + len(direct_edges)
    ax.text(
        4.25, 1.105, f"{len(chosen_ids)} real nodes · {shown_edges} real edges",
        ha="right", va="top", fontsize=11, color="#173247",
        bbox={"boxstyle": "round,pad=0.55", "fc": "#EDF3F7", "ec": "none"},
    )

    legend_y = -0.018
    ax.plot([0.02, 0.13], [legend_y, legend_y], color="#627E91", linewidth=1.9, clip_on=False)
    ax.text(0.15, legend_y, "R1: community groups a source document", va="center", fontsize=8.4, color="#526A79")
    ax.plot([1.16, 1.27], [legend_y, legend_y], color="#8B6947", linewidth=1.9, clip_on=False)
    ax.text(1.29, legend_y, "R2: document provides evidence for an event", va="center", fontsize=8.4, color="#526A79")
    ax.plot([2.52, 2.63], [legend_y, legend_y], color="#297E6B", linewidth=1.9, clip_on=False)
    ax.text(2.65, legend_y, "R3: event is supported by a numeric observation", va="center", fontsize=8.4, color="#526A79")
    ax.plot([0.52, 0.66], [-0.065, -0.065], color="#8598A5", linewidth=1.2, linestyle="--", alpha=0.60, clip_on=False)
    ax.text(0.68, -0.065, "R4 EVIDENCES_ATTRIBUTE: document directly supports the attribute value (dashed shortcut)", va="center", fontsize=8.4, color="#526A79")
    ax.text(4.25, -0.065, "C1 is candidate-only; E1-E4 and A1-A5 are verified.", ha="right", va="center", fontsize=8.4, color="#7C5D20")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"nodes": len(chosen_ids), "main_edges": len(main_edges), "direct_edges": len(direct_edges), "edges": shown_edges}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output_path = args.output or args.project_root / "09_最终验收与交付" / "figures" / "05_financial_four_layer_local_subgraph.png"
    summary = render_financial_subgraph(args.project_root, output_path)
    print(f"Rendered {summary['nodes']} nodes and {summary['edges']} edges to {output_path.resolve()}")


if __name__ == "__main__":
    main()
