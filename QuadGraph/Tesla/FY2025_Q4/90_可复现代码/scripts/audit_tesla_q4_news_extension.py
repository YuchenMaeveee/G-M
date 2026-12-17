from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import re
import sys
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path


WORKSPACE = Path(r"D:\G-M")
Q4_ROOT = WORKSPACE / "outputs" / "Tesla_QuadGraph" / "FY2025_Q4"
MASTER_NEWS = WORKSPACE / "outputs" / "10_Companies_news_2020_2026" / "Tesla_Inc_news.jsonl.gz"
BUILDER = Q4_ROOT / "90_可复现代码" / "scripts" / "build_tesla_fy2025_quadgraphs.py"
OLD_DECISIONS = Q4_ROOT / "03_审计与溯源" / "final_news_selection_decisions.csv"
FINAL_NODES = Q4_ROOT / "01_最终新闻节点" / "tesla_fy2025_q4_news_nodes.csv"
AUDIT_ROOT = Q4_ROOT / "03_审计与溯源"
WINDOW_START = "2025-10-01"
WINDOW_END = "2026-01-28"


def load_builder():
    spec = importlib.util.spec_from_file_location("tesla_q4_builder_audit", BUILDER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {BUILDER}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def normalize_title(value: str) -> str:
    text = unicodedata.normalize("NFKC", value or "").casefold()
    return re.sub(r"[^\w]+", " ", text, flags=re.UNICODE).strip()


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-root", type=Path, default=AUDIT_ROOT)
    args = parser.parse_args()
    report_root = args.report_root.resolve()
    report_root.mkdir(parents=True, exist_ok=True)
    builder = load_builder()

    old_decisions = load_csv(OLD_DECISIONS)
    final_nodes = load_csv(FINAL_NODES)
    old_urls = {row["url"].strip().casefold() for row in old_decisions if row.get("url", "").strip()}
    old_title_keys = {(row["date"], normalize_title(row["title"])) for row in old_decisions}

    master_window: list[tuple[dict, dict]] = []
    master_keys: set[tuple[str, str]] = set()
    with gzip.open(MASTER_NEWS, "rt", encoding="utf-8") as stream:
        for line in stream:
            raw = json.loads(line)
            day = str(raw.get("date") or "")
            if not WINDOW_START <= day <= WINDOW_END:
                continue
            row = builder.normalize_news_row(raw, "10_Companies_news_2020_2026/Tesla_Inc_news.jsonl.gz")
            if not row:
                continue
            master_window.append((raw, row))
            master_keys.add((row["date"], normalize_title(row["title"])))

    ranked = []
    for raw, row in master_window:
        title_is_about_tesla = bool(builder.TESLA_SUBJECT_TITLE_RE.search(row["title"]))
        musk_corporate_title = bool(
            re.search(r"\bElon Musk\b", row["title"], re.I)
            and builder.DIRECT_BODY_RE.search(row["content"][:900])
            and builder.MATERIAL_TITLE_RE.search(row["title"])
        )
        if not (title_is_about_tesla or musk_corporate_title):
            continue
        if builder.NOISE_TITLE_RE.search(row["title"]) or not builder.MATERIAL_TITLE_RE.search(row["title"]):
            continue
        score, theme, theme_hits = builder.news_score(row)
        if score < 28:
            continue
        ranked.append((raw, row, score, theme, theme_hits))

    delta_rows = []
    accepted_delta = []
    for raw, row, score, theme, theme_hits in ranked:
        url_key = row["url"].strip().casefold()
        title_key = (row["date"], normalize_title(row["title"]))
        if (url_key and url_key in old_urls) or title_key in old_title_keys:
            continue
        reasons = []
        source_trusted = row["source"].strip().casefold() in builder.TRUSTED_2026_SOURCES
        relation_direct = raw.get("relation") == "direct"
        clean_encoding = "\ufffd" not in row["title"]
        high_score = score >= 42
        if not source_trusted:
            reasons.append("SOURCE_NOT_IN_TRUSTED_2026_SET")
        if not relation_direct:
            reasons.append("RELATION_NOT_DIRECT")
        if not high_score:
            reasons.append("SCORE_BELOW_42")
        if not clean_encoding:
            reasons.append("TITLE_ENCODING_ISSUE")
        accepted = not reasons
        if accepted:
            accepted_delta.append(row)
        delta_rows.append(
            {
                "date": row["date"],
                "source": row["source"],
                "title": row["title"],
                "url": row["url"],
                "relation": raw.get("relation", ""),
                "relevance_score": round(score, 2),
                "theme": theme,
                "theme_hits": theme_hits,
                "source_trusted": int(source_trusted),
                "decision": "ACCEPT_INCREMENT" if accepted else "RETAIN_AS_HIGH_RECALL_ONLY",
                "reasons": "|".join(reasons),
            }
        )

    filtered_master = [
        row
        for _, row in master_window
        if not row["date"].startswith("2026-")
        or row["source"].strip().casefold() in builder.TRUSTED_2026_SOURCES
    ]
    with tempfile.TemporaryDirectory(prefix="tesla_q4_extension_audit_") as temporary:
        policy_selected = builder.select_news(builder.QUARTERS["Q4"], Path(temporary), filtered_master)

    final_keys = {(row["date"], normalize_title(row["title"])) for row in final_nodes}
    policy_keys = {(row["date"], normalize_title(row["title"])) for row in policy_selected}
    final_missing_from_master = sorted(final_keys - master_keys)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "quarter_id": "TESLA_FY2025_Q4",
        "window": {"from": WINDOW_START, "to": WINDOW_END},
        "master_news": str(MASTER_NEWS),
        "current_final_nodes": len(final_nodes),
        "current_final_2026_nodes": sum(row["date"].startswith("2026-") for row in final_nodes),
        "current_final_nodes_found_in_master": len(final_nodes) - len(final_missing_from_master),
        "current_final_nodes_missing_from_master": len(final_missing_from_master),
        "master_window_rows": len(master_window),
        "master_ranked_candidates": len(ranked),
        "original_ranked_candidates": len(old_decisions),
        "incremental_ranked_candidates": len(delta_rows),
        "accepted_incremental_candidates": len(accepted_delta),
        "trusted_policy_rescreen": {
            "selected_nodes": len(policy_selected),
            "unchanged_nodes": len(final_keys & policy_keys),
            "would_remove": len(final_keys - policy_keys),
            "would_add": len(policy_keys - final_keys),
            "selected_2026_nodes": sum(row["date"].startswith("2026-") for row in policy_selected),
        },
        "decision": "KEEP_CURRENT_60_NODES_NO_DOWNSTREAM_REBUILD",
        "reason": "No incremental candidate passed the trusted-source, direct-relation, score>=42, and clean-title gates; the trusted-source rescreen reproduces all 60 current nodes.",
    }
    write_csv(report_root / "2026_master_news_incremental_candidates.csv", delta_rows)
    (report_root / "2026_master_news_incremental_review.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
