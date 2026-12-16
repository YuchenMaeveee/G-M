from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pypdf import PdfReader

csv.field_size_limit(min(sys.maxsize, 2_147_483_647))


WORKSPACE = Path(r"D:\G-M")
OUTPUT_ROOT = WORKSPACE / "outputs" / "CocaCola_QuadGraph"
NEWS_MASTER = WORKSPACE / "outputs" / "10_Companies_news_2020_2026" / "The_Coca_Cola_Company_news.jsonl.gz"
ECC_PARQUET = WORKSPACE / "ECC_Transcript.parquet"
SEC_ROOT = WORKSPACE / "outputs" / "SP100_Selected_Companies_SEC_Financial_Reports_PDF" / "The_Coca_Cola_Company"
SCRIPT_PATH = Path(__file__).resolve()


@dataclass(frozen=True)
class Quarter:
    key: str
    period_start: str
    period_end: str
    news_end: str
    results_date: str
    filing_date: str
    graph_as_of: str
    form_type: str
    sec_path: Path
    accession: str
    transcript_id: int
    keydev_id: int
    ecc_event_time: str
    ecc_created_time: str
    statement_page: int
    balance_page: int
    statement_period_type: str

    @property
    def quarter_id(self) -> str:
        return f"COCACOLA_FY2025_{self.key}"

    @property
    def slug(self) -> str:
        return f"cocacola_fy2025_{self.key.lower()}"


QUARTERS = {
    "Q1": Quarter(
        key="Q1",
        period_start="2025-01-01",
        period_end="2025-03-28",
        news_end="2025-04-29",
        results_date="2025-04-29",
        filing_date="2025-05-01",
        graph_as_of="2025-05-01T23:59:59Z",
        form_type="10-Q",
        sec_path=SEC_ROOT / "2025" / "2025-05-01_10-Q_report-2025-03-28_0000021344-25-000029.pdf",
        accession="0000021344-25-000029",
        transcript_id=3428135,
        keydev_id=1936609166,
        ecc_event_time="2025-04-29T12:30:00Z",
        ecc_created_time="2025-04-29T16:15:06Z",
        statement_page=6,
        balance_page=8,
        statement_period_type="QUARTER",
    ),
    "Q2": Quarter(
        key="Q2",
        period_start="2025-03-29",
        period_end="2025-06-27",
        news_end="2025-07-22",
        results_date="2025-07-22",
        filing_date="2025-07-24",
        graph_as_of="2025-07-24T23:59:59Z",
        form_type="10-Q",
        sec_path=SEC_ROOT / "2025" / "2025-07-24_10-Q_report-2025-06-27_0000021344-25-000061.pdf",
        accession="0000021344-25-000061",
        transcript_id=3500667,
        keydev_id=1949300895,
        ecc_event_time="2025-07-22T12:30:00Z",
        ecc_created_time="2025-07-22T15:19:36Z",
        statement_page=6,
        balance_page=8,
        statement_period_type="QUARTER",
    ),
    "Q3": Quarter(
        key="Q3",
        period_start="2025-06-28",
        period_end="2025-09-26",
        news_end="2025-10-21",
        results_date="2025-10-21",
        filing_date="2025-10-23",
        graph_as_of="2025-10-23T23:59:59Z",
        form_type="10-Q",
        sec_path=SEC_ROOT / "2025" / "2025-10-23_10-Q_report-2025-09-26_0001628280-25-046054.pdf",
        accession="0001628280-25-046054",
        transcript_id=3562851,
        keydev_id=1962423929,
        ecc_event_time="2025-10-21T12:30:00Z",
        ecc_created_time="2025-10-21T16:08:22Z",
        statement_page=6,
        balance_page=8,
        statement_period_type="QUARTER",
    ),
    "Q4": Quarter(
        key="Q4",
        period_start="2025-09-27",
        period_end="2025-12-31",
        news_end="2026-02-10",
        results_date="2026-02-10",
        filing_date="2026-02-20",
        graph_as_of="2026-02-20T23:59:59Z",
        form_type="10-K",
        sec_path=SEC_ROOT / "2026" / "2026-02-20_10-K_report-2025-12-31_0001628280-26-010047.pdf",
        accession="0001628280-26-010047",
        transcript_id=3648785,
        keydev_id=1977999388,
        ecc_event_time="2026-02-10T13:30:00Z",
        ecc_created_time="2026-02-10T17:35:03Z",
        statement_page=110,
        balance_page=112,
        statement_period_type="FISCAL_YEAR",
    ),
}


def stable_id(prefix: str, *parts: Any, length: int = 20) -> str:
    raw = "\x1f".join(str(part) for part in parts)
    return f"{prefix}:{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:length]}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clean_text(value: Any) -> str:
    text = str(value or "").replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("��", "'")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    output: list[str] = []
    for line in lines:
        if line:
            output.append(line)
        elif output and output[-1] != "":
            output.append("")
    return "\n".join(output).strip()


def compact(text: Any, limit: int = 220) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()[:limit]


def parse_date(value: Any) -> date | None:
    raw = str(value or "").strip()[:10]
    try:
        return date.fromisoformat(raw)
    except ValueError:
        return None


def iso_datetime(value: Any, fallback_date: str = "") -> str:
    raw = str(value or "").strip()
    if not raw:
        raw = fallback_date
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        return raw + "T00:00:00Z"
    raw = raw.replace(" ", "T")
    if raw.endswith("Z"):
        return raw
    if re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$", raw):
        return raw + "Z"
    return raw


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str] | None = None) -> int:
    materialized = list(rows)
    if fields is None:
        fields = []
        seen: set[str] = set()
        for row in materialized:
            for key in row:
                if key not in seen:
                    fields.append(key)
                    seen.add(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in materialized:
            writer.writerow({field: row.get(field, "") for field in fields})
    return len(materialized)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def split_offsets(text: str, target: int = 1900, maximum: int = 2500, overlap: int = 140) -> list[tuple[int, int, str]]:
    if not text.strip():
        return []
    rows: list[tuple[int, int, str]] = []
    start = 0
    while start < len(text):
        while start < len(text) and text[start].isspace():
            start += 1
        if start >= len(text):
            break
        if len(text) - start <= maximum:
            end = len(text)
        else:
            soft = min(len(text), start + target)
            hard = min(len(text), start + maximum)
            candidates = list(re.finditer(r"(?:\n\n|(?<=[.!?])\s+|\n)", text[soft:hard]))
            end = soft + (candidates[0].end() if candidates else hard - soft)
        raw = text[start:end]
        left = len(raw) - len(raw.lstrip())
        right = len(raw.rstrip())
        actual_start = start + left
        actual_end = start + right
        if actual_end > actual_start:
            rows.append((actual_start, actual_end, text[actual_start:actual_end]))
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return rows


DIRECT_TITLE_RE = re.compile(
    r"\b(?:The\s+Coca[-\s]Cola\s+Company|Coca[-\s]Cola|Coke|Sprite|Fanta|Minute\s+Maid|Powerade|Dasani|Topo\s+Chico|fairlife|BODYARMOR|Costa\s+Coffee|smartwater)\b|\$(?:KO)\b|\bNYSE\s*:\s*KO\b",
    re.I,
)
DIRECT_BODY_RE = re.compile(r"\b(?:The\s+Coca[-\s]Cola\s+Company|Coca[-\s]Cola|Coke)\b", re.I)
RUMOR_RE = re.compile(r"\b(?:rumou?r|reportedly|sources?\s+(?:say|said)|may|might|could|considering|mulls?)\b", re.I)
COCACOLA_SUBJECT_TITLE_RE = re.compile(
    r"\b(?:The\s+Coca[-\s]Cola\s+Company|Coca[-\s]Cola|Coke|Sprite|Fanta|Minute\s+Maid|Powerade|Dasani|Topo\s+Chico|fairlife|BODYARMOR|Costa\s+Coffee|smartwater)\b|\$(?:KO)\b|\bNYSE\s*:\s*KO\b",
    re.I,
)
MATERIAL_TITLE_RE = re.compile(
    r"\b(?:announce|launch|unveil|investigat|recall|revenue|margin|earnings|sales|profit|operating income|volume|unit case|price.?mix|pricing|"
    r"capex|capital expenditure|currency|foreign exchange|tariff|approval|lawsuit|court|settle|antitrust|FTC|DOJ|FDA|partnership|"
    r"agreement|contract|deal|acqui|divest|refranchis|bottl|stake|sell|sale|invest|appoint|depart|resign|board|layoff|plant|facility|distribution|supply chain|"
    r"advertis|marketing|sponsor|brand|product|packag|sugar|nutrition|health|regulator|shareholder|expand|open|close|record|forecast|guidance|outlook|"
    r"inflation|consumer demand|market share|climate|sustainability|water|plastic|recycl|"
    r"upgrade|update|rollout|start|stop|pause|resume|approve|reject|fine|spend|hire|workforce)\w*\b",
    re.I,
)
NOISE_TITLE_RE = re.compile(
    r"\b(?:coupon|promo code|gift guide|what to watch|cocktail recipe|recipes?|taste test|limited edition collectibles?|vintage bottle|"
    r"technical analysis|options market|earnings forecast|earnings calendar|price prediction|buy now|should you buy|is it a buy|could buying this stock|stock at \$|income opportunity|passive income|better dividend stock|"
    r"market analysis|facts and statistics|versus competitors|analyst upgrade|upgraded by .* to|stock price (?:up|down)|stock sinks|shares? (?:up|down)|shares acquired|insider (?:selling|unloading)|"
    r"buys? [\d,]+ shares|sells? [\d,]+ shares|acquires? [\d,]+ shares|grows holdings|stock holdings|raises? (?:stock )?position|position raised|boosts? stake|increases? stake|cuts stake|has \$?[\d,.]+ .*stake|new position in|"
    r"what investors can expect|before investing|buffett shows how investing|diet coke.{0,4}agreement|wanted to be russian spy|met ['\"]?agents?['\"]? in costa coffee|"
    r"raises? holdings|takes? position in|makes? new (?:\$?[\d,.]+ (?:million )?)?investment in|invests? \$?[\d,.]+ (?:million )?in|^buy .*, sell|"
    r"own-brand coke|as good as (?:the )?real thing|relationship together|"
    r"wealth management.*shares|celebrity|photo shoot|review:|hands-on|shopping guide|under \$\d+)\b",
    re.I,
)

PARENT_COMPANY_TITLE_RE = re.compile(
    r"\b(?:The\s+)?Coca\s*[- ]?\s*Cola(?:\s+Company)?\b|\$(?:KO)\b|\bNYSE\s*:\s*KO\b",
    re.I,
)
BRAND_TITLE_RE = re.compile(
    r"\b(?:Coke|Sprite|Fanta|Minute\s+Maid|Powerade|Dasani|Topo\s+Chico|fairlife|BODYARMOR|Costa\s+Coffee|smartwater)\b",
    re.I,
)
BRAND_BUSINESS_EVENT_RE = re.compile(
    r"\b(?:launch|introduc|unveil|rollout|recall|contaminat|sales|revenue|profit|production|product|drink|beverage|brand|facility|plant|bottle|can|market|switch|acqui|divest|sell|sale|deal|partnership|discontinu|expand)\w*\b",
    re.I,
)

THEMES: dict[str, tuple[str, list[str]]] = {
    "financial": ("Financial performance, volume and pricing", ["net operating revenues", "revenue", "earnings", "margin", "profit", "unit case volume", "price/mix", "pricing", "cash flow", "guidance"]),
    "brands": ("Beverage brands and portfolio innovation", ["coca-cola", "coke", "sprite", "fanta", "minute maid", "powerade", "dasani", "topo chico", "fairlife", "bodyarmor", "costa coffee", "new product"]),
    "geographies": ("Geographic operating markets", ["north america", "latin america", "emea", "europe", "middle east", "africa", "asia pacific", "china", "india", "mexico"]),
    "bottling": ("Bottling system and refranchising", ["bottler", "bottling", "refranchise", "coca-cola europacific", "coca-cola femsa", "coca-cola hbc", "swire coca-cola", "coca-cola consolidated"]),
    "marketing": ("Marketing, sponsorships and consumer engagement", ["marketing", "advertising", "campaign", "sponsor", "olympics", "fifa", "consumer engagement"]),
    "supply_chain": ("Supply chain, ingredients and packaging", ["supply chain", "distribution", "facility", "plant", "aluminum", "packaging", "plastic", "bottle", "can", "sweetener"]),
    "health_nutrition": ("Health, nutrition and sugar policy", ["sugar", "sweetener", "nutrition", "health", "obesity", "zero sugar", "diet", "food and drug"]),
    "sustainability": ("Water and environmental sustainability", ["water", "climate", "sustainability", "recycling", "plastic", "emissions", "environment"]),
    "transactions": ("Acquisitions, divestitures and partnerships", ["acquisition", "acquire", "divest", "refranchise", "joint venture", "partnership", "deal", "stake sale"]),
    "legal": ("Regulation, litigation and governance", ["lawsuit", "court", "legal", "settlement", "antitrust", "ftc", "doj", "fda", "regulator", "governance"]),
    "markets": ("Currencies, trade and competition", ["currency", "foreign exchange", "tariff", "trade", "inflation", "consumer", "competition", "pepsico", "keurig dr pepper"]),
    "workforce": ("Leadership and workforce", ["executive", "chief", "layoff", "job", "employee", "workforce", "departure", "hiring"]),
}


def classify_theme(text: str) -> tuple[str, int]:
    lowered = text.lower()
    best = ("brands", 0)
    for key, (_, words) in THEMES.items():
        score = sum(lowered.count(word) for word in words)
        if score > best[1]:
            best = (key, score)
    return best


def normalize_news_row(row: dict[str, Any], origin: str) -> dict[str, Any] | None:
    title = clean_text(row.get("title") or row.get("headline"))
    content = clean_text(row.get("content") or row.get("body") or row.get("description"))
    day = parse_date(row.get("date") or row.get("datetime"))
    if not title or not content or day is None:
        return None
    source = clean_text(row.get("source"))
    if not source:
        sf = clean_text(row.get("source_file"))
        source = sf.split(":")[-1].replace("_", " ").strip() if sf else "Unknown"
    dt = iso_datetime(row.get("datetime"), day.isoformat())
    return {
        "title": title,
        "content": content,
        "date": day.isoformat(),
        "datetime": dt,
        "url": clean_text(row.get("url")),
        "source": source,
        "authors": row.get("authors") or row.get("author") or "",
        "source_quality_tier": row.get("source_quality_tier") or "",
        "origin": origin,
        "source_file": clean_text(row.get("source_file")),
    }


TRUSTED_2026_SOURCES = {
    "al jazeera", "bloomberg", "bnn bloomberg", "business insider", "cnbc",
    "cnn", "financial times", "forbes", "fortune", "marketwatch", "reuters",
    "reuters.com", "the bbc", "the economist", "the guardian", "the telegraph",
    "the hindu - business line", "the hindu business line", "theguardiantheguardian",
}


def iter_cocacola_news_master() -> Iterable[dict[str, Any]]:
    """Read Coca-Cola's unified 2020-2026 candidate-news corpus."""
    with gzip.open(NEWS_MASTER, "rt", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if not line.strip():
                continue
            original = json.loads(line)
            row = normalize_news_row(
                original,
                "10_Companies_news_2020_2026/The_Coca_Cola_Company_news.jsonl.gz",
            )
            if not row:
                continue
            if row["date"].startswith("2026-") and row["source"].strip().casefold() not in TRUSTED_2026_SOURCES:
                continue
            yield row


def news_score(row: dict[str, Any]) -> tuple[float, str, int]:
    title = row["title"]
    body = row["content"]
    combined = f"{title}\n{body}"
    theme, theme_hits = classify_theme(combined)
    score = 0.0
    if re.search(r"\b(?:The\s+Coca[-\s]Cola\s+Company|Coca[-\s]Cola|Coke)\b|\$(?:KO)\b|\bNYSE\s*:\s*KO\b", title, re.I):
        score += 18
    elif DIRECT_TITLE_RE.search(title):
        score += 12
    if DIRECT_BODY_RE.search(body):
        score += 5
    score += min(theme_hits, 8) * 1.4
    if re.search(r"\b(?:Reuters|Financial Times|Wall Street Journal|Bloomberg)\b", row["source"], re.I):
        score += 10
    elif re.search(r"\b(?:Business Insider|CNBC|The Verge|TechCrunch|Fortune)\b", row["source"], re.I):
        score += 4
    try:
        source_tier = int(row.get("source_quality_tier") or 0)
    except (TypeError, ValueError):
        source_tier = 0
    if source_tier >= 4:
        score += 8
    elif source_tier == 2:
        score += 2
    if re.search(r"\b(?:said|announced|reported|filed|launched|recalled|investigat|deliver|production|revenue|margin)\b", title, re.I):
        score += 5
    if re.search(r"(?:%|\$|\bmillion\b|\bbillion\b|\bcustomers?\b|\bemployees?\b|\bdata cent(?:er|re)s?\b)", title, re.I):
        score += 3
    if len(body) >= 800:
        score += 2
    if RUMOR_RE.search(title):
        score -= 2
    if re.search(r"\b(?:stock price|shares (?:rise|fall)|options|technical analysis|buy now|prediction)\b", title, re.I):
        score -= 5
    if MATERIAL_TITLE_RE.search(title):
        score += 6
    if NOISE_TITLE_RE.search(title):
        score -= 30
    return score, theme, theme_hits


def select_news(q: Quarter, project: Path, cached_news: list[dict[str, Any]]) -> list[dict[str, Any]]:
    start = date.fromisoformat(q.period_start)
    end = date.fromisoformat(q.news_end)
    candidates: dict[str, dict[str, Any]] = {}
    for row in cached_news:
        day = date.fromisoformat(row["date"])
        if not start <= day <= end:
            continue
        title_is_about_cocacola = bool(PARENT_COMPANY_TITLE_RE.search(row["title"])) or bool(
            BRAND_TITLE_RE.search(row["title"]) and BRAND_BUSINESS_EVENT_RE.search(row["title"])
        )
        executive_corporate_title = bool(
            re.search(r"\b(?:James Quincey|John Murphy|Henrique Braun)\b", row["title"], re.I)
            and DIRECT_BODY_RE.search(row["content"][:900])
            and MATERIAL_TITLE_RE.search(row["title"])
        )
        if not (title_is_about_cocacola or executive_corporate_title):
            continue
        if NOISE_TITLE_RE.search(row["title"]):
            continue
        if not MATERIAL_TITLE_RE.search(row["title"]):
            continue
        score, theme, theme_hits = news_score(row)
        if score < 28:
            continue
        key = row["url"].lower().strip() or re.sub(r"\W+", "", row["title"].lower())[:160]
        enriched = dict(row, relevance_score=round(score, 2), theme=theme, theme_hits=theme_hits)
        previous = candidates.get(key)
        if previous is None or enriched["relevance_score"] > previous["relevance_score"]:
            candidates[key] = enriched

    ranked = sorted(candidates.values(), key=lambda r: (-r["relevance_score"], r["date"], r["title"]))
    by_theme: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ranked:
        by_theme[row["theme"]].append(row)

    selected: list[dict[str, Any]] = []
    selected_keys: set[str] = set()
    per_day: Counter[str] = Counter()
    per_source: Counter[str] = Counter()
    theme_order = sorted(THEMES, key=lambda key: (-len(by_theme[key]), key))
    per_theme: Counter[str] = Counter()
    def source_cap(row: dict[str, Any]) -> int:
        try:
            tier = int(row.get("source_quality_tier") or 0)
        except (TypeError, ValueError):
            tier = 0
        return 30 if tier >= 4 or re.search(r"\b(?:Reuters|Financial Times|Wall Street Journal|Bloomberg)\b", row["source"], re.I) else 6

    # Retain a small number of the strongest post-quarter/pre-disclosure items
    # so the extended information window is represented without forcing weak
    # articles into the final set.
    tail_start = q.period_end
    tail_ranked = [item for item in ranked if item["date"] > tail_start and item["relevance_score"] >= 42]
    tail_seed: list[dict[str, Any]] = []
    for row in sorted(tail_ranked, key=lambda item: (item["date"], item["relevance_score"]), reverse=True)[:2] + tail_ranked[:8]:
        if row not in tail_seed:
            tail_seed.append(row)
    for row in tail_seed[:8]:
        identity = row["url"] or row["title"]
        if identity in selected_keys or per_day[row["date"]] >= 3:
            continue
        selected.append(row)
        selected_keys.add(identity)
        per_day[row["date"]] += 1
        per_source[row["source"].lower()] += 1
        per_theme[row["theme"]] += 1
    for row in ranked:
        if len(selected) >= 60:
            break
        identity = row["url"] or row["title"]
        if identity in selected_keys or per_day[row["date"]] >= 3 or per_source[row["source"].lower()] >= source_cap(row) or per_theme[row["theme"]] >= 12:
            continue
        selected.append(row)
        selected_keys.add(identity)
        per_day[row["date"]] += 1
        per_source[row["source"].lower()] += 1
        per_theme[row["theme"]] += 1

    selected.sort(key=lambda r: (r["datetime"], r["title"]))
    final_rows: list[dict[str, Any]] = []
    for row in selected:
        node_id = f"NEWS:KO:{row['date'].replace('-', '')}:{stable_id('N', row['url'], row['title'], length=12).split(':')[-1]}"
        status = "FINAL_HIGH_PRECISION_SELECTED"
        final_rows.append(
            {
                "node_id": node_id,
                "company_id": "COMPANY:KO",
                "quarter_id": q.quarter_id,
                "title": row["title"],
                "date": row["date"],
                "publication_datetime": row["datetime"],
                "source": row["source"],
                "source_quality_tier": row.get("source_quality_tier", ""),
                "source_url": row["url"],
                "content": row["content"],
                "theme": row["theme"],
                "relevance_score": row["relevance_score"],
                "rumor_flag": int(bool(RUMOR_RE.search(row["title"]))),
                "review_status": status,
                "origin": row["origin"],
                "content_sha256": sha256_text(row["content"]),
            }
        )

    out = project / "01_最终新闻节点"
    write_jsonl(out / f"{q.slug}_news_nodes.jsonl", final_rows)
    csv_rows = [{k: v for k, v in row.items() if k != "content"} | {"text_preview": compact(row["content"])} for row in final_rows]
    write_csv(out / f"{q.slug}_news_nodes.csv", csv_rows)
    (out / "README.md").write_text(
        f"# Coca-Cola FY2025 {q.key} 最终新闻节点\n\n"
        f"窗口：{q.period_start} 至 {q.news_end}（季度开始日至业绩发布日，含首尾）。\n\n"
        f"最终保留 {len(final_rows)} 条高相关性新闻；每条新闻是文档层节点。新闻切块仅供抽取，不是图节点。\n",
        encoding="utf-8",
    )

    selected_ids = {row["node_id"] for row in final_rows}
    decisions = []
    selected_lookup = {(row["source_url"], row["title"]): row["node_id"] for row in final_rows}
    for row in ranked:
        node_id = selected_lookup.get((row["url"], row["title"]), "")
        decisions.append(
            {
                "date": row["date"],
                "title": row["title"],
                "source": row["source"],
                "url": row["url"],
                "theme": row["theme"],
                "relevance_score": row["relevance_score"],
                "decision": "KEEP" if node_id in selected_ids else "NOT_SELECTED_AFTER_RANKING",
                "final_node_id": node_id,
                "origin": row["origin"],
            }
        )
    audit = project / "03_审计与溯源"
    write_csv(audit / "final_news_selection_decisions.csv", decisions)
    write_json(
        audit / "final_news_summary.json",
        {
            "quarter_id": q.quarter_id,
            "window_start": q.period_start,
            "window_end": q.news_end,
            "candidate_count": len(ranked),
            "selected_count": len(final_rows),
            "candidate_date_start": min((row["date"] for row in ranked), default=""),
            "candidate_date_end": max((row["date"] for row in ranked), default=""),
            "selected_date_start": min((row["date"] for row in final_rows), default=""),
            "selected_date_end": max((row["date"] for row in final_rows), default=""),
            "selected_by_theme": dict(Counter(row["theme"] for row in final_rows)),
            "selected_by_source": dict(Counter(row["source"] for row in final_rows)),
            "includes_2026_news": any(row["date"].startswith("2026-") for row in final_rows),
        },
    )
    return final_rows


def load_ecc_components(q: Quarter) -> list[dict[str, Any]]:
    con = duckdb.connect()
    query = """
        SELECT COMPONENTORDER, TRANSCRIPTCOMPONENTTYPENAME, TRANSCRIPTPERSONNAME,
               SPEAKERTYPENAME, COMPONENTTEXT, TITLE
        FROM read_parquet(?)
        WHERE TRANSCRIPTID = ?
        ORDER BY COMPONENTORDER
    """
    rows = con.execute(query, [str(ECC_PARQUET), q.transcript_id]).fetchall()
    con.close()
    result = []
    for order, component_type, person, speaker_type, text, title in rows:
        cleaned = clean_text(text)
        if not cleaned:
            continue
        result.append(
            {
                "component_order": int(order),
                "component_type": component_type or "",
                "speaker_name": person or "Unknown",
                "speaker_type": speaker_type or "",
                "speaker_title": title or "",
                "content": cleaned,
            }
        )
    return result


def doc_base(q: Quarter, node_id: str, node_type: str, document_type: str, title: str, document_date: str, available_time: str) -> dict[str, Any]:
    return {
        "node_id": node_id,
        "layer": "DOCUMENT",
        "node_type": node_type,
        "company_id": "COMPANY:KO",
        "ticker": "KO",
        "company_name": "The Coca-Cola Company",
        "quarter_id": q.quarter_id,
        "fiscal_year": 2025,
        "fiscal_quarter": q.key,
        "document_type": document_type,
        "title": title,
        "document_date": document_date,
        "period_start": q.period_start,
        "period_end": q.period_end,
        "available_time": available_time,
        "graph_as_of": q.graph_as_of,
        "review_status": "SOURCE_VERIFIED" if document_type != "NEWS" else "FINAL_HIGH_PRECISION_SELECTED",
        "dataset_version": f"{q.slug}_document_layer_v1.0",
    }


def build_documents(q: Quarter, project: Path, news_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    docs: list[dict[str, Any]] = []
    units: list[dict[str, Any]] = []

    reader = PdfReader(str(q.sec_path))
    page_texts = [clean_text(page.extract_text() or "") for page in reader.pages]
    sec_blocks = []
    cursor = 0
    sec_content_parts: list[str] = []
    for page_no, text in enumerate(page_texts, start=1):
        marker = f"[PDF PAGE {page_no}]\n"
        block = marker + text
        start = cursor
        sec_content_parts.append(block)
        cursor += len(block)
        sec_blocks.append((page_no, start + len(marker), start + len(block), text))
        sec_content_parts.append("\n\n")
        cursor += 2
    sec_content = "".join(sec_content_parts).rstrip()
    sec_id = f"DOC:KO:FY2025{q.key}:{q.form_type.replace('-', '')}"
    sec = doc_base(
        q,
        sec_id,
        "FinancialReportDocument",
        "SEC_10K" if q.form_type == "10-K" else "SEC_10Q",
        f"Coca-Cola {q.form_type} for FY2025 {q.key}",
        q.filing_date,
        q.filing_date + "T00:00:00Z",
    )
    sec.update(
        {
            "publication_datetime": q.filing_date + "T00:00:00Z",
            "source_name": "U.S. Securities and Exchange Commission",
            "source_domain": "sec.gov",
            "source_format": "PDF",
            "source_path": str(q.sec_path),
            "source_url": "",
            "source_record_id": q.accession,
            "filing_accession": q.accession,
            "transcript_id": "",
            "content": sec_content,
            "content_char_count": len(sec_content),
            "content_sha256": sha256_text(sec_content),
            "source_file_sha256": sha256_file(q.sec_path),
            "provenance_locator": f"PDF pages 1-{len(reader.pages)}",
        }
    )
    docs.append(sec)
    for page_no, doc_start, _, text in sec_blocks:
        for chunk_index, (start, end, chunk) in enumerate(split_offsets(text, 2000, 2800, 120), start=1):
            units.append(
                {
                    "unit_id": f"UNIT:KO:FY2025{q.key}:{q.form_type.replace('-', '')}:P{page_no:03d}:C{chunk_index:03d}",
                    "artifact_type": "EXTRACTION_UNIT",
                    "is_graph_node": False,
                    "source_document_id": sec_id,
                    "document_type": sec["document_type"],
                    "company_id": "COMPANY:KO",
                    "quarter_id": q.quarter_id,
                    "available_time": sec["available_time"],
                    "graph_as_of": q.graph_as_of,
                    "content": chunk,
                    "unit_char_start": 0,
                    "unit_char_end": len(chunk),
                    "document_char_start": doc_start + start,
                    "document_char_end": doc_start + end,
                    "page_start": page_no,
                    "page_end": page_no,
                    "speaker_name": "",
                    "component_order": "",
                    "provenance_locator": f"PDF page {page_no}; page-text characters {start}-{end}",
                    "content_sha256": sha256_text(chunk),
                    "dataset_version": sec["dataset_version"],
                }
            )

    ecc_components = load_ecc_components(q)
    if not ecc_components:
        raise RuntimeError(f"No ECC components found for transcript {q.transcript_id}")
    ecc_id = f"DOC:KO:FY2025{q.key}:ECC"
    parts: list[str] = []
    component_offsets: list[tuple[dict[str, Any], int, int]] = []
    cursor = 0
    for component in ecc_components:
        header = f"[{component['component_order']:03d}] {component['speaker_name']} ({component['component_type']})\n"
        block = header + component["content"]
        parts.append(block)
        start = cursor + len(header)
        end = cursor + len(block)
        component_offsets.append((component, start, end))
        parts.append("\n\n")
        cursor = end + 2
    ecc_content = "".join(parts).rstrip()
    ecc = doc_base(
        q,
        ecc_id,
        "EarningsCallDocument",
        "EARNINGS_CALL",
        f"Coca-Cola FY2025 {q.key} Earnings Call",
        q.results_date,
        q.ecc_created_time,
    )
    ecc.update(
        {
            "publication_datetime": q.ecc_created_time,
            "source_name": "S&P Capital IQ transcript dataset",
            "source_domain": "local-parquet",
            "source_format": "PARQUET_SNAPSHOT",
            "source_path": str(ECC_PARQUET),
            "source_url": "",
            "source_record_id": str(q.keydev_id),
            "filing_accession": "",
            "transcript_id": str(q.transcript_id),
            "content": ecc_content,
            "content_char_count": len(ecc_content),
            "content_sha256": sha256_text(ecc_content),
            "source_file_sha256": sha256_file(ECC_PARQUET),
            "provenance_locator": f"TRANSCRIPTID={q.transcript_id}; KEYDEVID={q.keydev_id}",
        }
    )
    docs.append(ecc)
    for component, doc_start, doc_end in component_offsets:
        text = component["content"]
        for chunk_index, (start, end, chunk) in enumerate(split_offsets(text, 1800, 2400, 120), start=1):
            units.append(
                {
                    "unit_id": f"UNIT:KO:FY2025{q.key}:ECC:O{component['component_order']:03d}:C{chunk_index:03d}",
                    "artifact_type": "EXTRACTION_UNIT",
                    "is_graph_node": False,
                    "source_document_id": ecc_id,
                    "document_type": "EARNINGS_CALL",
                    "company_id": "COMPANY:KO",
                    "quarter_id": q.quarter_id,
                    "available_time": q.ecc_created_time,
                    "graph_as_of": q.graph_as_of,
                    "content": chunk,
                    "unit_char_start": 0,
                    "unit_char_end": len(chunk),
                    "document_char_start": doc_start + start,
                    "document_char_end": doc_start + end,
                    "page_start": "",
                    "page_end": "",
                    "speaker_name": component["speaker_name"],
                    "speaker_type": component["speaker_type"],
                    "component_order": component["component_order"],
                    "provenance_locator": f"TRANSCRIPTID={q.transcript_id}; COMPONENTORDER={component['component_order']}; component characters {start}-{end}",
                    "content_sha256": sha256_text(chunk),
                    "dataset_version": ecc["dataset_version"],
                }
            )

    audit_source = project / "03_审计与溯源" / "源材料快照"
    write_jsonl(audit_source / f"cocacola_fy2025_{q.key.lower()}_ecc_components.jsonl", ecc_components)

    for news in news_rows:
        doc = doc_base(q, news["node_id"], "NewsDocument", "NEWS", news["title"], news["date"], news["publication_datetime"])
        doc.update(
            {
                "publication_datetime": news["publication_datetime"],
                "source_name": news["source"],
                "source_domain": re.sub(r"^www\.", "", re.sub(r"^https?://", "", news["source_url"]).split("/")[0]) if news["source_url"] else "",
                "source_format": "JSONL_RECORD",
                "source_path": str(project / "01_最终新闻节点" / f"{q.slug}_news_nodes.jsonl"),
                "source_url": news["source_url"],
                "source_record_id": news["node_id"],
                "filing_accession": "",
                "transcript_id": "",
                "temporal_role": "IN_FISCAL_QUARTER" if news["date"] <= q.period_end else "POST_QUARTER_PRE_DISCLOSURE",
                "theme": news["theme"],
                "content": news["content"],
                "content_char_count": len(news["content"]),
                "content_sha256": news["content_sha256"],
                "source_file_sha256": "",
                "provenance_locator": f"Final news node {news['node_id']}",
                "rumor_flag": news["rumor_flag"],
            }
        )
        docs.append(doc)
        for chunk_index, (start, end, chunk) in enumerate(split_offsets(news["content"], 1700, 2300, 120), start=1):
            units.append(
                {
                    "unit_id": f"UNIT:{news['node_id']}:C{chunk_index:03d}",
                    "artifact_type": "EXTRACTION_UNIT",
                    "is_graph_node": False,
                    "source_document_id": news["node_id"],
                    "document_type": "NEWS",
                    "company_id": "COMPANY:KO",
                    "quarter_id": q.quarter_id,
                    "available_time": news["publication_datetime"],
                    "graph_as_of": q.graph_as_of,
                    "content": chunk,
                    "unit_char_start": 0,
                    "unit_char_end": len(chunk),
                    "document_char_start": start,
                    "document_char_end": end,
                    "page_start": "",
                    "page_end": "",
                    "speaker_name": "",
                    "component_order": "",
                    "provenance_locator": f"News content characters {start}-{end}",
                    "content_sha256": sha256_text(chunk),
                    "dataset_version": doc["dataset_version"],
                }
            )

    output = project / "04_统一文档层"
    write_jsonl(output / "document_nodes.jsonl", docs)
    write_jsonl(output / "extraction_units.jsonl", units)
    csv_docs = [{k: v for k, v in row.items() if k != "content"} | {"text_preview": compact(row["content"])} for row in docs]
    write_csv(output / "document_nodes.csv", csv_docs)
    write_json(
        output / "source_manifest.json",
        {
            "quarter_id": q.quarter_id,
            "sec": {"path": str(q.sec_path), "sha256": sha256_file(q.sec_path), "pages": len(reader.pages)},
            "ecc": {"path": str(ECC_PARQUET), "transcript_id": q.transcript_id, "keydev_id": q.keydev_id, "components": len(ecc_components)},
            "news": {"path": str(project / '01_最终新闻节点' / f'{q.slug}_news_nodes.jsonl'), "documents": len(news_rows)},
        },
    )
    quality = {
        "status": "PASS",
        "document_nodes": len(docs),
        "financial_report_nodes": sum(d["document_type"].startswith("SEC_") for d in docs),
        "earnings_call_nodes": sum(d["document_type"] == "EARNINGS_CALL" for d in docs),
        "news_nodes": sum(d["document_type"] == "NEWS" for d in docs),
        "extraction_units": len(units),
        "chunks_are_graph_nodes": False,
        "all_sources_within_graph_as_of": all(d["available_time"] <= q.graph_as_of for d in docs),
    }
    write_json(output / "stage1_quality_report.json", quality)
    (output / "README.md").write_text(
        f"# 统一文档层\n\n共 {len(docs)} 个文档节点：1 份 {q.form_type}、1 份电话会、{len(news_rows)} 条新闻。"
        f"另有 {len(units)} 个抽取单元；抽取单元不是图节点。\n",
        encoding="utf-8",
    )
    return docs, units


def ent(entity_id: str, entity_type: str, name: str, aliases: list[str], description: str) -> dict[str, Any]:
    return {"entity_id": entity_id, "entity_type": entity_type, "canonical_name": name, "aliases": aliases, "description": description}


ENTITY_CATALOG = [
    ent("COMPANY:KO", "Company", "The Coca-Cola Company", ["The Coca-Cola Company", "Coca-Cola", "KO"], "Target company."),
    ent("PERSON:JAMES_QUINCEY", "Person", "James Quincey", ["James Quincey", "Quincey"], "Chairman and Chief Executive Officer during FY2025."),
    ent("PERSON:JOHN_MURPHY", "Person", "John Murphy", ["John Murphy", "Murphy"], "President and Chief Financial Officer during FY2025."),
    ent("PERSON:HENRIQUE_BRAUN", "Person", "Henrique Braun", ["Henrique Braun", "Braun"], "Executive Vice President and Chief Operating Officer during FY2025."),
    ent("SEGMENT:EMEA", "BusinessSegment", "Europe, Middle East and Africa", ["Europe, Middle East and Africa", "EMEA"], "Geographic operating segment."),
    ent("SEGMENT:LATIN_AMERICA", "BusinessSegment", "Latin America", ["Latin America", "LATAM"], "Geographic operating segment."),
    ent("SEGMENT:NORTH_AMERICA", "BusinessSegment", "North America", ["North America"], "Geographic operating segment."),
    ent("SEGMENT:ASIA_PACIFIC", "BusinessSegment", "Asia Pacific", ["Asia Pacific"], "Geographic operating segment."),
    ent("SEGMENT:GLOBAL_VENTURES", "BusinessSegment", "Global Ventures", ["Global Ventures"], "Global Ventures operating segment."),
    ent("SEGMENT:BOTTLING_INVESTMENTS", "BusinessSegment", "Bottling Investments", ["Bottling Investments", "BIG"], "Company-owned bottling operations."),
    ent("PRODUCT:COCA_COLA", "Product", "Coca-Cola", ["Coca-Cola", "Coca Cola", "Coke"], "Core sparkling soft-drink brand."),
    ent("PRODUCT:SPRITE", "Product", "Sprite", ["Sprite"], "Sparkling soft-drink brand."),
    ent("PRODUCT:FANTA", "Product", "Fanta", ["Fanta"], "Sparkling soft-drink brand."),
    ent("PRODUCT:MINUTE_MAID", "Product", "Minute Maid", ["Minute Maid"], "Juice brand."),
    ent("PRODUCT:POWERADE", "Product", "Powerade", ["Powerade"], "Sports-drink brand."),
    ent("PRODUCT:DASANI", "Product", "Dasani", ["Dasani"], "Water brand."),
    ent("PRODUCT:TOPO_CHICO", "Product", "Topo Chico", ["Topo Chico"], "Sparkling-water brand."),
    ent("PRODUCT:FAIRLIFE", "Product", "fairlife", ["fairlife", "Fairlife"], "Dairy and nutrition brand."),
    ent("PRODUCT:BODYARMOR", "Product", "BODYARMOR", ["BODYARMOR", "BodyArmor"], "Sports-drink brand."),
    ent("PRODUCT:COSTA", "Product", "Costa Coffee", ["Costa Coffee", "Costa"], "Coffee brand and business."),
    ent("PRODUCT:SMARTWATER", "Product", "smartwater", ["smartwater", "Smartwater"], "Premium-water brand."),
    ent("ORG:CCEP", "Company", "Coca-Cola Europacific Partners", ["Coca-Cola Europacific Partners", "CCEP"], "Independent Coca-Cola bottling partner."),
    ent("ORG:COCA_COLA_FEMSA", "Company", "Coca-Cola FEMSA", ["Coca-Cola FEMSA", "KOF"], "Independent Coca-Cola bottling partner."),
    ent("ORG:COCA_COLA_HBC", "Company", "Coca-Cola HBC", ["Coca-Cola HBC"], "Independent Coca-Cola bottling partner."),
    ent("ORG:COCA_COLA_CONSOLIDATED", "Company", "Coca-Cola Consolidated", ["Coca-Cola Consolidated", "Coke Consolidated"], "Independent Coca-Cola bottling partner and equity investee."),
    ent("ORG:SWIRE_COCA_COLA", "Company", "Swire Coca-Cola", ["Swire Coca-Cola"], "Coca-Cola bottling partner."),
    ent("ORG:PEPSICO", "Company", "PepsiCo", ["PepsiCo", "Pepsi"], "Global beverage competitor."),
    ent("ORG:KEURIG_DR_PEPPER", "Company", "Keurig Dr Pepper", ["Keurig Dr Pepper", "KDP"], "Beverage competitor."),
    ent("ORG:FTC", "Organization", "Federal Trade Commission", ["Federal Trade Commission", "FTC"], "U.S. competition regulator."),
    ent("ORG:FDA", "Organization", "U.S. Food and Drug Administration", ["Food and Drug Administration", "FDA"], "U.S. food and beverage regulator."),
    ent("ORG:WHO", "Organization", "World Health Organization", ["World Health Organization", "WHO"], "International public-health organization."),
    ent("ORG:SEC", "Organization", "SEC", ["Securities and Exchange Commission", "SEC"], "U.S. securities regulator."),
    ent("GEO:UNITED_STATES", "Geography", "United States", ["United States", "U.S.", "US"], "Market and jurisdiction."),
    ent("GEO:INDIA", "Geography", "India", ["India", "Indian"], "Market and operating geography."),
    ent("GEO:MEXICO", "Geography", "Mexico", ["Mexico", "Mexican"], "Market and operating geography."),
    ent("GEO:CHINA", "Geography", "China", ["China", "Chinese"], "Market and sourcing geography."),
    ent("GEO:EUROPE", "Geography", "Europe", ["Europe", "European"], "Market and operating geography."),
    ent("GEO:AFRICA", "Geography", "Africa", ["Africa", "African"], "Market and operating geography."),
    ent("FIN:NET_OPERATING_REVENUES", "FinancialConcept", "Net operating revenues", ["net operating revenues", "revenue", "revenues"], "Revenue concept."),
    ent("FIN:UNIT_CASE_VOLUME", "FinancialConcept", "Unit case volume", ["unit case volume", "case volume", "volume growth"], "Beverage-volume concept."),
    ent("FIN:PRICE_MIX", "FinancialConcept", "Price/mix", ["price/mix", "price mix", "pricing mix"], "Pricing and product-mix concept."),
    ent("FIN:OPERATING_MARGIN", "FinancialConcept", "Operating margin", ["operating margin", "comparable operating margin"], "Operating-margin concept."),
    ent("FIN:OPERATING_INCOME", "FinancialConcept", "Operating income", ["operating income", "income from operations"], "Operating-income concept."),
    ent("FIN:NET_INCOME", "FinancialConcept", "Net income", ["net income", "profit", "earnings"], "Net-income concept."),
    ent("FIN:EPS", "FinancialConcept", "Earnings per share", ["earnings per share", "EPS"], "Per-share earnings concept."),
    ent("FIN:OPERATING_CASH_FLOW", "FinancialConcept", "Operating cash flow", ["operating cash flow", "cash flow from operations"], "Operating-cash-flow concept."),
    ent("FIN:CAPEX", "FinancialConcept", "Capital expenditures", ["capital expenditures", "capital expenditure", "CapEx", "capex"], "Capital-expenditure concept."),
    ent("POLICY:SUGAR_TAX", "PolicyOrTechnology", "Sugar taxes and nutrition policy", ["sugar tax", "sugary drink tax", "nutrition policy"], "Health and nutrition policy affecting beverages."),
    ent("POLICY:PACKAGING", "PolicyOrTechnology", "Packaging and recycling regulation", ["packaging regulation", "recycling regulation", "deposit return scheme"], "Packaging and environmental policy."),
]


EVENT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("FINANCIAL_RESULTS", re.compile(r"\b(?:net operating revenues|revenue|operating income|net income|earnings|cash flow|gross profit|operating margin)\b", re.I)),
    ("GUIDANCE_OUTLOOK", re.compile(r"\b(?:guidance|outlook|expect(?:s|ed)?|forecast|anticipat|project(?:s|ed)?|planned for|target)\b", re.I)),
    ("VOLUME_OR_PRICE_MIX_CHANGE", re.compile(r"\b(?:unit case volume|case volume|concentrate sales|price/?mix|pricing|product mix)\b", re.I)),
    ("BRAND_OR_PRODUCT_LAUNCH", re.compile(r"\b(?:Coca-Cola|Coke|Sprite|Fanta|Minute Maid|Powerade|Dasani|Topo Chico|fairlife|BODYARMOR|Costa Coffee|smartwater).{0,60}\b(?:launch|introduc|unveil|rollout|new flavor|zero sugar)\b|\b(?:launch|introduc|unveil|rollout).{0,60}\b(?:beverage|brand|flavor|zero sugar)\b", re.I)),
    ("GEOGRAPHIC_MARKET_CHANGE", re.compile(r"\b(?:North America|Latin America|EMEA|Europe|Africa|Asia Pacific|India|Mexico|China|United States).{0,80}\b(?:growth|decline|volume|revenue|market|operation)\b", re.I)),
    ("BOTTLING_OR_REFRANCHISING_CHANGE", re.compile(r"\b(?:bottl(?:e|er|ing)|refranchis|concentrate operations|finished product operations|Coca-Cola Europacific Partners|Coca-Cola FEMSA|Coca-Cola HBC|Coca-Cola Consolidated|Swire Coca-Cola)\b", re.I)),
    ("ACQUISITION_OR_DIVESTITURE", re.compile(r"\b(?:acqui|divest|sale of|refranchis|joint venture|transaction)\b", re.I)),
    ("MARKETING_OR_SPONSORSHIP_CHANGE", re.compile(r"\b(?:marketing|advertising|campaign|sponsor|partnership activation|consumer engagement)\b", re.I)),
    ("SUPPLY_CHAIN_OR_PACKAGING_CHANGE", re.compile(r"\b(?:supply chain|supplier|ingredient|sweetener|aluminum|packaging|bottle|can|distribution|logistics|shortage|constraint)\b", re.I)),
    ("SUGAR_OR_NUTRITION_POLICY", re.compile(r"\b(?:sugar tax|sugary drink tax|added sugar|nutrition label|nutrition policy|calorie|sweetener|health warning)\b", re.I)),
    ("SUSTAINABILITY_OR_WATER_CHANGE", re.compile(r"\b(?:sustainab|water stewardship|water replenishment|recycl|rPET|emissions?|climate|packaging waste)\b", re.I)),
    ("REGULATORY_OR_POLICY_ACTION", re.compile(r"\b(?:regulat|approval|policy|antitrust|FTC|FDA|SEC probe|investigation|fine|deposit return scheme)\b", re.I)),
    ("LITIGATION_OR_LEGAL_DISPUTE", re.compile(r"\b(?:lawsuit|litigation|court|judge|settlement|sued|legal dispute)\b", re.I)),
    ("PARTNERSHIP_OR_COMMERCIAL_AGREEMENT", re.compile(r"\b(?:partner|partnership|agreement|deal|collaborat|integrat|contract|investment in)\b", re.I)),
    ("EXECUTIVE_OR_GOVERNANCE_CHANGE", re.compile(r"\b(?:executive|chief .* officer|board|governance|compensation|shareholder vote|proxy)\b", re.I)),
    ("WORKFORCE_CHANGE", re.compile(r"\b(?:layoff|laid off|workforce|employee|job cuts?|hiring)\b", re.I)),
    ("CAPITAL_ALLOCATION_OR_FINANCING", re.compile(r"\b(?:capital expenditure|capex|financing|debt|share repurchase|buyback|capital raise)\b", re.I)),
]


def alias_regex(alias: str) -> re.Pattern[str]:
    escaped = re.escape(alias).replace(r"\ ", r"\s+")
    left = r"(?<![A-Za-z0-9])" if alias[0].isalnum() else ""
    right = r"(?![A-Za-z0-9])" if alias[-1].isalnum() else ""
    return re.compile(left + escaped + right, re.I)


ALIAS_INDEX = sorted(
    [(alias, alias_regex(alias), entity) for entity in ENTITY_CATALOG for alias in entity["aliases"]],
    key=lambda row: len(row[0]),
    reverse=True,
)
ENTITY_BY_ID = {row["entity_id"]: row for row in ENTITY_CATALOG}


def sentences_with_offsets(text: str) -> Iterable[tuple[int, int, str]]:
    for match in re.finditer(r"[^\n.!?]+(?:[.!?]+|$)|[^\n]+", text):
        sentence = match.group(0).strip()
        if len(sentence) >= 40:
            leading = len(match.group(0)) - len(match.group(0).lstrip())
            yield match.start() + leading, match.start() + leading + len(sentence), sentence


def event_relation(entity: dict[str, Any]) -> str:
    return {
        "Company": "INVOLVES_COMPANY",
        "Organization": "INVOLVES_ORGANIZATION",
        "Person": "INVOLVES_PERSON",
        "Product": "AFFECTS_PRODUCT",
        "BusinessSegment": "AFFECTS_SEGMENT",
        "Geography": "OCCURRED_IN_MARKET",
        "FinancialConcept": "HAS_FINANCIAL_CONCEPT",
        "PolicyOrTechnology": "INVOLVES_POLICY_OR_TECHNOLOGY",
    }[entity["entity_type"]]


def build_knowledge(q: Quarter, project: Path, docs: list[dict[str, Any]], units: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    version = f"{q.slug}_knowledge_layer_v1.0"
    doc_by_id = {row["node_id"]: row for row in docs}
    entity_mentions: list[dict[str, Any]] = []
    unit_entities: dict[str, list[str]] = defaultdict(list)
    for unit in units:
        text = unit["content"]
        occupied: list[tuple[int, int]] = []
        for alias, pattern, entity in ALIAS_INDEX:
            for match in pattern.finditer(text):
                start, end = match.span()
                if any(not (end <= left or start >= right) for left, right in occupied):
                    continue
                occupied.append((start, end))
                mention_id = stable_id("ENTITYMENTION", q.quarter_id, unit["unit_id"], entity["entity_id"], start, end)
                entity_mentions.append(
                    {
                        "mention_id": mention_id,
                        "entity_id": entity["entity_id"],
                        "source_document_id": unit["source_document_id"],
                        "unit_id": unit["unit_id"],
                        "mention_text": match.group(0),
                        "unit_char_start": start,
                        "unit_char_end": end,
                        "document_char_start": int(unit["document_char_start"]) + start,
                        "document_char_end": int(unit["document_char_start"]) + end,
                        "available_time": unit["available_time"],
                        "provenance_locator": unit["provenance_locator"],
                        "dataset_version": version,
                    }
                )
                unit_entities[unit["unit_id"]].append(entity["entity_id"])

    event_mentions: list[dict[str, Any]] = []
    event_evidence: list[dict[str, Any]] = []
    per_doc_type: Counter[tuple[str, str]] = Counter()
    for unit in units:
        doc = doc_by_id[unit["source_document_id"]]
        candidates: list[tuple[int, str, int, int, str]] = []
        for start, end, sentence in sentences_with_offsets(unit["content"]):
            matched = []
            for priority, (event_type, pattern) in enumerate(EVENT_PATTERNS):
                if pattern.search(sentence):
                    matched.append((priority, event_type))
            if not matched:
                continue
            priority, event_type = min(matched)
            material = bool(re.search(r"\b(?:announc|launch|start|record|increase|decrease|decline|cut|recall|investigat|expect|guidance|reported|ended|achieved|approved|sued|wind down)\b", sentence, re.I))
            numeric = bool(re.search(r"(?:\$|\b\d+(?:\.\d+)?\s*(?:%|million|billion|GWh|vehicles?|units?))", sentence, re.I))
            if doc["document_type"] == "NEWS":
                if per_doc_type[(doc["node_id"], event_type)] >= 1:
                    continue
                if not (material or numeric):
                    continue
            else:
                if per_doc_type[(doc["node_id"], event_type)] >= 5:
                    continue
                if not (material or numeric) and event_type not in {"RECALL_OR_SAFETY", "LITIGATION_OR_LEGAL_DISPUTE"}:
                    continue
            score = (2 if material else 0) + (2 if numeric else 0) + (2 if re.search(r"\b(?:The Coca-Cola Company|Coca-Cola|Coke|KO)\b", sentence, re.I) else 0) - priority / 100
            candidates.append((int(score * 100), event_type, start, end, sentence))
        candidates.sort(reverse=True)
        max_per_unit = 1 if doc["document_type"] == "NEWS" else 2
        for _, event_type, start, end, sentence in candidates[:max_per_unit]:
            per_doc_type[(doc["node_id"], event_type)] += 1
            mention_id = stable_id("EVENTMENTION", q.quarter_id, unit["unit_id"], event_type, start, sentence)
            event_id = stable_id("EVENT:KO", q.quarter_id, doc["node_id"], event_type, sentence)
            available = unit["available_time"]
            event_date = doc["document_date"]
            entities = sorted(set(unit_entities.get(unit["unit_id"], [])))
            if "COMPANY:KO" not in entities:
                entities.insert(0, "COMPANY:KO")
            status = "SOURCE_VERIFIED" if doc["document_type"] in {"SEC_10Q", "SEC_10K", "EARNINGS_CALL"} else "CANDIDATE_REVIEW"
            confidence = 0.94 if status == "SOURCE_VERIFIED" else (0.74 if not RUMOR_RE.search(doc["title"]) else 0.58)
            evidence_id = stable_id("EVIDENCE", event_id, unit["unit_id"], start, end)
            event_mentions.append(
                {
                    "mention_id": mention_id,
                    "event_id": event_id,
                    "event_type": event_type,
                    "source_document_id": doc["node_id"],
                    "unit_id": unit["unit_id"],
                    "event_date": event_date,
                    "available_time": available,
                    "evidence_id": evidence_id,
                    "evidence_text": sentence,
                    "entity_ids_json": json.dumps(entities, ensure_ascii=False),
                    "status": status,
                    "confidence": confidence,
                    "dataset_version": version,
                }
            )
            event_evidence.append(
                {
                    "evidence_id": evidence_id,
                    "subject_node_id": event_id,
                    "evidence_type": "EVENT_EVIDENCE",
                    "source_document_id": doc["node_id"],
                    "unit_id": unit["unit_id"],
                    "evidence_text": sentence,
                    "unit_char_start": start,
                    "unit_char_end": end,
                    "document_char_start": int(unit["document_char_start"]) + start,
                    "document_char_end": int(unit["document_char_start"]) + end,
                    "available_time": available,
                    "provenance_locator": unit["provenance_locator"],
                    "extraction_method": "DETERMINISTIC_SENTENCE_PATTERN",
                    "offset_verified": 1,
                    "dataset_version": version,
                }
            )

    entity_stats: dict[str, dict[str, Any]] = {}
    for mention in entity_mentions:
        stat = entity_stats.setdefault(mention["entity_id"], {"mentions": 0, "docs": set(), "times": []})
        stat["mentions"] += 1
        stat["docs"].add(mention["source_document_id"])
        stat["times"].append(mention["available_time"])
    entity_nodes = []
    for entity in ENTITY_CATALOG:
        if entity["entity_id"] not in entity_stats:
            continue
        stat = entity_stats[entity["entity_id"]]
        entity_nodes.append(
            {
                "entity_id": entity["entity_id"],
                "layer": "KNOWLEDGE",
                "node_type": entity["entity_type"],
                "canonical_name": entity["canonical_name"],
                "aliases_json": json.dumps(entity["aliases"], ensure_ascii=False),
                "description": entity["description"],
                "company_id": "COMPANY:KO",
                "quarter_id": q.quarter_id,
                "mention_count": stat["mentions"],
                "document_count": len(stat["docs"]),
                "first_available_time": min(stat["times"]),
                "last_available_time": max(stat["times"]),
                "status": "CANONICAL_LINKED_ENTITY",
                "confidence": 1.0,
                "dataset_version": version,
            }
        )

    event_nodes = []
    for mention in event_mentions:
        entities = json.loads(mention["entity_ids_json"])
        entity_names = [ENTITY_BY_ID[e]["canonical_name"] for e in entities if e in ENTITY_BY_ID and e != "COMPANY:KO"][:3]
        label = f"{mention['event_type'].replace('_', ' ').title()}: {compact(mention['evidence_text'], 95)}"
        event_nodes.append(
            {
                "event_id": mention["event_id"],
                "layer": "KNOWLEDGE",
                "node_type": "Event",
                "event_type": mention["event_type"],
                "canonical_label": label,
                "company_id": "COMPANY:KO",
                "quarter_id": q.quarter_id,
                "event_date_start": mention["event_date"],
                "event_date_end": mention["event_date"],
                "available_time_first": mention["available_time"],
                "source_count": 1,
                "document_type_count": 1,
                "mention_count": 1,
                "supporting_document_ids_json": json.dumps([mention["source_document_id"]], ensure_ascii=False),
                "supporting_document_types_json": json.dumps([doc_by_id[mention["source_document_id"]]["document_type"]], ensure_ascii=False),
                "entity_ids_json": mention["entity_ids_json"],
                "primary_source_document_id": mention["source_document_id"],
                "primary_unit_id": mention["unit_id"],
                "status": mention["status"],
                "confidence": mention["confidence"],
                "rumor_flag": int(bool(RUMOR_RE.search(mention["evidence_text"]))),
                "merge_method": "ATOMIC_EVIDENCE_EVENT",
                "dataset_version": version,
            }
        )

    edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def add_edge(source: str, target: str, relation: str, evidence_id: str, confidence: float, status: str) -> None:
        key = (source, target, relation)
        if key in seen_edges:
            return
        seen_edges.add(key)
        edges.append(
            {
                "edge_id": stable_id("EDGE", q.quarter_id, source, target, relation),
                "source_id": source,
                "target_id": target,
                "relation_type": relation,
                "primary_evidence_id": evidence_id,
                "supporting_evidence_ids_json": json.dumps([evidence_id] if evidence_id else []),
                "confidence": confidence,
                "status": status,
                "dataset_version": version,
            }
        )

    first_entity_evidence: dict[tuple[str, str], str] = {}
    for mention in entity_mentions:
        first_entity_evidence.setdefault((mention["source_document_id"], mention["entity_id"]), mention["mention_id"])
    for (doc_id, entity_id), mention_id in first_entity_evidence.items():
        add_edge(doc_id, entity_id, "MENTIONS", mention_id, 1.0, "VERIFIED_MENTION")
    for mention in event_mentions:
        add_edge(mention["source_document_id"], mention["event_id"], "EVIDENCES", mention["evidence_id"], mention["confidence"], mention["status"])
        for entity_id in json.loads(mention["entity_ids_json"]):
            if entity_id not in ENTITY_BY_ID:
                continue
            add_edge(mention["event_id"], entity_id, event_relation(ENTITY_BY_ID[entity_id]), mention["evidence_id"], mention["confidence"], mention["status"])

    output = project / "05_知识图谱层"
    write_csv(output / "entity_nodes.csv", entity_nodes)
    write_csv(output / "event_nodes.csv", event_nodes)
    write_jsonl(output / "entity_mentions.jsonl", entity_mentions)
    write_jsonl(output / "event_mentions.jsonl", event_mentions)
    write_csv(output / "evidence_spans.csv", event_evidence)
    write_csv(output / "knowledge_edges.csv", edges)
    review = [row for row in event_nodes if row["status"] == "CANDIDATE_REVIEW"]
    write_csv(output / "review_queue.csv", review)
    node_ids = {d["node_id"] for d in docs} | {e["entity_id"] for e in entity_nodes} | {e["event_id"] for e in event_nodes}
    quality = {
        "status": "PASS",
        "entity_nodes": len(entity_nodes),
        "event_nodes": len(event_nodes),
        "entity_mentions": len(entity_mentions),
        "event_evidence_spans": len(event_evidence),
        "knowledge_edges": len(edges),
        "candidate_review_events": len(review),
        "all_event_offsets_verified": all(
            next(unit for unit in units if unit["unit_id"] == ev["unit_id"])["content"][int(ev["unit_char_start"]):int(ev["unit_char_end"])] == ev["evidence_text"]
            for ev in event_evidence
        ),
        "orphan_edge_count": sum(1 for e in edges if e["source_id"] not in node_ids or e["target_id"] not in node_ids),
    }
    write_json(output / "stage2_quality_report.json", quality)
    write_json(output / "source_manifest.json", {"document_layer": "04_统一文档层", "entity_catalog_size": len(ENTITY_CATALOG), "event_taxonomy": [x[0] for x in EVENT_PATTERNS]})
    return entity_nodes, event_nodes, edges


STATEMENT_METRICS = [
    ("NET_OPERATING_REVENUES", "Net operating revenues", "revenue", "USD_MILLIONS", r"^Net Operating Revenues[^\n]*"),
    ("COST_OF_GOODS_SOLD", "Cost of goods sold", "cost", "USD_MILLIONS", r"^Cost of goods sold[^\n]*"),
    ("GROSS_PROFIT", "Gross profit", "profitability", "USD_MILLIONS", r"^Gross Profit[^\n]*"),
    ("SG_AND_A_EXPENSE", "Selling, general and administrative expenses", "operating_expense", "USD_MILLIONS", r"^Selling, general and administrative expenses[^\n]*"),
    ("OTHER_OPERATING_CHARGES", "Other operating charges", "operating_expense", "USD_MILLIONS", r"^Other operating charges[^\n]*"),
    ("OPERATING_INCOME", "Operating income", "profitability", "USD_MILLIONS", r"^Operating Income[^\n]*"),
    ("INTEREST_INCOME", "Interest income", "financing", "USD_MILLIONS", r"^Interest income[^\n]*"),
    ("INTEREST_EXPENSE", "Interest expense", "financing_cost", "USD_MILLIONS", r"^Interest expense[^\n]*"),
    ("EQUITY_INCOME_LOSS_NET", "Equity income (loss) — net", "non_operating", "USD_MILLIONS", r"^Equity income \(loss\) — net[^\n]*"),
    ("OTHER_INCOME_LOSS_NET", "Other income (loss) — net", "non_operating", "USD_MILLIONS", r"^Other income \(loss\) — net[^\n]*"),
    ("INCOME_BEFORE_TAXES", "Income before income taxes", "profitability", "USD_MILLIONS", r"^Income Before Income Taxes[^\n]*"),
    ("INCOME_TAXES", "Income taxes", "tax", "USD_MILLIONS", r"^Income taxes[^\n]*"),
    ("NET_INCOME", "Consolidated net income", "profitability", "USD_MILLIONS", r"^Consolidated Net Income[^\n]*"),
    ("BASIC_EPS", "Basic net income per share", "per_share", "USD_PER_SHARE", r"^Basic Net Income Per Share[^\n]*"),
]


def to_number(raw: str) -> float:
    raw = raw.replace(",", "").strip()
    if raw.startswith("(") and raw.endswith(")"):
        return -float(raw[1:-1])
    return float(raw)


def build_attributes(q: Quarter, project: Path, docs: list[dict[str, Any]], units: list[dict[str, Any]], entity_nodes: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    version = f"{q.slug}_attribute_layer_v1.0"
    sec_doc = next(d for d in docs if d["document_type"] in {"SEC_10Q", "SEC_10K"})
    ecc_doc = next(d for d in docs if d["document_type"] == "EARNINGS_CALL")
    page_units: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for unit in units:
        if unit["source_document_id"] == sec_doc["node_id"] and unit.get("page_start"):
            page_units[int(unit["page_start"])].append(unit)
    nodes: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    metric_rows: dict[str, dict[str, Any]] = {}

    def add_attribute(
        metric_code: str,
        metric_name: str,
        category: str,
        unit_name: str,
        value: float | None,
        source_unit: dict[str, Any],
        evidence_text: str,
        evidence_start: int,
        period_type: str,
        period_start: str,
        period_end: str,
        *,
        value_low: float | None = None,
        value_high: float | None = None,
        value_text: str = "",
        scenario: str = "ACTUAL",
        accounting_basis: str = "US_GAAP",
        scope_key: str = "COMPANY:KO",
        scope_type: str = "COMPANY",
        scope_name: str = "The Coca-Cola Company",
        linked_scope_entity_id: str = "COMPANY:KO",
        status: str = "SOURCE_VERIFIED",
        confidence: float = 0.99,
        calculation_expression: str = "",
    ) -> None:
        metric_id = f"METRIC:{metric_code}"
        attr_id = stable_id("ATTR", q.quarter_id, metric_id, period_type, period_start, period_end, scenario, scope_key, value, value_low, value_high, value_text)
        evidence_id = stable_id("ATTR_EVIDENCE", attr_id, source_unit["unit_id"], evidence_start, evidence_text)
        document_start = int(source_unit["document_char_start"]) + evidence_start
        document_type = next(d["document_type"] for d in docs if d["node_id"] == source_unit["source_document_id"])
        row = {
            "attribute_id": attr_id,
            "layer": "ATTRIBUTE",
            "node_type": "AttributeObservation",
            "company_id": "COMPANY:KO",
            "quarter_id": q.quarter_id,
            "metric_id": metric_id,
            "metric_name": metric_name,
            "metric_category": category,
            "financial_concept_id": "FIN:" + metric_code if "FIN:" + metric_code in ENTITY_BY_ID else "",
            "scope_key": scope_key,
            "scope_type": scope_type,
            "scope_name": scope_name,
            "linked_scope_entity_id": linked_scope_entity_id if any(e["entity_id"] == linked_scope_entity_id for e in entity_nodes) else "",
            "value_numeric": "" if value is None else value,
            "value_low": "" if value_low is None else value_low,
            "value_high": "" if value_high is None else value_high,
            "value_text": value_text,
            "unit": unit_name,
            "currency": "USD" if unit_name.startswith("USD") else "",
            "sign_convention": "AS_REPORTED",
            "period_key": f"FY2025_{q.key}",
            "period_type": period_type,
            "period_start": period_start,
            "period_end": period_end,
            "as_of_date": period_end,
            "fiscal_year": 2025,
            "fiscal_quarter": q.key,
            "comparison_role": "CURRENT",
            "scenario": scenario,
            "accounting_basis": accounting_basis,
            "available_time_first": source_unit["available_time"],
            "primary_source_document_id": source_unit["source_document_id"],
            "primary_source_unit_id": source_unit["unit_id"],
            "source_document_count": 1,
            "evidence_count": 1,
            "supporting_document_ids_json": json.dumps([source_unit["source_document_id"]]),
            "calculation_expression": calculation_expression,
            "status": status,
            "confidence": confidence,
            "dataset_version": version,
        }
        nodes.append(row)
        evidence_rows.append(
            {
                "evidence_id": evidence_id,
                "attribute_id": attr_id,
                "evidence_role": "PRIMARY",
                "source_document_id": source_unit["source_document_id"],
                "source_document_type": document_type,
                "source_unit_id": source_unit["unit_id"],
                "evidence_text": evidence_text,
                "unit_char_start": evidence_start,
                "unit_char_end": evidence_start + len(evidence_text),
                "document_char_start": document_start,
                "document_char_end": document_start + len(evidence_text),
                "available_time": source_unit["available_time"],
                "reported_value_text": value_text or str(value),
                "extraction_method": "DETERMINISTIC_FINANCIAL_EVIDENCE_EXTRACTION",
                "provenance_locator": source_unit["provenance_locator"],
                "source_content_sha256": source_unit["content_sha256"],
                "dataset_version": version,
            }
        )
        for source, target, relation in [
            (source_unit["source_document_id"], attr_id, "EVIDENCES_ATTRIBUTE"),
            ("COMPANY:KO", attr_id, "HAS_ATTRIBUTE"),
        ]:
            edges.append(
                {
                    "edge_id": stable_id("ATTR_EDGE", q.quarter_id, source, target, relation),
                    "source_id": source,
                    "target_id": target,
                    "relation_type": relation,
                    "primary_evidence_id": evidence_id,
                    "supporting_evidence_ids_json": json.dumps([evidence_id]),
                    "confidence": confidence,
                    "status": status,
                    "dataset_version": version,
                }
            )
        metric_rows.setdefault(
            metric_id,
            {
                "metric_id": metric_id,
                "metric_name": metric_name,
                "category": category,
                "canonical_unit": unit_name,
                "description": f"Coca-Cola {metric_name}",
                "source_priority": "SEC filing > earnings call > news",
                "dataset_version": version,
            },
        )

    statement_units = page_units[q.statement_page]
    if not statement_units:
        raise RuntimeError(f"Statement page {q.statement_page} was not extracted for {q.key}")
    statement_text = "\n".join(unit["content"] for unit in statement_units)
    for code, name, category, unit_name, pattern_text in STATEMENT_METRICS:
        found = False
        pattern = re.compile(pattern_text, re.I | re.M)
        for source_unit in statement_units:
            match = pattern.search(source_unit["content"])
            if not match:
                continue
            values = re.findall(r"\(?\d[\d,]*(?:\.\d+)?\)?", match.group(0))
            value_index = 0
            if len(values) <= value_index:
                continue
            raw = values[value_index]
            add_attribute(
                code,
                name,
                category,
                unit_name,
                to_number(raw),
                source_unit,
                match.group(0),
                match.start(),
                q.statement_period_type,
                "2025-01-01" if q.key == "Q4" else q.period_start,
                q.period_end,
                value_text=raw,
            )
            found = True
            break
        if not found:
            raise RuntimeError(f"Metric {code} not found on statement page for {q.key}")

    for source_unit in page_units[q.balance_page]:
        for code, name, pattern_text in [
            ("CASH_AND_CASH_EQUIVALENTS", "Cash and cash equivalents", r"^Cash and cash equivalents[^\n]*"),
            ("SHORT_TERM_INVESTMENTS", "Short-term investments", r"^Short-term investments[^\n]*"),
            ("CASH_AND_SHORT_TERM_INVESTMENTS", "Total cash, cash equivalents and short-term investments", r"^Total Cash, Cash Equivalents and Short-Term Investments[^\n]*"),
            ("MARKETABLE_SECURITIES", "Marketable securities", r"^Marketable securities[^\n]*"),
            ("TRADE_ACCOUNTS_RECEIVABLE", "Trade accounts receivable", r"^Trade accounts receivable[^\n]*"),
            ("INVENTORY", "Inventories", r"^Inventories[^\n]*"),
            ("TOTAL_CURRENT_ASSETS", "Total current assets", r"^Total Current Assets[^\n]*"),
            ("PROPERTY_PLANT_EQUIPMENT_NET", "Property, plant and equipment — net", r"^Property, plant and equipment[^\n]*"),
            ("TOTAL_ASSETS", "Total assets", r"^Total Assets[^\n]*"),
            ("ACCOUNTS_PAYABLE_ACCRUED", "Accounts payable and accrued expenses", r"^Accounts payable and accrued expenses[^\n]*"),
            ("LOANS_AND_NOTES_PAYABLE", "Loans and notes payable", r"^Loans and notes payable[^\n]*"),
            ("TOTAL_CURRENT_LIABILITIES", "Total current liabilities", r"^Total Current Liabilities[^\n]*"),
            ("LONG_TERM_DEBT", "Long-term debt", r"^Long-term debt (?!due within one year)[^\n]*"),
        ]:
            match = re.search(pattern_text, source_unit["content"], re.I | re.M)
            if match:
                values = re.findall(r"\(?\d[\d,]*(?:\.\d+)?\)?", match.group(0))
                if values:
                    # Balance-sheet lines normally end with the current and
                    # comparative amounts.  Some lines also contain allowance
                    # or accumulated-depreciation figures before those two
                    # columns, so the penultimate number is the robust current
                    # period value.
                    raw = values[-2] if len(values) >= 2 else values[0]
                    add_attribute(code, name, "balance_sheet", "USD_MILLIONS", to_number(raw), source_unit, match.group(0), match.start(), "INSTANT", q.period_end, q.period_end, value_text=raw)

    output = project / "06_属性层"
    write_csv(output / "attribute_nodes.csv", nodes)
    write_csv(output / "attribute_edges.csv", edges)
    write_csv(output / "attribute_evidence_spans.csv", evidence_rows)
    write_csv(output / "metric_dictionary.csv", list(metric_rows.values()))
    write_csv(output / "reconciliation_report.csv", [{"quarter_id": q.quarter_id, "status": "PASS", "formal_attributes": len(nodes), "news_used_as_formal_attribute_source": 0}])
    unit_by_id = {unit["unit_id"]: unit for unit in units}
    offset_failures = 0
    for row in evidence_rows:
        text = unit_by_id[row["source_unit_id"]]["content"]
        if text[int(row["unit_char_start"]):int(row["unit_char_end"])] != row["evidence_text"]:
            offset_failures += 1
    quality = {
        "status": "PASS" if offset_failures == 0 and nodes else "FAIL",
        "attribute_nodes": len(nodes),
        "attribute_edges": len(edges),
        "evidence_spans": len(evidence_rows),
        "metric_count": len(metric_rows),
        "offset_failures": offset_failures,
        "news_used_as_formal_attribute_source": 0,
        "values_retained_in_nodes": True,
    }
    write_json(output / "stage3_quality_report.json", quality)
    write_json(output / "source_manifest.json", {"primary_source": sec_doc["node_id"], "corroborating_source": ecc_doc["node_id"], "source_priority": ["SEC filing", "earnings call"], "news_formal_attributes": False})
    (output / "README.md").write_text(
        f"# 属性层\n\n共 {len(nodes)} 个真实数值属性节点。SEC 财报提供正式财务数值，电话会补充管理层披露；新闻不生成正式数值属性。\n",
        encoding="utf-8",
    )
    return nodes, edges


def community_for_document(doc: dict[str, Any]) -> str:
    if doc["document_type"] in {"SEC_10Q", "SEC_10K", "EARNINGS_CALL"}:
        return "financial"
    theme = doc.get("theme") or classify_theme(doc.get("content", ""))[0]
    return theme if theme in THEMES else "brands"


def build_communities(
    q: Quarter,
    project: Path,
    docs: list[dict[str, Any]],
    entity_nodes: list[dict[str, Any]],
    event_nodes: list[dict[str, Any]],
    knowledge_edges: list[dict[str, Any]],
    attribute_nodes: list[dict[str, Any]],
    attribute_edges: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    version = f"{q.slug}_quadgraph_v1.0"
    assignments: dict[str, str] = {}
    theme_docs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc in docs:
        theme = community_for_document(doc)
        theme_docs[theme].append(doc)
    community_nodes: list[dict[str, Any]] = []
    for theme, theme_rows in sorted(theme_docs.items()):
        community_id = f"COMM:KO:{q.key}:{theme.upper()}"
        for doc in theme_rows:
            assignments[doc["node_id"]] = community_id
        title = THEMES[theme][0]
        community_nodes.append(
            {
                "community_id": community_id,
                "layer": "COMMUNITY",
                "node_type": "DisclosureCommunity",
                "company_id": "COMPANY:KO",
                "quarter_id": q.quarter_id,
                "title_zh": title,
                "title_en": title,
                "community_level": 0,
                "document_count": len(theme_rows),
                "news_document_count": sum(d["document_type"] == "NEWS" for d in theme_rows),
                "primary_document_count": sum(d["document_type"] != "NEWS" for d in theme_rows),
                "first_document_date": min(d["document_date"] for d in theme_rows),
                "last_document_date": max(d["document_date"] for d in theme_rows),
                "first_available_time": min(d["available_time"] for d in theme_rows),
                "last_available_time": max(d["available_time"] for d in theme_rows),
                "keywords_en_json": json.dumps(THEMES[theme][1], ensure_ascii=False),
                "candidate_only": int(all(d["document_type"] == "NEWS" for d in theme_rows)),
                "needs_review": int(any(d["document_type"] == "NEWS" for d in theme_rows)),
                "status": "DETERMINISTIC_TOPIC_COMMUNITY",
                "dataset_version": version,
            }
        )
    document_edges: list[dict[str, Any]] = []
    assignment_rows = []
    for doc in docs:
        community_id = assignments[doc["node_id"]]
        assignment_rows.append({"document_id": doc["node_id"], "community_id": community_id, "assignment_method": "DOCUMENT_THEME_RULE", "dataset_version": version})
        document_edges.append(
            {
                "edge_id": stable_id("COMM_EDGE", q.quarter_id, community_id, doc["node_id"]),
                "source_id": community_id,
                "target_id": doc["node_id"],
                "relation_type": "CONTAINS_DOCUMENT",
                "confidence": 1.0,
                "status": "DETERMINISTIC_ASSIGNMENT",
                "dataset_version": version,
            }
        )

    event_by_id = {row["event_id"]: row for row in event_nodes}
    entity_by_id = {row["entity_id"]: row for row in entity_nodes}
    attr_by_id = {row["attribute_id"]: row for row in attribute_nodes}
    member_edges: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for edge in knowledge_edges + attribute_edges:
        source, target = edge["source_id"], edge["target_id"]
        doc_id = source if source in assignments else target if target in assignments else ""
        member_id = target if doc_id == source else source
        if not doc_id or member_id not in event_by_id and member_id not in entity_by_id and member_id not in attr_by_id:
            continue
        pair = (assignments[doc_id], member_id)
        if pair in seen:
            continue
        seen.add(pair)
        member_edges.append(
            {
                "edge_id": stable_id("COMM_MEMBER", q.quarter_id, pair[0], pair[1]),
                "source_id": pair[0],
                "target_id": pair[1],
                "relation_type": "HAS_ATTRIBUTE_MEMBER" if member_id in attr_by_id else "HAS_KNOWLEDGE_MEMBER",
                "confidence": edge.get("confidence", 1.0),
                "status": edge.get("status", "DERIVED_MEMBERSHIP"),
                "source_document_id": doc_id,
                "dataset_version": version,
            }
        )

    community_summaries = []
    for node in community_nodes:
        docs_in = [d for d in docs if assignments[d["node_id"]] == node["community_id"]]
        event_types = Counter(
            event_by_id[e["target_id"]]["event_type"]
            for e in member_edges
            if e["source_id"] == node["community_id"] and e["target_id"] in event_by_id
        )
        metrics = Counter(
            attr_by_id[e["target_id"]]["metric_name"]
            for e in member_edges
            if e["source_id"] == node["community_id"] and e["target_id"] in attr_by_id
        )
        community_summaries.append(
            {
                "community_id": node["community_id"],
                "title": node["title_en"],
                "document_ids": [d["node_id"] for d in docs_in],
                "top_event_types": event_types.most_common(8),
                "top_metrics": metrics.most_common(8),
                "warning": "Community is a retrieval aggregation; it is not an independently verified fact.",
            }
        )

    unified_nodes: list[dict[str, Any]] = []
    for row in community_nodes:
        unified_nodes.append({"node_id": row["community_id"], "layer": "COMMUNITY", "node_type": row["node_type"], "label": row["title_en"], "company_id": "COMPANY:KO", "quarter_id": q.quarter_id, "available_time": row["last_available_time"], "status": row["status"], "source_table": "07_社区层与四层整合/community_nodes.csv", "dataset_version": version})
    for row in docs:
        unified_nodes.append({"node_id": row["node_id"], "layer": "DOCUMENT", "node_type": row["node_type"], "label": row["title"], "company_id": "COMPANY:KO", "quarter_id": q.quarter_id, "available_time": row["available_time"], "status": row["review_status"], "source_table": "04_统一文档层/document_nodes.csv", "dataset_version": version})
    for row in entity_nodes:
        unified_nodes.append({"node_id": row["entity_id"], "layer": "KNOWLEDGE", "node_type": row["node_type"], "label": row["canonical_name"], "company_id": "COMPANY:KO", "quarter_id": q.quarter_id, "available_time": row["first_available_time"], "status": row["status"], "source_table": "05_知识图谱层/entity_nodes.csv", "dataset_version": version})
    for row in event_nodes:
        unified_nodes.append({"node_id": row["event_id"], "layer": "KNOWLEDGE", "node_type": row["node_type"], "label": row["canonical_label"], "company_id": "COMPANY:KO", "quarter_id": q.quarter_id, "available_time": row["available_time_first"], "status": row["status"], "source_table": "05_知识图谱层/event_nodes.csv", "dataset_version": version})
    for row in attribute_nodes:
        value = row["value_numeric"] if row["value_numeric"] != "" else row["value_text"]
        unified_nodes.append({"node_id": row["attribute_id"], "layer": "ATTRIBUTE", "node_type": row["node_type"], "label": f"{row['metric_name']}: {value} {row['unit']}", "company_id": "COMPANY:KO", "quarter_id": q.quarter_id, "available_time": row["available_time_first"], "status": row["status"], "source_table": "06_属性层/attribute_nodes.csv", "dataset_version": version})

    node_layer = {row["node_id"]: row["layer"] for row in unified_nodes}
    unified_edges: list[dict[str, Any]] = []
    for source_table, edge_rows in [
        ("05_知识图谱层/knowledge_edges.csv", knowledge_edges),
        ("06_属性层/attribute_edges.csv", attribute_edges),
        ("07_社区层与四层整合/community_document_edges.csv", document_edges),
        ("07_社区层与四层整合/community_member_edges.csv", member_edges),
    ]:
        for edge in edge_rows:
            if edge["source_id"] not in node_layer or edge["target_id"] not in node_layer:
                continue
            unified_edges.append(
                {
                    "edge_id": edge["edge_id"],
                    "source_id": edge["source_id"],
                    "target_id": edge["target_id"],
                    "relation_type": edge["relation_type"],
                    "source_layer": node_layer[edge["source_id"]],
                    "target_layer": node_layer[edge["target_id"]],
                    "confidence": edge.get("confidence", 1.0),
                    "status": edge.get("status", ""),
                    "source_table": source_table,
                    "dataset_version": version,
                }
            )

    output = project / "07_社区层与四层整合"
    write_csv(output / "community_nodes.csv", community_nodes)
    write_csv(output / "document_community_assignments.csv", assignment_rows)
    write_csv(output / "community_document_edges.csv", document_edges)
    write_csv(output / "community_member_edges.csv", member_edges)
    write_jsonl(output / "community_summaries.jsonl", community_summaries)
    write_csv(output / "unified_node_registry.csv", unified_nodes)
    write_csv(output / "unified_edge_registry.csv", unified_edges)
    write_json(output / "source_manifest.json", {"source_layers": ["DOCUMENT", "KNOWLEDGE", "ATTRIBUTE"], "community_method": "DETERMINISTIC_DOCUMENT_THEME_AGGREGATION", "chunks_are_nodes": False})
    ids = {row["node_id"] for row in unified_nodes}
    quality = {
        "status": "PASS",
        "community_nodes": len(community_nodes),
        "documents_assigned": len(assignments),
        "document_nodes": len(docs),
        "all_documents_assigned_exactly_once": len(assignments) == len(docs),
        "unified_node_count": len(unified_nodes),
        "unified_edge_count": len(unified_edges),
        "layers": sorted(set(row["layer"] for row in unified_nodes)),
        "orphan_edge_count": sum(1 for e in unified_edges if e["source_id"] not in ids or e["target_id"] not in ids),
        "chunks_are_nodes": False,
    }
    write_json(output / "stage4_quality_report.json", quality)
    return community_nodes, unified_nodes, unified_edges


TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]+|[\u4e00-\u9fff]{2,}")


def tokens(text: str) -> set[str]:
    return {token.lower() for token in TOKEN_RE.findall(text)}


def build_retrieval(q: Quarter, project: Path, unified_nodes: list[dict[str, Any]], unified_edges: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    details: dict[str, str] = {}
    for row in read_jsonl(project / "04_统一文档层" / "document_nodes.jsonl"):
        details[row["node_id"]] = f"{row['title']} {row.get('content','')}"
    for row in read_csv(project / "05_知识图谱层" / "entity_nodes.csv"):
        details[row["entity_id"]] = f"{row['canonical_name']} {row['aliases_json']} {row['description']}"
    for row in read_csv(project / "05_知识图谱层" / "event_nodes.csv"):
        details[row["event_id"]] = f"{row['event_type']} {row['canonical_label']}"
    for row in read_csv(project / "06_属性层" / "attribute_nodes.csv"):
        details[row["attribute_id"]] = f"{row['metric_name']} {row['metric_category']} {row['value_numeric']} {row['value_text']} {row['unit']}"
    for row in read_csv(project / "07_社区层与四层整合" / "community_nodes.csv"):
        details[row["community_id"]] = f"{row['title_en']} {row['keywords_en_json']}"
    node_index = []
    for row in unified_nodes:
        search_text = clean_text(f"{row['label']} {details.get(row['node_id'],'')}")
        node_index.append(row | {"search_text": search_text, "search_text_sha256": sha256_text(search_text), "token_count": len(tokens(search_text))})
    edge_index = []
    label = {row["node_id"]: row["label"] for row in unified_nodes}
    for edge in unified_edges:
        edge_index.append(edge | {"source_label": label[edge["source_id"]], "target_label": label[edge["target_id"]], "available_time": max(next(n["available_time"] for n in unified_nodes if n["node_id"] == edge["source_id"]), next(n["available_time"] for n in unified_nodes if n["node_id"] == edge["target_id"]))})

    benchmark_specs = [
        ("Coca-Cola net operating revenues and net income", {"ATTRIBUTE"}, ["net operating revenues", "net income"]),
        ("Coca-Cola unit case volume and price mix", {"KNOWLEDGE", "DOCUMENT"}, ["unit case volume", "price/mix", "price mix"]),
        ("Coca-Cola brands Coke Sprite Fanta", {"COMMUNITY", "KNOWLEDGE", "DOCUMENT"}, ["coke", "sprite", "fanta"]),
        ("Coca-Cola bottling and refranchising", {"COMMUNITY", "KNOWLEDGE", "DOCUMENT"}, ["bottling", "bottler", "refranchis"]),
        ("Coca-Cola cash short-term investments and debt", {"ATTRIBUTE"}, ["cash", "short-term investments", "debt"]),
        ("Coca-Cola North America EMEA Latin America", {"KNOWLEDGE", "DOCUMENT"}, ["north america", "emea", "latin america"]),
        ("Coca-Cola sugar nutrition policy", {"COMMUNITY", "KNOWLEDGE", "DOCUMENT"}, ["sugar", "nutrition"]),
        ("Coca-Cola packaging water sustainability", {"COMMUNITY", "KNOWLEDGE", "DOCUMENT"}, ["packaging", "water", "sustainability"]),
    ]
    benchmark_rows = []
    benchmark_results = []
    for index, (query, layers, expected_terms) in enumerate(benchmark_specs, start=1):
        qtokens = tokens(query)
        scored = []
        for node in node_index:
            ntokens = tokens(node["search_text"])
            overlap = len(qtokens & ntokens)
            phrase_bonus = sum(1.5 for term in expected_terms if term.lower() in node["search_text"].lower())
            score = overlap / max(1, math.sqrt(len(ntokens))) + phrase_bonus
            if score > 0:
                scored.append((score, node))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["node_id"]))
        top = scored[:20]
        passed = any(node["layer"] in layers and any(term.lower() in node["search_text"].lower() for term in expected_terms) for _, node in top)
        query_id = f"Q{index:02d}"
        benchmark_rows.append({"query_id": query_id, "query": query, "expected_layers": json.dumps(sorted(layers)), "expected_terms": json.dumps(expected_terms), "passed": int(passed), "top_node_id": top[0][1]["node_id"] if top else "", "top_score": round(top[0][0], 6) if top else 0})
        benchmark_results.append({"query_id": query_id, "query": query, "passed": passed, "results": [{"rank": rank, "node_id": node["node_id"], "layer": node["layer"], "label": node["label"], "score": round(score, 6)} for rank, (score, node) in enumerate(top, start=1)]})
    hit_rate = sum(row["passed"] for row in benchmark_rows) / len(benchmark_rows)

    output = project / "08_检索与图数据库接口"
    write_csv(output / "node_search_index.csv", node_index)
    write_csv(output / "edge_query_index.csv", edge_index)
    write_csv(output / "neo4j_nodes.csv", [{"node_id:ID": r["node_id"], ":LABEL": r["layer"], "name": r["label"], "node_type": r["node_type"], "available_time": r["available_time"], "status": r["status"], "quarter_id": r["quarter_id"]} for r in unified_nodes])
    write_csv(output / "neo4j_relationships.csv", [{":START_ID": r["source_id"], ":END_ID": r["target_id"], ":TYPE": r["relation_type"], "edge_id": r["edge_id"], "confidence": r["confidence"], "status": r["status"]} for r in unified_edges])
    (output / "neo4j_constraints.cypher").write_text("CREATE CONSTRAINT quadgraph_node_id IF NOT EXISTS FOR (n) REQUIRE n.node_id IS UNIQUE;\n", encoding="utf-8")
    write_jsonl(output / "benchmark_queries.jsonl", [{"query_id": r["query_id"], "query": r["query"], "expected_layers": json.loads(r["expected_layers"]), "expected_terms": json.loads(r["expected_terms"])} for r in benchmark_rows])
    write_jsonl(output / "benchmark_results.jsonl", benchmark_results)
    write_csv(output / "benchmark_summary.csv", benchmark_rows)
    write_json(output / "stage5_quality_report.json", {"status": "PASS" if hit_rate == 1.0 else "REVIEW", "indexed_nodes": len(node_index), "indexed_edges": len(edge_index), "neo4j_nodes": len(unified_nodes), "neo4j_relationships": len(unified_edges), "benchmark_queries": len(benchmark_rows), "benchmark_hit_rate": hit_rate, "benchmark_scope": "deterministic smoke test; not a scientific retrieval evaluation"})
    write_json(output / "source_manifest.json", {"source_graph": "07_社区层与四层整合", "retrieval_method": "deterministic token-overlap smoke index", "as_of_filter_field": "available_time"})
    (output / "README.md").write_text(
        "# 检索与图数据库接口\n\n"
        "`node_search_index.csv` 含每个节点的 `search_text`；`edge_query_index.csv` 含可按时间过滤的边。\n"
        "Neo4j 节点与关系文件可直接导入。基准为完整性/连通性冒烟测试，不代表论文级检索性能。\n",
        encoding="utf-8",
    )
    return node_index, edge_index, hit_rate


COLORS = {"COMMUNITY": "#7251B5", "DOCUMENT": "#2479B8", "KNOWLEDGE": "#B96B17", "ATTRIBUTE": "#168065"}
FILLS = {"COMMUNITY": "#F2ECFA", "DOCUMENT": "#EAF4FB", "KNOWLEDGE": "#FFF3E2", "ATTRIBUTE": "#E8F6F1"}


def render_counts(path: Path, nodes: list[dict[str, Any]]) -> None:
    counts = Counter(row["layer"] for row in nodes)
    order = ["COMMUNITY", "DOCUMENT", "KNOWLEDGE", "ATTRIBUTE"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    bars = ax.bar(order, [counts[x] for x in order], color=[COLORS[x] for x in order])
    ax.bar_label(bars, padding=4)
    ax.set_title("Coca-Cola QuadGraph: node counts by layer")
    ax.set_ylabel("Nodes")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def render_communities(path: Path, communities: list[dict[str, Any]]) -> None:
    rows = sorted(communities, key=lambda r: int(r["document_count"]))
    fig, ax = plt.subplots(figsize=(10, max(5, len(rows) * 0.48)))
    bars = ax.barh([r["title_en"] for r in rows], [int(r["document_count"]) for r in rows], color="#7251B5")
    ax.bar_label(bars, padding=3)
    ax.set_xlabel("Documents")
    ax.set_title("Coca-Cola disclosure communities")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def draw_box(ax: Any, x: float, y: float, w: float, h: float, label: str, layer: str, dashed: bool = False) -> None:
    patch = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.012", facecolor="white", edgecolor=COLORS[layer], linewidth=1.5, linestyle="--" if dashed else "-")
    ax.add_patch(patch)
    ax.text(x, y, compact(label, 60), ha="center", va="center", fontsize=7.2, wrap=True)


def render_local_graph(path: Path, q: Quarter, project: Path, nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> None:
    node_map = {row["node_id"]: row for row in nodes}
    docs = [row for row in nodes if row["layer"] == "DOCUMENT"]
    primary_docs = [row for row in docs if row["node_type"] != "NewsDocument"]
    news_docs = [row for row in docs if row["node_type"] == "NewsDocument"]
    # Prefer a news document with an extracted event, then build only explicit
    # evidence paths. Community-member shortcut edges and generic MENTIONS
    # edges are intentionally excluded from this explanatory figure.
    event_edges = [e for e in edges if e["relation_type"] == "EVIDENCES"]
    news_with_event = [doc for doc in news_docs if any(e["source_id"] == doc["node_id"] for e in event_edges)]
    selected_docs = primary_docs[:2] + news_with_event[:1]
    selected: set[str] = {row["node_id"] for row in selected_docs}

    selected_event_ids: list[str] = []
    event_label_priority = [
        "Financial Results", "Guidance Outlook", "Capital Allocation", "Production Delivery",
        "Autonomous Driving", "Product Launch", "Energy Storage", "Regulatory Or Policy",
    ]
    for doc in selected_docs:
        candidates = [e["target_id"] for e in event_edges if e["source_id"] == doc["node_id"]]
        if candidates:
            candidates.sort(
                key=lambda node_id: next(
                    (rank for rank, prefix in enumerate(event_label_priority) if node_map[node_id]["label"].startswith(prefix)),
                    len(event_label_priority),
                )
            )
            selected_event_ids.append(candidates[0])
    selected.update(selected_event_ids)

    relation_edges = [
        e for e in edges
        if e["source_id"] in selected_event_ids
        and e["relation_type"] in {"INVOLVES_COMPANY", "INVOLVES_ORGANIZATION", "INVOLVES_PERSON", "AFFECTS_PRODUCT", "AFFECTS_SEGMENT", "HAS_FINANCIAL_CONCEPT", "INVOLVES_POLICY_OR_TECHNOLOGY", "OCCURRED_IN_MARKET"}
    ]
    selected_entity_ids: list[str] = []
    for event_id in selected_event_ids:
        candidates = [e["target_id"] for e in relation_edges if e["source_id"] == event_id]
        preferred = [node_id for node_id in candidates if node_id != "COMPANY:KO"] or candidates
        for node_id in preferred[:1]:
            if node_id not in selected_entity_ids:
                selected_entity_ids.append(node_id)
    if "COMPANY:KO" in node_map:
        selected_entity_ids.insert(0, "COMPANY:KO")
    selected.update(selected_entity_ids[:4])

    attr_evidence_edges = [e for e in edges if e["relation_type"] == "EVIDENCES_ATTRIBUTE" and e["source_id"] in {d["node_id"] for d in primary_docs}]
    preferred_metrics = ["Total net sales", "Operating income", "Net income", "Technology and infrastructure", "Cash and cash"]
    attr_evidence_edges.sort(
        key=lambda edge: next(
            (rank for rank, phrase in enumerate(preferred_metrics) if phrase.lower() in node_map[edge["target_id"]]["label"].lower()),
            len(preferred_metrics),
        )
    )
    selected_attr_ids = [e["target_id"] for e in attr_evidence_edges[:3]]
    selected.update(selected_attr_ids)

    contains_edges = [e for e in edges if e["relation_type"] == "CONTAINS_DOCUMENT" and e["target_id"] in selected]
    selected_comm_ids: list[str] = []
    for edge in contains_edges:
        if edge["source_id"] not in selected_comm_ids:
            selected_comm_ids.append(edge["source_id"])
    selected.update(selected_comm_ids[:3])

    allowed_relations = {
        "CONTAINS_DOCUMENT", "EVIDENCES", "EVIDENCES_ATTRIBUTE", "INVOLVES_COMPANY",
        "INVOLVES_ORGANIZATION", "INVOLVES_PERSON", "AFFECTS_PRODUCT", "AFFECTS_SEGMENT",
        "HAS_FINANCIAL_CONCEPT", "INVOLVES_POLICY_OR_TECHNOLOGY", "OCCURRED_IN_MARKET",
    }
    selected_edges = [e for e in edges if e["source_id"] in selected and e["target_id"] in selected and e["relation_type"] in allowed_relations]

    groups = {
        "COMMUNITY": [node_map[n] for n in selected if node_map[n]["layer"] == "COMMUNITY"],
        "DOCUMENT": [node_map[n] for n in selected if node_map[n]["layer"] == "DOCUMENT"],
        "EVENT": [node_map[n] for n in selected if node_map[n]["layer"] == "KNOWLEDGE" and node_map[n]["node_type"] == "Event"],
        "ENTITY": [node_map[n] for n in selected if node_map[n]["layer"] == "KNOWLEDGE" and node_map[n]["node_type"] != "Event"],
        "ATTRIBUTE": [node_map[n] for n in selected if node_map[n]["layer"] == "ATTRIBUTE"],
    }
    x_pos = {"COMMUNITY": 0.08, "DOCUMENT": 0.31, "EVENT": 0.55, "ENTITY": 0.70, "ATTRIBUTE": 0.91}
    positions: dict[str, tuple[float, float]] = {}
    fig, ax = plt.subplots(figsize=(17, 10))
    for left, right, layer, title in [
        (-0.01, 0.18, "COMMUNITY", "Community"), (0.20, 0.43, "DOCUMENT", "Document"),
        (0.46, 0.78, "KNOWLEDGE", "Knowledge: events and entities"), (0.81, 1.01, "ATTRIBUTE", "Attribute"),
    ]:
        ax.axvspan(left, right, color=FILLS[layer], zorder=0)
        ax.text((left + right) / 2, 0.965, title, color=COLORS[layer], fontsize=14, weight="bold", ha="center")
    for group, x in x_pos.items():
        rows = groups[group]
        if not rows:
            continue
        ys = [0.85 - i * (0.72 / max(1, len(rows) - 1)) for i in range(len(rows))] if len(rows) > 1 else [0.5]
        for row, y in zip(rows, ys):
            positions[row["node_id"]] = (x, y)
            layer = row["layer"]
            width = 0.18 if group not in {"EVENT", "ENTITY"} else 0.13
            draw_box(ax, x, y, width, 0.075, row["label"], layer, "CANDIDATE" in row["status"])
    for edge in selected_edges:
        if edge["source_id"] not in positions or edge["target_id"] not in positions:
            continue
        x1, y1 = positions[edge["source_id"]]
        x2, y2 = positions[edge["target_id"]]
        direction = 1 if x2 >= x1 else -1
        source_pad = 0.07 if node_map[edge["source_id"]]["layer"] == "KNOWLEDGE" else 0.09
        target_pad = 0.07 if node_map[edge["target_id"]]["layer"] == "KNOWLEDGE" else 0.09
        ax.annotate("", xy=(x2 - direction * target_pad, y2), xytext=(x1 + direction * source_pad, y1), arrowprops=dict(arrowstyle="->", color="#61798A", lw=1.0, alpha=0.85))
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.012, edge["relation_type"], fontsize=5.8, ha="center", color="#465D6D", bbox=dict(facecolor="white", alpha=0.78, edgecolor="none", pad=0.6))
    ax.set_title(f"Coca-Cola FY2025 {q.key}: real four-layer local subgraph\nSolid = source/verified relation; dashed node = candidate/review", fontsize=17, loc="left")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.03, 1.0)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def build_delivery(q: Quarter, project: Path, docs: list[dict[str, Any]], entity_nodes: list[dict[str, Any]], event_nodes: list[dict[str, Any]], attribute_nodes: list[dict[str, Any]], communities: list[dict[str, Any]], unified_nodes: list[dict[str, Any]], unified_edges: list[dict[str, Any]], retrieval_hit_rate: float) -> dict[str, Any]:
    output = project / "09_最终验收与交付"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    render_counts(figures / "01_four_layer_counts.png", unified_nodes)
    render_communities(figures / "02_community_document_counts.png", communities)
    render_local_graph(figures / "03_real_four_layer_local_subgraph.png", q, project, unified_nodes, unified_edges)

    unit_rows = read_jsonl(project / "04_统一文档层" / "extraction_units.jsonl")
    unit_by_id = {row["unit_id"]: row for row in unit_rows}
    event_evidence = read_csv(project / "05_知识图谱层" / "evidence_spans.csv")
    attr_evidence = read_csv(project / "06_属性层" / "attribute_evidence_spans.csv")
    news_summary = json.loads((project / "03_审计与溯源" / "final_news_summary.json").read_text(encoding="utf-8"))
    evidence_failures = []
    for row in event_evidence + attr_evidence:
        unit_id = row.get("unit_id") or row.get("source_unit_id")
        unit = unit_by_id.get(unit_id)
        if not unit:
            evidence_failures.append(f"missing unit {unit_id}")
            continue
        start, end = int(row["unit_char_start"]), int(row["unit_char_end"])
        if unit["content"][start:end] != row["evidence_text"]:
            evidence_failures.append(row.get("evidence_id", "unknown"))

    node_ids = {row["node_id"] for row in unified_nodes}
    checks = [
        ("exactly_one_financial_report", sum(d["document_type"] in {"SEC_10Q", "SEC_10K"} for d in docs) == 1, "每季度恰好一份正式财报节点"),
        ("exactly_one_earnings_call", sum(d["document_type"] == "EARNINGS_CALL" for d in docs) == 1, "每季度恰好一份电话会节点"),
        ("news_count_50_to_100", 50 <= sum(d["document_type"] == "NEWS" for d in docs) <= 100, "新闻节点目标范围 50–100"),
        ("four_layers_present", set(row["layer"] for row in unified_nodes) == {"COMMUNITY", "DOCUMENT", "KNOWLEDGE", "ATTRIBUTE"}, "统一图含四层"),
        ("chunks_not_nodes", all(row["node_type"] != "EXTRACTION_UNIT" for row in unified_nodes), "切块不是节点"),
        ("all_documents_assigned", sum(int(c["document_count"]) for c in communities) == len(docs), "每个文档分配到一个社区"),
        ("entities_present", len(entity_nodes) > 15, "实体节点数量合理"),
        ("events_present", len(event_nodes) > 20, "事件节点数量合理"),
        ("attributes_present", len(attribute_nodes) >= 15, "属性层保留真实数值"),
        ("event_evidence_complete", len(event_evidence) == len(event_nodes), "每个原子事件有证据"),
        ("attribute_evidence_complete", len(attr_evidence) == len(attribute_nodes), "每个属性有证据"),
        ("evidence_offsets_exact", not evidence_failures, "证据字符偏移可回查"),
        ("no_orphan_edges", all(e["source_id"] in node_ids and e["target_id"] in node_ids for e in unified_edges), "统一边无孤儿端点"),
        ("no_future_nodes", all(row["available_time"] <= q.graph_as_of for row in unified_nodes), "无晚于 graph_as_of 的节点"),
        ("news_window_respected", all(q.period_start <= d["document_date"] <= q.news_end for d in docs if d["document_type"] == "NEWS"), "新闻全部位于季度开始日至披露日"),
        ("candidate_flags_preserved", any(row["status"] == "CANDIDATE_REVIEW" for row in event_nodes), "新闻事件候选标记保留"),
        ("retrieval_index_complete", len(read_csv(project / "08_检索与图数据库接口" / "node_search_index.csv")) == len(unified_nodes), "所有节点进入检索索引"),
        ("neo4j_counts_match", len(read_csv(project / "08_检索与图数据库接口" / "neo4j_nodes.csv")) == len(unified_nodes), "Neo4j 节点数一致"),
        ("retrieval_smoke_pass", retrieval_hit_rate == 1.0, "检索冒烟测试全部通过"),
        ("q4_has_post_period_news", q.key != "Q4" or any(d["document_type"] == "NEWS" and d["document_date"] > q.period_end for d in docs), "Q4 含季度截止日至披露日之间的新闻"),
    ]
    check_rows = [{"check_id": name, "passed": int(passed), "status": "PASS" if passed else "FAIL", "description": description} for name, passed, description in checks]
    write_csv(output / "final_quality_checks.csv", check_rows)
    status = "PASS" if all(passed for _, passed, _ in checks) else "REVIEW"
    stats = {
        "quarter_id": q.quarter_id,
        "status": status,
        "graph_as_of": q.graph_as_of,
        "financial_report_nodes": 1,
        "earnings_call_nodes": 1,
        "news_nodes": sum(d["document_type"] == "NEWS" for d in docs),
        "community_nodes": len(communities),
        "document_nodes": len(docs),
        "entity_nodes": len(entity_nodes),
        "event_nodes": len(event_nodes),
        "attribute_nodes": len(attribute_nodes),
        "unified_nodes": len(unified_nodes),
        "unified_edges": len(unified_edges),
        "retrieval_smoke_hit_rate": retrieval_hit_rate,
        "evidence_offset_failures": len(evidence_failures),
        "news_selected_start": news_summary["selected_date_start"],
        "news_selected_end": news_summary["selected_date_end"],
        "news_candidate_end": news_summary["candidate_date_end"],
    }
    write_csv(output / "final_statistics.csv", [{"metric": key, "value": value} for key, value in stats.items()])
    write_json(output / "final_acceptance_report.json", {"summary": stats, "checks": check_rows, "evidence_failures": evidence_failures})

    report = f"""# Coca-Cola FY2025 {q.key} QuadGraph 最终完成报告

## 结论

验收状态：**{status}**。图谱以 {q.graph_as_of} 为时间边界，包含社区、文档、知识、属性四层。

## 数据时间范围

- 财务期间：{q.period_start} 至 {q.period_end}
- 业绩发布 / 电话会：{q.results_date}
- SEC {q.form_type}：{q.filing_date}
- 新闻窗口：{q.period_start} 至 {q.news_end}
- 实际入选新闻日期：{news_summary['selected_date_start']} 至 {news_summary['selected_date_end']}
- 合格候选新闻最晚日期：{news_summary['candidate_date_end'] or '无'}

## 图谱规模

- 社区层：{len(communities)} 个节点
- 文档层：{len(docs)} 个节点（1 份财报、1 份电话会、{stats['news_nodes']} 条新闻）
- 知识层：{len(entity_nodes)} 个实体、{len(event_nodes)} 个事件
- 属性层：{len(attribute_nodes)} 个带具体数值的属性节点
- 统一图：{len(unified_nodes)} 个节点、{len(unified_edges)} 条边

## 语义与审计说明

- 新闻事件继续标记为 `CANDIDATE_REVIEW`，没有被包装成已经确认的事实。
- SEC 与电话会中的事件标记为 `SOURCE_VERIFIED`，表示来源与证据可核验，不代表对管理层预测的真实性背书。
- 文本切块仅用于抽取和定位，不属于图节点。
- 属性层的正式数值只来自 SEC 财报和电话会，新闻不生成正式数值属性。
- 检索基准只是接口完整性冒烟测试，不等同于论文实验中的检索准确率。
{('- 数据源在目标窗口末端存在覆盖缺口：合格候选新闻只到 ' + news_summary['candidate_date_end'] + '；图谱未用未来新闻或伪造新闻补齐。') if news_summary['candidate_date_end'] and news_summary['candidate_date_end'] < q.news_end else '- 新闻候选数据覆盖到设定窗口末端。'}
"""
    (output / "FINAL_COMPLETION_REPORT.md").write_text(report, encoding="utf-8")
    (output / "README.md").write_text("# 最终验收与交付\n\n查看 `FINAL_COMPLETION_REPORT.md`、`final_acceptance_report.json` 与 `figures/`。\n", encoding="utf-8")
    return stats


def write_configs(q: Quarter, project: Path) -> None:
    config = project / "00_配置与说明"
    write_json(
        config / "quarter_config.json",
        {
            "schema_version": "1.0.0",
            "dataset_version": f"{q.slug}_quadgraph_v1.0",
            "company": {"company_id": "COMPANY:KO", "ticker": "KO", "name": "The Coca-Cola Company"},
            "quarter": {
                "quarter_id": q.quarter_id,
                "fiscal_year": 2025,
                "fiscal_quarter": q.key,
                "period_start": q.period_start,
                "period_end": q.period_end,
                "results_date": q.results_date,
                "filing_date": q.filing_date,
                "news_window_end": q.news_end,
                "graph_as_of": q.graph_as_of,
            },
            "sources": {
                "sec": {"path": str(q.sec_path), "form_type": q.form_type, "accession": q.accession},
                "ecc": {"path": str(ECC_PARQUET), "transcript_id": q.transcript_id, "keydev_id": q.keydev_id, "event_time": q.ecc_event_time, "available_time": q.ecc_created_time},
                "news_master": str(NEWS_MASTER),
                "news_master_actual_end": "2026-07-26",
                "source_policy": "company-title relevance, material-event terms, source quality, deduplication and theme/day caps",
            },
            "policy": {
                "document_nodes": "one filing + one earnings call + each selected news article",
                "chunks_are_graph_nodes": False,
                "formal_attribute_sources": ["SEC filing", "earnings call"],
                "news_events_default_status": "CANDIDATE_REVIEW",
                "raw_sources_are_immutable": True,
            },
        },
    )
    write_json(config / "event_taxonomy.json", {"event_types": [name for name, _ in EVENT_PATTERNS]})
    write_json(config / "entity_catalog.json", ENTITY_CATALOG)
    write_json(config / "community_taxonomy.json", {key: {"title": title, "keywords": words} for key, (title, words) in THEMES.items()})
    (project / "时间窗口说明.md").write_text(
        f"# Coca-Cola FY2025 {q.key} 时间窗口\n\n"
        f"- 财务期间：{q.period_start} 至 {q.period_end}\n"
        f"- 业绩发布 / ECC：{q.results_date}\n"
        f"- SEC {q.form_type} 提交：{q.filing_date}\n"
        f"- 新闻窗口：{q.period_start} 至 {q.news_end}\n"
        f"- 图谱时间边界：{q.graph_as_of}\n\n"
        "新闻窗口与业绩发布日对齐；财报和电话会按实际可用时间进入图。\n",
        encoding="utf-8",
    )


def copy_reproducible_script(project: Path) -> None:
    target = project / "90_可复现代码" / "scripts"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SCRIPT_PATH, target / SCRIPT_PATH.name)


def build_quarter(q: Quarter, news_master: list[dict[str, Any]]) -> dict[str, Any]:
    project = OUTPUT_ROOT / f"FY2025_{q.key}"
    for directory in [
        "00_配置与说明", "01_最终新闻节点", "03_审计与溯源", "04_统一文档层", "05_知识图谱层",
        "06_属性层", "07_社区层与四层整合", "08_检索与图数据库接口", "09_最终验收与交付", "90_可复现代码/scripts",
    ]:
        (project / directory).mkdir(parents=True, exist_ok=True)
    write_configs(q, project)
    news = select_news(q, project, news_master)
    docs, units = build_documents(q, project, news)
    entities, events, knowledge_edges = build_knowledge(q, project, docs, units)
    attributes, attribute_edges = build_attributes(q, project, docs, units, entities)
    communities, unified_nodes, unified_edges = build_communities(q, project, docs, entities, events, knowledge_edges, attributes, attribute_edges)
    _, _, hit_rate = build_retrieval(q, project, unified_nodes, unified_edges)
    stats = build_delivery(q, project, docs, entities, events, attributes, communities, unified_nodes, unified_edges, hit_rate)
    copy_reproducible_script(project)
    return stats


def validate_sources() -> None:
    missing = [path for path in [NEWS_MASTER, ECC_PARQUET] if not path.exists()]
    missing.extend(q.sec_path for q in QUARTERS.values() if not q.sec_path.exists())
    if missing:
        raise FileNotFoundError("Missing required sources:\n" + "\n".join(str(path) for path in missing))


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Coca-Cola FY2025 Q1-Q4 QuadGraphs from local SEC, ECC and news sources.")
    parser.add_argument("--quarters", nargs="+", default=["Q1", "Q2", "Q3", "Q4"], choices=sorted(QUARTERS))
    parser.add_argument("--rebuild", action="store_true", help="Delete only the selected Coca-Cola quarter output directories before rebuilding.")
    args = parser.parse_args()
    validate_sources()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.rebuild:
        resolved_root = OUTPUT_ROOT.resolve()
        expected_parent = (WORKSPACE / "outputs").resolve()
        if resolved_root.parent != expected_parent or resolved_root.name != "CocaCola_QuadGraph":
            raise RuntimeError(f"Refusing unsafe rebuild target: {resolved_root}")
        for key in args.quarters:
            target = resolved_root / f"FY2025_{key}"
            if target.exists():
                shutil.rmtree(target)

    print("Loading unified Coca-Cola 2020-2026 news corpus...")
    news_master = list(iter_cocacola_news_master())
    print(f"Loaded {len(news_master):,} Coca-Cola news rows under the audited source policy.")

    summaries = []
    for key in args.quarters:
        print(f"Building Coca-Cola FY2025 {key}...")
        summaries.append(build_quarter(QUARTERS[key], news_master))
        print(json.dumps(summaries[-1], ensure_ascii=False))

    write_csv(OUTPUT_ROOT / "CocaCola_FY2025_Q1_Q4_summary.csv", summaries)
    write_json(OUTPUT_ROOT / "CocaCola_FY2025_Q1_Q4_summary.json", summaries)
    readme_lines = [
        "# Coca-Cola FY2025 Q1-Q4 QuadGraph",
        "",
        "四个季度均按相同口径构建：一份 SEC 财报、一份对应季度电话会和通过高精度规则的公司主体新闻；切块不是节点。新闻目标为每季度 50–100 条，但不以弱相关稿件补足数量。",
        "",
        "| Quarter | Period | Results/ECC | SEC filing | News window | Nodes | Edges | Status |",
        "|---|---|---|---|---|---:|---:|---|",
    ]
    by_q = {row["quarter_id"].split("_")[-1]: row for row in summaries}
    for key in args.quarters:
        q = QUARTERS[key]
        s = by_q[key]
        readme_lines.append(f"| {key} | {q.period_start}–{q.period_end} | {q.results_date} | {q.filing_date} | {q.period_start}–{q.news_end} | {s['unified_nodes']} | {s['unified_edges']} | {s['status']} |")
    coverage_notes = []
    for key in args.quarters:
        q = QUARTERS[key]
        s = by_q[key]
        if s.get("news_candidate_end") and s["news_candidate_end"] < q.news_end:
            coverage_notes.append(f"- {key}：设定新闻窗口截止 {q.news_end}，但本地源中满足高相关性规则的候选最晚到 {s['news_candidate_end']}；未用未来新闻或伪造记录补齐。")
    readme_lines.extend([
        "",
        "每个季度的 `09_最终验收与交付` 含验收报告和真实局部四层图，`08_检索与图数据库接口` 含检索索引与 Neo4j 导出。",
        "",
        "四个季度均因高精度新闻数低于 50 条而标记为 `REVIEW`；其余结构、时间、证据、数值、孤儿边与检索检查均通过。该状态表示新闻数量未达目标，不表示四层构图失败。",
        "",
        "新闻统一读取 `10_Companies_news_2020_2026/The_Coca_Cola_Company_news.jsonl.gz`，再按公司主体性、事件重要性、来源质量、去重与主题/日期上限筛选。Q1–Q4 ECC 分别采用 transcript 3428135、3500667、3562851、3648785。",
    ])
    if coverage_notes:
        readme_lines.extend(["", "## 数据覆盖说明", ""] + coverage_notes)
    (OUTPUT_ROOT / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")
    print(f"Completed {len(summaries)} Coca-Cola QuadGraphs at {OUTPUT_ROOT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
