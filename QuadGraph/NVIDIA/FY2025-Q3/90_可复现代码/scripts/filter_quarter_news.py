from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import html
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


DEFAULT_INPUT = Path(
    r"D:\G-M\outputs\Apple_Microsoft_news_2020_2025\NVIDIA_Corporation_news.jsonl.gz"
)
DEFAULT_PROJECT_ROOT = Path(r"D:\G-M\outputs\NVIDIA_QuadGraph\FY2025_Q3")
DEFAULT_ROOT = DEFAULT_PROJECT_ROOT / "03_审计与溯源" / "自动筛选中间结果"
DEFAULT_CONFIG = DEFAULT_PROJECT_ROOT / "00_配置与说明" / "news_filter_config.json"


COMPANY_RE = re.compile(
    r"\b(?:NVIDIA(?:\s+Corporation|\s+Corp\.?)?|Nvidia|NVDA|Jensen\s+Huang|"
    r"Colette\s+Kress)\b",
    re.IGNORECASE,
)
COMPANY_PRODUCT_RE = re.compile(
    r"\b(?:CUDA|Blackwell|Hopper|Ampere|Grace(?:\s+Hopper)?|"
    r"H100|H200|B100|B200|GB200|GH200|DGX|HGX|GeForce|RTX(?:\s+\d{3,4})?|"
    r"Omniverse|NIMs?|NeMo|TensorRT|Triton|NVLink|Spectrum-X|InfiniBand|"
    r"Mellanox|NVIDIA\s+(?:AI\s+Enterprise|ACE|DRIVE|Isaac|Jetson)|"
    r"GeForce\s+NOW|CloudXR|cuDNN|CUDA-X)\b",
    re.IGNORECASE,
)
INCIDENTAL_NVIDIA_RE = re.compile(
    r"\b(?:former\s+|ex[- ]|veteran\s+(?:of\s+)?)NVIDIA\b|"
    r"\bNVIDIA\s+(?:veteran|alumnus|alumna)\b",
    re.IGNORECASE,
)
PRODUCT_COMPARISON_RE = re.compile(
    r"\b(?:like|unlike|versus|vs\.?|compared\s+(?:to|with)|alternative\s+to|"
    r"rival\s+to|better\s+than|below|against)\b.{0,45}\b(?:CUDA|Blackwell|Hopper|H100|H200|B100|B200|GB200|GeForce|RTX|NVIDIA)\b",
    re.IGNORECASE,
)
ACTION_RE = re.compile(
    r"\b(?:announc(?:e|ed|es|ing)|launch(?:ed|es|ing)?|release(?:d|s|ing)?|"
    r"introduc(?:e|ed|es|ing)|chang(?:e|ed|es|ing)|rais(?:e|ed|es|ing)|"
    r"cut(?:s|ting)?|reduc(?:e|ed|es|ing)|expand(?:ed|s|ing)?|"
    r"restrict(?:ed|s|ing)?|delay(?:ed|s|ing)?|discontinu(?:e|ed|es|ing)|"
    r"appoint(?:ed|s|ing)?|resign(?:ed|s|ing)?|sue(?:d|s|ing)?|settle(?:d|s|ing)?|"
    r"investigat(?:e|ed|es|ing)|approv(?:e|ed|es|ing)|reject(?:ed|s|ing)?|"
    r"recall(?:ed|s|ing)?|acquir(?:e|ed|es|ing)|partner(?:ed|s|ing)?|"
    r"invest(?:ed|s|ing)?|fine(?:d|s|ing)?|ban(?:ned|s|ning)?|"
    r"open(?:ed|s|ing)?|clos(?:e|ed|es|ing)|halt(?:ed|s|ing)?|"
    r"report(?:ed|s|ing)?|post(?:ed|s|ing)?|record(?:ed|s|ing)?|"
    r"surpass(?:ed|es|ing)?|declin(?:e|ed|es|ing)|fall(?:s|ing)?|fell|"
    r"grow(?:s|ing)?|grew|increase(?:d|s|ing)?|decrease(?:d|s|ing)?|"
    r"withdraw(?:s|ing)?|withdrew|forecast(?:s|ing)?|expect(?:ed|s|ing)?)\b",
    re.IGNORECASE,
)
MATERIAL_RE = re.compile(
    r"\b(?:revenue|sales|profit|earnings|income|EPS|margin|cash|debt|dividend|"
    r"buyback|repurchase|guidance|forecast|tariff|supply\s+chain|supplier|"
    r"antitrust|regulat(?:or|ion|ory)|lawsuit|litigation|investigation|fine|"
    r"privacy|security|breach|artificial\s+intelligence|AI|fee|commission|policy|"
    r"semiconductor|GPU|accelerator|data\s+cent(?:er|re)|HBM|foundry|wafer|"
    r"export\s+(?:control|license)|China|Taiwan|TSMC|product|service|chip|factory|market|country|employees?|"
    r"executive|CEO|CFO|partnership|acquisition|investment|recall|ban)\b",
    re.IGNORECASE,
)
NUMERIC_CHANGE_RE = re.compile(
    r"(?:\$\s?\d|\b\d+(?:\.\d+)?\s?(?:%|percent|billion|million)|"
    r"\b(?:up|down|rose|fell|grew|declined|increased|decreased)\s+\d)",
    re.IGNORECASE,
)
RUMOR_RE = re.compile(
    r"\b(?:rumou?r(?:ed|s)?|reportedly|may|might|could|expected\s+to|"
    r"is\s+said\s+to|sources?\s+say|unconfirmed)\b",
    re.IGNORECASE,
)


KNOWN_EVENT_PATTERNS: dict[str, list[str]] = {
    "FINANCIAL_PERFORMANCE_CHANGE": [
        r"\b(?:revenue|sales|net\s+income|profit|earnings|EPS|gross\s+margin)\b.{0,90}"
        r"\b(?:increase|decrease|rise|rose|fall|fell|grow|grew|declin|record|beat|miss)",
        r"\b(?:increase|decrease|rise|rose|fall|fell|grow|grew|declin|record)\w*\b.{0,90}"
        r"\b(?:revenue|sales|net\s+income|profit|earnings|EPS|gross\s+margin)\b",
    ],
    "GUIDANCE_CHANGE": [
        r"\b(?:guidance|outlook|forecast|expects?)\b.{0,100}"
        r"\b(?:raise|lower|cut|withdraw|increase|decrease|range|quarter)\w*\b"
    ],
    "PRODUCT_OR_SERVICE_LAUNCH": [
        r"\b(?:launch|release|introduc|unveil|debut)\w*\b.{0,100}"
        r"\b(?:CUDA|Blackwell|Hopper|Grace|H100|H200|B100|B200|GB200|DGX|GeForce|RTX|"
        r"Omniverse|NIM|NeMo|Spectrum-X|InfiniBand|DRIVE|Jetson|Isaac|GPU|chip|service|product|AI)\b"
    ],
    "PRODUCT_CHANGE_OR_DISCONTINUATION": [
        r"\b(?:delay|discontinu|retire|halt|stop|remove|redesign|upgrade|update)\w*\b.{0,100}"
        r"\b(?:product|service|GPU|chip|accelerator|platform|architecture|feature|model)\b"
    ],
    "REGULATORY_ACTION": [
        r"\b(?:regulat|antitrust|competition\s+authority|European\s+Commission|DOJ|FTC|"
        r"Commerce\s+Department|export\s+control|export\s+license)\w*\b.{0,120}"
        r"\b(?:investigat|charge|fine|rule|order|accus|require|restrict|ban|probe|case|license)\w*\b",
        r"\b(?:investigat|fine|order|restrict|ban|probe|charge|license)\w*\b.{0,120}"
        r"\b(?:regulat|antitrust|DOJ|FTC|Commerce\s+Department|export\s+control)\w*\b",
    ],
    "LITIGATION_OR_LEGAL_DISPUTE": [
        r"\b(?:lawsuit|litigation|court|judge|sued|settlement|legal\s+dispute|appeal)\b"
    ],
    "PARTNERSHIP_OR_AGREEMENT": [
        r"\b(?:partner|partnership|agreement|deal|collaborat|joint\s+venture)\w*\b"
    ],
    "ACQUISITION_OR_DIVESTITURE": [
        r"\b(?:acquir|acquisition|takeover|buyout|divest|sell(?:ing)?\s+(?:its|the)\s+business)\w*\b"
    ],
    "INVESTMENT_OR_CAPEX": [
        r"\b(?:invest|investment|spend|spending|capital\s+expenditure|capex)\w*\b.{0,120}"
        r"\b(?:AI|cloud|data\s+cent(?:er|re)|chip|infrastructure|energy|billion|million)\b",
        r"\b(?:AI|cloud|data\s+cent(?:er|re)|chip|infrastructure|energy)\b.{0,120}"
        r"\b(?:invest|investment|spend|spending|capex)\w*\b",
        r"\b(?:rais(?:e|ed|es|ing)|funding\s+round)\b.{0,180}\b(?:investors?\s+including|backed\s+by)\b.{0,80}\bNVIDIA\b",
        r"\bNVIDIA\b.{0,160}\b(?:invest(?:ed|s|ing)?|back(?:ed|s|ing)?|participat(?:e|ed|es|ing))\b.{0,120}\b(?:funding|round|startup|company)\b",
    ],
    "EXECUTIVE_OR_GOVERNANCE_CHANGE": [
        r"\b(?:appoint|resign|step(?:s|ped)?\s+down|retire|named|replace|join|leave|left|hire)\w*\b.{0,90}"
        r"\b(?:CEO|CFO|executive|director|board|chief|vice\s+president|VP)\b",
        r"\b(?:CEO|CFO|executive|director|board|chief|vice\s+president|VP)\b.{0,90}"
        r"\b(?:appoint|resign|step(?:s|ped)?\s+down|retire|named|replace|join|leave|left|leaving|hire)\w*\b",
    ],
    "SHARE_REPURCHASE": [r"\b(?:share|stock)\s+(?:repurchase|buyback)\b"],
    "DIVIDEND_ACTION": [r"\bdividend\b.{0,80}\b(?:raise|increase|cut|declare|pay)\w*\b"],
    "SUPPLY_CHAIN_EVENT": [
        r"\b(?:supply\s+chain|supplier|production|factory|manufactur|foundry|wafer|HBM|TSMC|CoWoS)\w*\b.{0,120}"
        r"\b(?:disrupt|shortage|delay|shift|move|expand|cut|halt|resume|ramp|capacity)\w*\b"
    ],
    "CYBERSECURITY_OR_PRIVACY_EVENT": [
        r"\b(?:cyber|security|privacy|data\s+breach|vulnerability|exploit|hack)\w*\b.{0,120}"
        r"\b(?:incident|breach|attack|patch|fix|investigat|disclos|expos)\w*\b"
    ],
    "WORKFORCE_CHANGE": [
        r"\b(?:layoff|job\s+cut|workforce|employees?|staff)\w*\b.{0,100}"
        r"\b(?:cut|reduc|hire|expand|lay\s+off)\w*\b"
    ],
    "PRICING_OR_PLATFORM_POLICY_CHANGE": [
        r"\b(?:fee|price|pricing|license|subscription|marketplace)\b.{0,120}"
        r"\b(?:change|raise|lower|cut|allow|restrict|require)\w*\b"
    ],
    "MARKET_EXPANSION_OR_EXIT": [
        r"\b(?:enter|expand|open|exit|withdraw|close)\w*\b.{0,100}"
        r"\b(?:market|country|region|store|office)\b"
    ],
    "TARIFF_OR_TRADE_IMPACT": [
        r"\b(?:tariff|trade\s+war|import\s+dut|export\s+control|export\s+license|China\s+restriction)\w*\b",
        r"\b(?:restrict(?:ed|ions?)?|ban(?:ned)?)\b.{0,80}\bexport\w*\b.{0,80}\b(?:China|Chinese)\b",
        r"\b(?:China|Chinese)\b.{0,120}\b(?:export\s+control|export\s+restriction|sanction|smuggl|bypass)\w*\b"
    ],
}


NOISE_PATTERNS: dict[str, str] = {
    "HOW_TO": r"\b(?:how\s+to|tips?\s+for|guide\s+to|tutorial|troubleshoot|do\s+this\s+to|reclaim\s+space)\b",
    "DEAL_OR_DISCOUNT": r"(?:\b(?:best\s+deal|discount|coupon|save\s+\$|sale\s+price|price\s+drop|limited\s+time\s+offer|on\s+sale|lowest\s+price|spring\s+sale|\d+%\s+off)\b|\$\d+(?:\.\d+)?\s+off\b)",
    "PRODUCT_REVIEW": r"\b(?:review|hands-on|tested|versus|\bvs\.?\b|unboxing)\b",
    "LISTICLE": r"^(?:the\s+)?\d+\s+(?:best|ways|reasons|things|features)|\b(?:best|top)\s+\d+\b",
    "STOCK_COMMENTARY": r"\b(?:price\s+target|should\s+you\s+buy|buy\s+this\s+stock|stock\s+to\s+buy|technical\s+analysis|rating\s+upgrade|fairly\s+valued|stock\s+optimism|stock\s+faces\s+pressure|Cramer|Wall\s+Street\s+to\s+defend\s+stock|NVIDIA\s+stock\s+(?:rises|falls|slump|reeling|optimism)|NVDA\s+stock|stock\s+rises\s+as)\b",
    "INSTITUTIONAL_HOLDINGS": r"\b(?:(?:sells?|buys?|purchases?|acquires?|trims?|cuts?|grows?|boosts?|raises?|lifts?|lowers?|lessens?|increases?|decreases?)\s+(?:(?:its|the)\s+)?(?:[\d,]+\s+shares?|(?:stock\s+)?(?:position|holdings?|stake))|[\d,]+\s+shares?\s+in\s+NVIDIA\b.{0,80}\b(?:acquired|bought|purchased|sold)|shares?\s+(?:sold|purchased|acquired|bought)|(?:trims?|reduces?|increases?|decreases?|grows?|boosts?)\s+(?:stock\s+)?(?:holdings?|stake)\s+in\s+NVIDIA|(?:stock\s+)?position\s+(?:lowered|reduced|trimmed|increased|raised|lifted|boosted|cut)|reduces?\s+(?:its\s+)?(?:position|holdings)|grows?\s+stock\s+holdings|largest\s+position|has\s+\$[\d.]+\s+(?:million|billion)\s+(?:position|holdings)|takes?\s+\$[\d,]+\s+position|invests?\s+\$[\d.]+\s+(?:million|billion)\s+in)\b",
    "BUYING_GUIDE_OR_EXPLAINER": r"^(?:what\s+(?:is|does)|why\s+i\s+prefer|everything\s+you\s+need\s+to\s+know)|\b(?:models?\s+you\s+can\s+buy|subscription\s+cost|what\s+it\s+means\s+for\s+you|best\s+(?:GPU|graphics\s+card|GeForce|RTX))\b",
    "NEWS_ROUNDUP": r"\b(?:news\s*\([^)]*\)|weekly\s+roundup|daily\s+briefing|news\s+briefing|and\s+more)\b",
    "HISTORICAL_RETROSPECTIVE": r"\b(?:today\s+in\s+NVIDIA\s+history|on\s+this\s+day)\b",
    "PRESS_RELEASE_REPRINT": r"\b(?:press\s+release|PR\s+Newswire|GlobeNewswire)\b",
    "RUMOR": RUMOR_RE.pattern,
}


HARD_NOISE = {
    "HOW_TO",
    "DEAL_OR_DISCOUNT",
    "PRODUCT_REVIEW",
    "LISTICLE",
    "STOCK_COMMENTARY",
    "INSTITUTIONAL_HOLDINGS",
    "BUYING_GUIDE_OR_EXPLAINER",
    "NEWS_ROUNDUP",
    "HISTORICAL_RETROSPECTIVE",
    "INCIDENTAL_NVIDIA_REFERENCE",
    "PRODUCT_COMPARISON_ONLY",
}
TRACKING_QUERY_KEYS = {
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "source",
}


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(*parts: str, length: int = 16) -> str:
    value = "\x1f".join(parts).encode("utf-8", errors="replace")
    return hashlib.sha256(value).hexdigest()[:length]


def clean_text(value: Any) -> str:
    text = "" if value is None else str(value)
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\ufffd", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_title(value: Any) -> str:
    text = clean_text(value).lower()
    text = re.sub(r"[^a-z0-9%$]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def canonicalize_url(value: Any) -> str:
    raw = clean_text(value)
    if not raw:
        return ""
    try:
        split = urlsplit(raw)
        query = []
        for key, val in parse_qsl(split.query, keep_blank_values=True):
            lower = key.lower()
            if lower.startswith("utm_") or lower in TRACKING_QUERY_KEYS:
                continue
            query.append((key, val))
        path = split.path.rstrip("/") or "/"
        return urlunsplit(
            (split.scheme.lower(), split.netloc.lower(), path, urlencode(query), "")
        )
    except ValueError:
        return raw


def source_domain(row: dict[str, Any]) -> str:
    url = row.get("canonical_url") or row.get("url") or ""
    try:
        domain = urlsplit(str(url)).netloc.lower()
        if domain.startswith("www."):
            domain = domain[4:]
        return domain or clean_text(row.get("source")).lower()
    except ValueError:
        return clean_text(row.get("source")).lower()


def parse_iso_date(value: Any) -> date | None:
    text = clean_text(value)[:10]
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def classify_temporal_role(day: date, config: dict[str, Any]) -> str | None:
    graph = config["graph"]
    period_start = date.fromisoformat(graph["period_start"])
    period_end = date.fromisoformat(graph["period_end"])
    disclosure_start = date.fromisoformat(graph["disclosure_start"])
    graph_as_of = date.fromisoformat(graph["graph_as_of"])
    if period_start <= day <= period_end:
        return "IN_FISCAL_QUARTER"
    include_disclosure = bool(
        config.get("policy", {}).get("include_earnings_disclosure_window", True)
    )
    if include_disclosure and disclosure_start <= day <= graph_as_of:
        return "EARNINGS_DISCLOSURE"
    return None


def split_sentences(text: str) -> list[str]:
    normalized = clean_text(text)
    if not normalized:
        return []
    pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", normalized)
    return [piece.strip() for piece in pieces if piece.strip()]


def title_token_set(title: str) -> set[str]:
    stop = {
        "a",
        "an",
        "and",
        "as",
        "at",
        "for",
        "from",
        "in",
        "is",
        "of",
        "on",
        "the",
        "to",
        "with",
    }
    return {
        token
        for token in re.findall(r"[a-z0-9]+", title.lower())
        if len(token) > 1 and token not in stop
    }


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def compile_event_patterns() -> dict[str, list[re.Pattern[str]]]:
    return {
        event_type: [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
        for event_type, patterns in KNOWN_EVENT_PATTERNS.items()
    }


COMPILED_EVENT_PATTERNS = compile_event_patterns()
COMPILED_NOISE_PATTERNS = {
    key: re.compile(pattern, re.IGNORECASE) for key, pattern in NOISE_PATTERNS.items()
}


def sentence_has_company(sentence: str) -> bool:
    if INCIDENTAL_NVIDIA_RE.search(sentence):
        return False
    return bool(COMPANY_RE.search(sentence) or COMPANY_PRODUCT_RE.search(sentence))


def event_matches(sentence: str) -> list[str]:
    matches = []
    for event_type, patterns in COMPILED_EVENT_PATTERNS.items():
        if any(pattern.search(sentence) for pattern in patterns):
            matches.append(event_type)
    return matches


def source_class(row: dict[str, Any], config: dict[str, Any]) -> str:
    source = clean_text(row.get("source"))
    policy = config["source_policy"]
    if int(row.get("source_quality_tier") or 0) >= 4 or source in policy["trusted_sources"]:
        return "TRUSTED"
    if source in policy["specialist_sources"]:
        return "SPECIALIST"
    if source in policy["low_independence_sources"]:
        return "LOW_INDEPENDENCE"
    return "GENERAL"


def normalize_article(
    raw: dict[str, Any], row_number: int, config: dict[str, Any]
) -> dict[str, Any] | None:
    day = parse_iso_date(raw.get("date") or raw.get("datetime"))
    if day is None:
        return None
    temporal_role = classify_temporal_role(day, config)
    if temporal_role is None:
        return None

    title = clean_text(raw.get("title"))
    description = clean_text(raw.get("description"))
    content = clean_text(raw.get("content"))
    normalized_title = normalize_title(title)
    canonical_url = canonicalize_url(raw.get("url"))
    raw_news_id = "RAWNEWS:NVDA:" + stable_hash(
        day.isoformat(), normalized_title, canonical_url, length=20
    )
    text_sha256 = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()
    result = dict(raw)
    result.update(
        {
            "raw_news_id": raw_news_id,
            "original_row_number": row_number,
            "date": day.isoformat(),
            "title": title,
            "normalized_title": normalized_title,
            "description": description,
            "content": content,
            "lead_text": content[:2000],
            "canonical_url": canonical_url,
            "text_sha256": text_sha256,
            "temporal_role": temporal_role,
            "graph_as_of": config["graph"]["graph_as_of"],
        }
    )
    result["source_domain"] = source_domain(result)
    result["source_class"] = source_class(result, config)
    return result


def analyze_article(row: dict[str, Any]) -> dict[str, Any]:
    title = row["title"]
    description = row["description"]
    lead = row["lead_text"]
    incidental_microsoft_reference = bool(
        INCIDENTAL_NVIDIA_RE.search(" ".join((title, description)))
    )
    title_direct = bool(COMPANY_RE.search(title)) and not incidental_microsoft_reference
    description_direct = bool(COMPANY_RE.search(description)) and not incidental_microsoft_reference
    title_product = bool(COMPANY_PRODUCT_RE.search(title))
    description_product = bool(COMPANY_PRODUCT_RE.search(description))
    content_direct = bool(COMPANY_RE.search(lead))
    content_product = bool(COMPANY_PRODUCT_RE.search(lead))

    if title_direct:
        relevance = "STRONG"
        relevance_points = 3
    elif title_product or description_direct or description_product:
        relevance = "MEDIUM"
        relevance_points = 2
    elif content_direct or content_product or row.get("relation") == "direct":
        relevance = "WEAK"
        relevance_points = 1
    else:
        relevance = "NONE"
        relevance_points = 0

    analysis_text = " ".join(part for part in (title, description, lead) if part)
    sentences = [title, description] + split_sentences(lead)
    sentences = [clean_text(sentence) for sentence in sentences if clean_text(sentence)]

    known_evidence: dict[str, str] = {}
    open_evidence = ""
    for sentence in sentences:
        if not sentence_has_company(sentence):
            continue
        mapped = event_matches(sentence)
        for event_type in mapped:
            known_evidence.setdefault(event_type, sentence[:1000])
        if (
            not mapped
            and ACTION_RE.search(sentence)
            and MATERIAL_RE.search(sentence)
            and not open_evidence
        ):
            open_evidence = sentence[:1000]

    known_types = sorted(known_evidence)
    open_event = bool(open_evidence)
    numeric_signal = bool(NUMERIC_CHANGE_RE.search(analysis_text))
    noise_scan_text = re.sub(r"[-–—_:]+", " ", " ".join((title, description)))
    noise_types = sorted(
        name
        for name, pattern in COMPILED_NOISE_PATTERNS.items()
        if pattern.search(noise_scan_text)
    )
    if incidental_microsoft_reference:
        noise_types.append("INCIDENTAL_NVIDIA_REFERENCE")
    if not title_direct and title_product and PRODUCT_COMPARISON_RE.search(title):
        noise_types.append("PRODUCT_COMPARISON_ONLY")
    noise_types = sorted(set(noise_types))
    assertion_status = "RUMOR" if RUMOR_RE.search(" ".join((title, description))) else "FACT_CANDIDATE"

    row.update(
        {
            "company_relevance": relevance,
            "company_relevance_points": relevance_points,
            "title_direct_company": title_direct,
            "title_product": title_product,
            "known_event_types": known_types,
            "known_event_evidence": known_evidence,
            "open_event_flag": open_event,
            "open_event_evidence": open_evidence,
            "numeric_change_signal": numeric_signal,
            "noise_types": noise_types,
            "assertion_status": assertion_status,
            "meaningful_edge_candidate": bool(known_types or open_event),
        }
    )
    return row


def build_duplicate_clusters(
    rows: list[dict[str, Any]], config: dict[str, Any]
) -> tuple[list[list[int]], list[str]]:
    warnings: list[str] = []
    union_find = UnionFind(len(rows))

    exact_keys: dict[tuple[str, str], int] = {}
    content_keys: dict[str, int] = {}
    for index, row in enumerate(rows):
        title_key = (row["date"], row["normalized_title"])
        if row["normalized_title"]:
            if title_key in exact_keys:
                union_find.union(index, exact_keys[title_key])
            else:
                exact_keys[title_key] = index
        if len(row["content"]) >= 200:
            content_hash = row["text_sha256"]
            if content_hash in content_keys:
                union_find.union(index, content_keys[content_hash])
            else:
                content_keys[content_hash] = index

    if len(rows) > 1:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.neighbors import NearestNeighbors

            texts = [
                " ".join((row["normalized_title"], row["description"], row["lead_text"][:800]))
                for row in rows
            ]
            vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=2,
                max_features=int(config["clustering"]["max_tfidf_features"]),
                sublinear_tf=True,
            )
            matrix = vectorizer.fit_transform(texts)
            threshold = float(config["clustering"]["near_duplicate_similarity"])
            model = NearestNeighbors(
                metric="cosine", algorithm="brute", radius=1.0 - threshold, n_jobs=-1
            )
            model.fit(matrix)
            distances, neighbors = model.radius_neighbors(matrix, return_distance=True)
            maximum_gap = int(config["clustering"]["maximum_date_gap_days"])
            minimum_jaccard = float(
                config["clustering"]["minimum_title_token_jaccard"]
            )
            title_tokens = [title_token_set(row["normalized_title"]) for row in rows]
            parsed_dates = [date.fromisoformat(row["date"]) for row in rows]
            for left, (distance_values, neighbor_values) in enumerate(
                zip(distances, neighbors)
            ):
                for distance_value, right_value in zip(distance_values, neighbor_values):
                    right = int(right_value)
                    if right <= left:
                        continue
                    if abs((parsed_dates[left] - parsed_dates[right]).days) > maximum_gap:
                        continue
                    similarity = 1.0 - float(distance_value)
                    title_overlap = jaccard(title_tokens[left], title_tokens[right])
                    if similarity >= threshold and title_overlap >= minimum_jaccard:
                        union_find.union(left, right)
        except (ImportError, ValueError) as exc:
            warnings.append(
                "TF-IDF near-duplicate clustering was unavailable; exact duplicate "
                f"clustering only. Detail: {exc}"
            )

    grouped: dict[int, list[int]] = defaultdict(list)
    for index in range(len(rows)):
        grouped[union_find.find(index)].append(index)
    clusters = sorted(grouped.values(), key=lambda values: min(values))
    return clusters, warnings


def representative_index(
    member_indexes: list[int], rows: list[dict[str, Any]]
) -> int:
    relevance_rank = {"NONE": 0, "WEAK": 1, "MEDIUM": 2, "STRONG": 3}
    source_rank = {"LOW_INDEPENDENCE": 0, "GENERAL": 1, "SPECIALIST": 2, "TRUSTED": 3}

    def rank(index: int) -> tuple[int, int, int, int, int, int]:
        row = rows[index]
        return (
            source_rank[row["source_class"]],
            relevance_rank[row["company_relevance"]],
            int(row["title_direct_company"]),
            len(row["known_event_types"]) + int(row["open_event_flag"]),
            min(len(row["content"]), 20000),
            -date.fromisoformat(row["date"]).toordinal(),
        )

    return max(member_indexes, key=rank)


def score_and_decide(row: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    score_components: dict[str, int] = {}
    score_components["company_relevance"] = int(row["company_relevance_points"])
    if row["known_event_types"]:
        score_components["known_event"] = 3
    if row["open_event_flag"]:
        score_components["open_event"] = 2
    if row["numeric_change_signal"]:
        score_components["numeric_change"] = 1
    if row["source_class"] == "TRUSTED":
        score_components["trusted_source"] = 2
    elif row["source_class"] == "SPECIALIST":
        score_components["specialist_source"] = 1
    elif row["source_class"] == "LOW_INDEPENDENCE":
        score_components["low_independence_source"] = -1
    if int(row["duplicate_cluster_source_count"]) >= 2:
        score_components["multi_source_duplicate_cluster"] = 1

    penalties = {
        "HOW_TO": -4,
        "DEAL_OR_DISCOUNT": -4,
        "PRODUCT_REVIEW": -4,
        "LISTICLE": -4,
        "STOCK_COMMENTARY": -2,
        "INSTITUTIONAL_HOLDINGS": -6,
        "BUYING_GUIDE_OR_EXPLAINER": -4,
        "NEWS_ROUNDUP": -3,
        "HISTORICAL_RETROSPECTIVE": -4,
        "INCIDENTAL_NVIDIA_REFERENCE": -10,
        "PRODUCT_COMPARISON_ONLY": -5,
        "PRESS_RELEASE_REPRINT": -1,
        "RUMOR": -1,
    }
    for noise_type in row["noise_types"]:
        score_components[f"noise:{noise_type}"] = penalties[noise_type]

    score = sum(score_components.values())
    rules = config["decision"]
    reasons: list[str] = []

    has_title_anchor = bool(row["title_direct_company"] or row["title_product"])

    if "INCIDENTAL_NVIDIA_REFERENCE" in row["noise_types"]:
        status = "REJECT"
        reasons.append("INCIDENTAL_NVIDIA_REFERENCE")
    elif not row["meaningful_edge_candidate"]:
        status = "REJECT"
        reasons.append("NO_MEANINGFUL_EVENT_OR_OPEN_EVENT_EDGE")
    elif row["company_relevance"] in {"NONE", "WEAK"} and score < int(
        rules["reject_weak_relevance_below"]
    ):
        status = "REJECT"
        reasons.append("WEAK_NVIDIA_RELATION")
    elif HARD_NOISE.intersection(row["noise_types"]) and score < int(
        rules["hard_noise_override_score"]
    ):
        status = "REJECT"
        reasons.append("HARD_NOISE")
    elif not has_title_anchor:
        if row["source_class"] == "TRUSTED" and score >= int(
            rules["auto_keep_min_score"]
        ):
            status = "REVIEW"
            reasons.append("TRUSTED_SOURCE_BUT_NO_TITLE_ANCHOR")
        else:
            status = "REJECT"
            reasons.append("NO_NVIDIA_OR_PRODUCT_ANCHOR_IN_TITLE")
    elif row["source_class"] == "LOW_INDEPENDENCE":
        status = "REVIEW"
        reasons.append("LOW_INDEPENDENCE_SOURCE_REQUIRES_REVIEW")
    elif row["assertion_status"] == "RUMOR" and row["source_class"] != "TRUSTED":
        status = "REVIEW"
        reasons.append("NON_TRUSTED_RUMOR_REQUIRES_REVIEW")
    elif score >= int(rules["auto_keep_min_score"]):
        status = "AUTO_KEEP"
        reasons.append("HIGH_CONFIDENCE_MEANINGFUL_EDGE")
    elif score >= int(rules["review_min_score"]):
        status = "REVIEW"
        reasons.append("BORDERLINE_LOCAL_EVIDENCE")
    else:
        status = "REJECT"
        reasons.append("LOW_LOCAL_FILTER_SCORE")

    if row["open_event_flag"]:
        reasons.append("OPEN_EVENT_SAFETY_CHANNEL")
    if row["known_event_types"]:
        reasons.append("KNOWN_EVENT_SIGNAL")
    if row["assertion_status"] == "RUMOR":
        reasons.append("RUMOR_NOT_CONFIRMED_FACT")

    row.update(
        {
            "local_filter_score": score,
            "score_components": score_components,
            "selection_status": status,
            "selection_reasons": reasons,
        }
    )
    return row


def csv_safe(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, set)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, bool):
        return int(value)
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(
    path: Path, rows: list[dict[str, Any]], fields: list[str] | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_safe(row.get(field, "")) for field in fields})


def compact_candidate_row(row: dict[str, Any]) -> dict[str, Any]:
    fields = [
        "raw_news_id",
        "date",
        "temporal_role",
        "title",
        "source",
        "source_domain",
        "source_quality_tier",
        "source_class",
        "relation",
        "company_relevance",
        "known_event_types",
        "open_event_flag",
        "numeric_change_signal",
        "noise_types",
        "assertion_status",
        "duplicate_cluster_id",
        "duplicate_cluster_size",
        "duplicate_cluster_source_count",
        "duplicate_of_raw_news_id",
        "is_cluster_representative",
        "meaningful_edge_candidate",
        "local_filter_score",
        "score_components",
        "selection_status",
        "selection_reasons",
        "open_event_evidence",
        "canonical_url",
    ]
    return {field: row.get(field) for field in fields}


def build_formal_node(
    row: dict[str, Any], config: dict[str, Any], input_path: Path
) -> dict[str, Any]:
    node_id = "NEWS:NVDA:" + row["date"].replace("-", "") + ":" + stable_hash(
        row["raw_news_id"], length=12
    )
    return {
        "node_id": node_id,
        "layer": "DOCUMENT",
        "node_type": "NewsDocument",
        "company_id": config["company"]["company_node_id"],
        "quarter_id": config["graph"]["quarter_id"],
        "title": row["title"],
        "description": row["description"],
        "content": row["content"],
        "publication_date": row["date"],
        "publication_datetime": row.get("datetime") or row["date"],
        "source": row.get("source", ""),
        "source_domain": row["source_domain"],
        "source_class": row["source_class"],
        "url": row.get("canonical_url") or row.get("url", ""),
        "temporal_role": row["temporal_role"],
        "available_time": row.get("datetime") or row["date"],
        "graph_as_of": config["graph"]["graph_as_of"],
        "company_relevance": row["company_relevance"],
        "candidate_route": (
            "KNOWN_AND_OPEN"
            if row["known_event_types"] and row["open_event_flag"]
            else "KNOWN_EVENT"
            if row["known_event_types"]
            else "OPEN_EVENT"
        ),
        "candidate_event_types": row["known_event_types"],
        "open_event_flag": row["open_event_flag"],
        "assertion_status": row["assertion_status"],
        "local_filter_score": row["local_filter_score"],
        "duplicate_cluster_id": row["duplicate_cluster_id"],
        "evidence_text": (
            row["open_event_evidence"]
            or next(iter(row["known_event_evidence"].values()), row["title"])
        ),
        "raw_news_id": row["raw_news_id"],
        "raw_input_path": str(input_path),
        "original_row_number": row["original_row_number"],
        "text_sha256": row["text_sha256"],
        "selection_status": "AUTO_KEEP",
        "selection_reason": row["selection_reasons"],
        "review_status": "AUTO_ACCEPTED_PENDING_AUDIT",
    }


def build_candidate_edges(
    node: dict[str, Any], row: dict[str, Any], config: dict[str, Any]
) -> list[dict[str, Any]]:
    edges: list[dict[str, Any]] = []

    def add_edge(relation: str, target: str, evidence: str) -> None:
        edge_id = "EDGECAND:" + stable_hash(node["node_id"], relation, target, length=20)
        edges.append(
            {
                "edge_candidate_id": edge_id,
                "source_node_id": node["node_id"],
                "relation": relation,
                "target_candidate_id": target,
                "quarter_id": config["graph"]["quarter_id"],
                "evidence_text": evidence,
                "assertion_status": row["assertion_status"],
                "local_filter_score": row["local_filter_score"],
                "status": "LOCAL_CANDIDATE_NOT_YET_CANONICAL_EDGE",
            }
        )

    add_edge("ABOUT_COMPANY", config["company"]["company_node_id"], row["title"])
    for event_type in row["known_event_types"]:
        add_edge(
            "REPORTS_EVENT_CANDIDATE",
            f"EVENT_TYPE:{event_type}",
            row["known_event_evidence"].get(event_type, row["title"]),
        )
    if row["open_event_flag"]:
        add_edge(
            "REPORTS_OPEN_EVENT_CANDIDATE",
            "OPEN_EVENT_CANDIDATE:" + stable_hash(node["node_id"], length=16),
            row["open_event_evidence"],
        )
    return edges


def run_filter(input_path: Path, output_root: Path, config_path: Path) -> dict[str, Any]:
    started_at = utc_now()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not input_path.exists():
        raise FileNotFoundError(f"Input news file not found: {input_path}")

    directories = {
        "scope": output_root / "01_时间窗口内新闻",
        "normalized": output_root / "02_标准化新闻",
        "clusters": output_root / "03_新闻去重",
        "candidates": output_root / "04_候选筛选",
        "review": output_root / "05_人工复核",
        "formal": output_root / "06_AUTO_KEEP候选新闻",
        "audit": output_root / "07_审计报告",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    input_count = 0
    invalid_json = 0
    with gzip.open(input_path, "rt", encoding="utf-8") as stream:
        for row_number, line in enumerate(stream, start=1):
            input_count += 1
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                invalid_json += 1
                continue
            normalized = normalize_article(raw, row_number, config)
            if normalized is not None:
                rows.append(analyze_article(normalized))
            if row_number % 5000 == 0:
                print(f"Read {row_number:,} input rows; scoped {len(rows):,}", flush=True)

    write_jsonl(directories["scope"] / "time_scoped_news.jsonl", rows)
    write_jsonl(directories["normalized"] / "news_normalized.jsonl", rows)

    clusters, warnings = build_duplicate_clusters(rows, config)
    cluster_assignments: list[dict[str, Any]] = []
    for member_indexes in clusters:
        representative = representative_index(member_indexes, rows)
        member_ids = sorted(rows[index]["raw_news_id"] for index in member_indexes)
        cluster_id = "NEWSCLUSTER:" + stable_hash(*member_ids, length=20)
        source_count = len({rows[index]["source_domain"] for index in member_indexes})
        for index in member_indexes:
            row = rows[index]
            row.update(
                {
                    "duplicate_cluster_id": cluster_id,
                    "duplicate_cluster_size": len(member_indexes),
                    "duplicate_cluster_source_count": source_count,
                    "is_cluster_representative": index == representative,
                    "duplicate_of_raw_news_id": (
                        "" if index == representative else rows[representative]["raw_news_id"]
                    ),
                }
            )
            cluster_assignments.append(
                {
                    "duplicate_cluster_id": cluster_id,
                    "raw_news_id": row["raw_news_id"],
                    "is_representative": index == representative,
                    "representative_raw_news_id": rows[representative]["raw_news_id"],
                    "cluster_size": len(member_indexes),
                    "cluster_source_count": source_count,
                    "date": row["date"],
                    "title": row["title"],
                    "source": row.get("source", ""),
                }
            )

    for row in rows:
        if not row["is_cluster_representative"]:
            row.update(
                {
                    "local_filter_score": "",
                    "score_components": {},
                    "selection_status": "DUPLICATE",
                    "selection_reasons": ["NON_REPRESENTATIVE_NEAR_DUPLICATE"],
                }
            )
        else:
            score_and_decide(row, config)

    write_csv(directories["clusters"] / "cluster_assignments.csv", cluster_assignments)
    write_jsonl(
        directories["clusters"] / "duplicate_members.jsonl",
        (row for row in rows if row["selection_status"] == "DUPLICATE"),
    )

    candidate_rows = [compact_candidate_row(row) for row in rows]
    write_csv(directories["candidates"] / "news_candidates.csv", candidate_rows)
    write_jsonl(directories["candidates"] / "news_candidates.jsonl", rows)

    review_rows = [
        compact_candidate_row(row)
        | {"human_decision": "", "reviewer": "", "review_notes": ""}
        for row in rows
        if row["selection_status"] == "REVIEW"
    ]
    write_csv(directories["review"] / "review_queue.csv", review_rows)

    formal_rows = [row for row in rows if row["selection_status"] == "AUTO_KEEP"]
    formal_nodes = [build_formal_node(row, config, input_path) for row in formal_rows]
    node_by_raw_id = {node["raw_news_id"]: node for node in formal_nodes}
    candidate_edges = [
        edge
        for row in formal_rows
        for edge in build_candidate_edges(node_by_raw_id[row["raw_news_id"]], row, config)
    ]

    write_jsonl(directories["formal"] / "news_nodes.jsonl", formal_nodes)
    formal_csv_fields = [
        "node_id",
        "layer",
        "node_type",
        "company_id",
        "quarter_id",
        "title",
        "publication_date",
        "publication_datetime",
        "source",
        "source_domain",
        "source_class",
        "url",
        "temporal_role",
        "available_time",
        "graph_as_of",
        "company_relevance",
        "candidate_route",
        "candidate_event_types",
        "open_event_flag",
        "assertion_status",
        "local_filter_score",
        "duplicate_cluster_id",
        "evidence_text",
        "raw_news_id",
        "original_row_number",
        "text_sha256",
        "selection_status",
        "selection_reason",
        "review_status",
    ]
    write_csv(
        directories["formal"] / "news_nodes.csv", formal_nodes, formal_csv_fields
    )
    write_csv(
        directories["formal"] / "news_candidate_edges.csv", candidate_edges
    )

    disposition_fields = [
        "raw_news_id",
        "date",
        "temporal_role",
        "title",
        "source",
        "source_class",
        "company_relevance",
        "known_event_types",
        "open_event_flag",
        "noise_types",
        "duplicate_cluster_id",
        "duplicate_of_raw_news_id",
        "local_filter_score",
        "selection_status",
        "selection_reasons",
        "canonical_url",
    ]
    disposition_rows = [
        {field: row.get(field) for field in disposition_fields} for row in rows
    ]
    write_csv(
        directories["audit"] / "news_disposition.csv",
        disposition_rows,
        disposition_fields,
    )

    randomizer = random.Random(int(config["decision"]["random_seed"]))
    keep_pool = [row for row in rows if row["selection_status"] == "AUTO_KEEP"]
    reject_pool = [row for row in rows if row["selection_status"] == "REJECT"]
    audit_rows = (
        randomizer.sample(
            keep_pool, min(len(keep_pool), int(config["decision"]["audit_keep_sample"]))
        )
        + randomizer.sample(
            reject_pool,
            min(len(reject_pool), int(config["decision"]["audit_reject_sample"])),
        )
        + [row for row in rows if row["selection_status"] == "REVIEW"]
    )
    audit_export = [
        compact_candidate_row(row)
        | {
            "audit_correct": "",
            "human_decision": "",
            "reviewer": "",
            "review_notes": "",
        }
        for row in audit_rows
    ]
    write_csv(directories["review"] / "audit_sample.csv", audit_export)

    status_counts = Counter(row["selection_status"] for row in rows)
    role_counts = Counter(row["temporal_role"] for row in rows)
    event_counts = Counter(
        event_type for row in formal_rows for event_type in row["known_event_types"]
    )
    noise_counts = Counter(
        noise_type for row in rows for noise_type in row["noise_types"]
    )
    invariant_total = sum(status_counts.values())
    invariant_ok = invariant_total == len(rows)
    if not invariant_ok:
        warnings.append(
            f"Disposition invariant failed: {invariant_total} statuses for {len(rows)} rows."
        )
    if any(row["date"] > config["graph"]["graph_as_of"] for row in formal_rows):
        warnings.append("At least one formal node is later than graph_as_of.")

    summary = {
        "schema_version": "1.0.0",
        "started_at_utc": started_at,
        "completed_at_utc": utc_now(),
        "input": {
            "path": str(input_path),
            "sha256": sha256_file(input_path),
            "rows": input_count,
            "invalid_json_rows": invalid_json,
        },
        "config": {
            "path": str(config_path),
            "sha256": sha256_file(config_path),
            "quarter_id": config["graph"]["quarter_id"],
            "period_start": config["graph"]["period_start"],
            "period_end": config["graph"]["period_end"],
            "disclosure_start": config["graph"]["disclosure_start"],
            "graph_as_of": config["graph"]["graph_as_of"],
        },
        "counts": {
            "scoped_rows": len(rows),
            "temporal_roles": dict(sorted(role_counts.items())),
            "selection_status": dict(sorted(status_counts.items())),
            "duplicate_clusters": len(clusters),
            "formal_news_nodes": len(formal_nodes),
            "candidate_edges": len(candidate_edges),
            "review_queue": len(review_rows),
            "audit_sample": len(audit_export),
        },
        "formal_event_type_counts": dict(sorted(event_counts.items())),
        "all_noise_type_counts": dict(sorted(noise_counts.items())),
        "quality_checks": {
            "all_scoped_rows_have_one_disposition": invariant_ok,
            "no_formal_node_after_graph_as_of": not any(
                row["date"] > config["graph"]["graph_as_of"] for row in formal_rows
            ),
            "formal_nodes_have_meaningful_edge_candidate": all(
                row["meaningful_edge_candidate"] for row in formal_rows
            ),
            "formal_node_ids_unique": len({node["node_id"] for node in formal_nodes})
            == len(formal_nodes),
        },
        "warnings": warnings,
        "interpretation": {
            "AUTO_KEEP": "Formal local-filter NewsDocument node, pending sample audit.",
            "REVIEW": "Borderline candidate; not part of the formal graph yet.",
            "REJECT": "Not selected for the formal graph; retained in the audit ledger.",
            "DUPLICATE": "Near-duplicate non-representative; retained outside the formal graph.",
            "candidate_edges": "These are local relation candidates, not canonical KG edges.",
        },
    }
    summary_path = directories["audit"] / "filter_summary.json"
    write_json(summary_path, summary)

    report_lines = [
        f"# {config['graph']['quarter_id']} 本地新闻筛选报告",
        "",
        f"- 输入新闻：{input_count:,}",
        f"- 季度及披露窗口内：{len(rows):,}",
        f"- 正式新闻节点（AUTO_KEEP）：{len(formal_nodes):,}",
        f"- 待复核（REVIEW）：{status_counts.get('REVIEW', 0):,}",
        f"- 排除（REJECT）：{status_counts.get('REJECT', 0):,}",
        f"- 近重复非代表记录（DUPLICATE）：{status_counts.get('DUPLICATE', 0):,}",
        f"- 候选关系：{len(candidate_edges):,}",
        "",
        "## 重要说明",
        "",
        "- AUTO_KEEP 是本地规则接受的正式文档层节点，但仍标记为待抽样审计。",
        "- REVIEW 不进入正式图谱，需在 review_queue.csv 中复核后再决定。",
        "- OPEN_EVENT_CANDIDATE 用于保护预定义事件清单之外的重要新闻。",
        "- news_candidate_edges.csv 中的边尚不是规范知识图谱边。",
        "- 原始压缩新闻文件没有被修改。",
        "",
        "## 质量检查",
        "",
    ]
    for name, passed in summary["quality_checks"].items():
        report_lines.append(f"- {'PASS' if passed else 'FAIL'}：{name}")
    if warnings:
        report_lines.extend(["", "## 警告", ""])
        report_lines.extend(f"- {warning}" for warning in warnings)
    (directories["audit"] / "筛选报告.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Locally filter one NVIDIA fiscal quarter's news into formal NewsDocument nodes, "
            "review candidates, rejects, duplicate clusters, and an audit ledger."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        summary = run_filter(args.input, args.output_root, args.config)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary["counts"], ensure_ascii=False, indent=2))
    print(f"Summary: {args.output_root / '07_审计报告' / 'filter_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

