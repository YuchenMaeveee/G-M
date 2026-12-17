"""Build evidence-grounded NVIDIA FY2025 Q1 and Q4 attribute layers.

The builder extracts objective values from the SEC filing and earnings-call
transcript with exact character offsets.  News never creates formal numeric
attributes.  For Q4, the 10-K supplies full-year values while the earnings call
supplies quarter-only values and FY2026 Q1 guidance.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


COMPANY_ID = "COMPANY:NVDA"
COMPANY_NAME = "NVIDIA Corporation"

NODE_FIELDS = ["attribute_id","layer","node_type","company_id","quarter_id","metric_id","metric_name","metric_category","financial_concept_id","scope_key","scope_type","scope_name","linked_scope_entity_id","value_numeric","value_low","value_high","value_text","unit","currency","sign_convention","period_key","period_type","period_start","period_end","as_of_date","fiscal_year","fiscal_quarter","comparison_role","scenario","accounting_basis","available_time_first","primary_source_document_id","primary_source_unit_id","source_document_count","evidence_count","supporting_document_ids_json","calculation_expression","status","confidence","dataset_version"]
EDGE_FIELDS = ["edge_id","source_id","target_id","relation_type","primary_evidence_id","supporting_evidence_ids_json","confidence","status","dataset_version"]
EVID_FIELDS = ["evidence_id","attribute_id","evidence_role","source_document_id","source_document_type","source_unit_id","evidence_text","unit_char_start","unit_char_end","document_char_start","document_char_end","available_time","reported_value_text","extraction_method","provenance_locator","source_content_sha256","dataset_version"]
METRIC_FIELDS = ["metric_id","metric_name","category","canonical_unit","financial_concept_id","description","sign_convention","source_priority","included_reason","dataset_version"]

CONCEPT = {
    "revenue": "FIN:REVENUE", "net_income": "FIN:NET_INCOME", "eps": "FIN:EPS",
    "gross_margin": "FIN:GROSS_MARGIN", "operating_income": "FIN:OPERATING_INCOME",
    "opex": "FIN:OPERATING_EXPENSES", "rnd": "FIN:R_AND_D", "inventory": "FIN:INVENTORY",
    "ocf": "FIN:CASH_FLOW_OPERATIONS", "capex": "FIN:CAPEX", "repurchase": "FIN:SHARE_REPURCHASE",
    "dividend": "FIN:DIVIDEND",
}


@dataclass(frozen=True)
class Period:
    key: str
    kind: str
    start: str = ""
    end: str = ""
    asof: str = ""
    fy: str = ""
    fq: str = ""
    role: str = "CURRENT"


def sid(prefix: str, *parts: object, length: int = 20) -> str:
    raw = "|".join(str(part) for part in parts)
    return f"{prefix}:{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:length]}"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def number(raw: str) -> float:
    value = raw.strip().replace("$", "").replace(",", "").replace("%", "")
    if value in {"—", "-", ""}:
        return 0.0
    negative = value.startswith("(") and value.endswith(")")
    value = value.strip("()")
    result = float(value)
    return -result if negative else result


def display(value: float | None) -> str:
    if value is None:
        return ""
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


SPECS = {
    "Q1": {
        "version": "nvidia_fy2025_q1_attribute_layer_v1.0",
        "quarter_id": "NVIDIA_FY2025_Q1",
        "sec_id": "DOC:NVDA:FY2025Q1:10Q",
        "ecc_id": "DOC:NVDA:FY2025Q1:ECC",
        "graph_as_of": "2024-05-29T23:59:59Z",
        "periods": {
            "CUR": Period("FY2025_Q1", "DURATION", "2024-01-29", "2024-04-28", fy="2025", fq="Q1"),
            "PRI": Period("FY2024_Q1_COMPARATIVE", "DURATION", "2023-01-30", "2023-04-30", fy="2024", fq="Q1", role="COMPARATIVE"),
            "BS_CUR": Period("2024-04-28_INSTANT", "INSTANT", asof="2024-04-28", fy="2025", fq="Q1"),
            "BS_PRI": Period("2024-01-28_COMPARATIVE_INSTANT", "INSTANT", asof="2024-01-28", fy="2024", fq="FY_END", role="COMPARATIVE"),
            "GUIDE": Period("FY2025_Q2_GUIDANCE", "GUIDANCE", "2024-04-29", "2024-07-28", fy="2025", fq="Q2", role="FORWARD_LOOKING"),
        },
    },
    "Q4": {
        "version": "nvidia_fy2025_q4_attribute_layer_v1.0",
        "quarter_id": "NVIDIA_FY2025_Q4",
        "sec_id": "DOC:NVDA:FY2025Q4:10K",
        "ecc_id": "DOC:NVDA:FY2025Q4:ECC",
        "graph_as_of": "2025-02-27T03:59:10Z",
        "periods": {
            "Q_CUR": Period("FY2025_Q4", "DURATION", "2024-10-28", "2025-01-26", fy="2025", fq="Q4"),
            "FY_CUR": Period("FY2025", "DURATION", "2024-01-29", "2025-01-26", fy="2025", fq="FY"),
            "FY_PRI": Period("FY2024_COMPARATIVE", "DURATION", "2023-01-30", "2024-01-28", fy="2024", fq="FY", role="COMPARATIVE"),
            "FY_PRI2": Period("FY2023_COMPARATIVE", "DURATION", "2022-01-31", "2023-01-29", fy="2023", fq="FY", role="COMPARATIVE"),
            "BS_CUR": Period("2025-01-26_INSTANT", "INSTANT", asof="2025-01-26", fy="2025", fq="FY_END"),
            "BS_PRI": Period("2024-01-28_COMPARATIVE_INSTANT", "INSTANT", asof="2024-01-28", fy="2024", fq="FY_END", role="COMPARATIVE"),
            "GUIDE": Period("FY2026_Q1_GUIDANCE", "GUIDANCE", "2025-01-27", "2025-04-27", fy="2026", fq="Q1", role="FORWARD_LOOKING"),
        },
    },
}


class Builder:
    def __init__(self, root: Path, quarter: str):
        self.root = root
        self.quarter = quarter
        self.spec = SPECS[quarter]
        self.version = self.spec["version"]
        self.periods: dict[str, Period] = self.spec["periods"]
        self.docs = {row["node_id"]: row for row in read_jsonl(root / "04_统一文档层" / "document_nodes.jsonl")}
        self.units = {row["unit_id"]: row for row in read_jsonl(root / "04_统一文档层" / "extraction_units.jsonl")}
        with (root / "05_知识图谱层" / "entity_nodes.csv").open(encoding="utf-8-sig", newline="") as handle:
            self.entity_ids = {row["entity_id"] for row in csv.DictReader(handle)}
        self.claims: list[dict[str, Any]] = []
        self.metrics: dict[str, dict[str, Any]] = {}

    def claim(self, unit_id: str, pattern: str, metric_code: str, metric_name: str,
              category: str, canonical_unit: str, period_key: str,
              value: float | None = None, low: float | None = None, high: float | None = None,
              value_text: str = "", reported: str = "", scope: str = COMPANY_ID,
              scope_type: str = "COMPANY", scope_name: str = COMPANY_NAME,
              concept: str = "", scenario: str = "ACTUAL",
              sign: str = "AS_REPORTED", accounting: str = "US_GAAP",
              confidence: float = 0.99) -> None:
        unit = self.units.get(unit_id)
        if unit is None:
            raise KeyError(f"Missing extraction unit: {unit_id}")
        match = re.search(pattern, unit["content"], re.I | re.M)
        if match is None:
            raise ValueError(f"Pattern not found in {unit_id}: {pattern}")
        evidence_text = match.group(0)
        reported_text = reported or evidence_text
        metric_id = "METRIC:" + metric_code
        self.metrics.setdefault(metric_id, {
            "metric_id": metric_id, "metric_name": metric_name, "category": category,
            "canonical_unit": canonical_unit, "financial_concept_id": concept,
            "description": metric_name, "sign_convention": sign,
            "source_priority": "SEC_FILING > EARNINGS_CALL > NEWS_EXCLUDED",
            "included_reason": "Objective reported value or explicit management guidance",
            "dataset_version": self.version,
        })
        self.claims.append({
            "metric_id": metric_id, "metric_name": metric_name, "metric_category": category,
            "unit": canonical_unit, "period_key": period_key, "value": value, "low": low,
            "high": high, "value_text": value_text, "reported": reported_text,
            "scope": scope, "scope_type": scope_type, "scope_name": scope_name,
            "concept": concept, "scenario": scenario, "sign": sign, "accounting": accounting,
            "confidence": confidence, "source_unit_id": unit_id, "match_start": match.start(),
            "match_end": match.end(), "evidence_text": evidence_text,
        })

    def table_line(self, unit_id: str, pattern: str, metric_code: str, metric_name: str,
                   category: str, canonical_unit: str, period_keys: list[str],
                   scope: str = COMPANY_ID, scope_type: str = "COMPANY",
                   scope_name: str = COMPANY_NAME, concept: str = "",
                   sign: str = "AS_REPORTED") -> None:
        unit = self.units[unit_id]
        match = re.search(pattern, unit["content"], re.I | re.M)
        if match is None:
            raise ValueError(f"Table pattern not found in {unit_id}: {pattern}")
        if len(match.groups()) < len(period_keys):
            raise ValueError(f"Not enough numeric captures for {metric_code}: {match.groups()}")
        for index, period_key in enumerate(period_keys, start=1):
            raw = match.group(index)
            val = number(raw)
            if sign == "OUTFLOW_POSITIVE_MAGNITUDE":
                val = abs(val)
            self.claim(unit_id, re.escape(match.group(0)), metric_code, metric_name, category,
                       canonical_unit, period_key, value=val, reported=raw, scope=scope,
                       scope_type=scope_type, scope_name=scope_name, concept=concept, sign=sign)

    def build_q1_claims(self) -> None:
        cur_pri = ["CUR", "PRI"]
        p3 = "UNIT:NVDA:FY2025Q1:10Q:P003:C001"
        income = [
            (r"^Revenue \$ ([\d,]+) \$ ([\d,]+)$", "TOTAL_REVENUE", "Total revenue", "income_statement", "USD_MILLIONS", CONCEPT["revenue"]),
            (r"^Cost of revenue ([\d,]+) ([\d,]+)$", "COST_OF_REVENUE", "Cost of revenue", "income_statement", "USD_MILLIONS", ""),
            (r"^Gross pro.t ([\d,]+) ([\d,]+)$", "GROSS_PROFIT", "Gross profit", "income_statement", "USD_MILLIONS", CONCEPT["gross_margin"]),
            (r"^Research and development ([\d,]+) ([\d,]+)$", "R_AND_D_EXPENSE", "Research and development expense", "income_statement", "USD_MILLIONS", CONCEPT["rnd"]),
            (r"^Sales, general and administrative ([\d,]+) ([\d,]+)$", "SGA_EXPENSE", "Sales, general and administrative expense", "income_statement", "USD_MILLIONS", CONCEPT["opex"]),
            (r"^Total operating expenses ([\d,]+) ([\d,]+)$", "TOTAL_OPERATING_EXPENSES", "Total operating expenses", "income_statement", "USD_MILLIONS", CONCEPT["opex"]),
            (r"^Operating income ([\d,]+) ([\d,]+)$", "OPERATING_INCOME", "Operating income", "income_statement", "USD_MILLIONS", CONCEPT["operating_income"]),
            (r"^Income before income tax ([\d,]+) ([\d,]+)$", "PRETAX_INCOME", "Income before income tax", "income_statement", "USD_MILLIONS", ""),
            (r"^Income tax expense ([\d,]+) ([\d,]+)$", "INCOME_TAX_EXPENSE", "Income tax expense", "income_statement", "USD_MILLIONS", ""),
            (r"^Net income \$ ([\d,]+) \$ ([\d,]+)$", "NET_INCOME", "Net income", "income_statement", "USD_MILLIONS", CONCEPT["net_income"]),
            (r"^Basic \$ ([\d.]+) \$ ([\d.]+)$", "BASIC_EPS", "Basic earnings per share", "income_statement", "USD_PER_SHARE", CONCEPT["eps"]),
            (r"^Diluted \$ ([\d.]+) \$ ([\d.]+)$", "DILUTED_EPS", "Diluted earnings per share", "income_statement", "USD_PER_SHARE", CONCEPT["eps"]),
        ]
        for row in income:
            self.table_line(p3, *row[:5], cur_pri, concept=row[5])

        p5 = "UNIT:NVDA:FY2025Q1:10Q:P005:C001"
        balance = [
            (r"^Cash and cash equivalents \$ ([\d,]+) \$ ([\d,]+)$", "CASH_AND_CASH_EQUIVALENTS", "Cash and cash equivalents", "balance_sheet", ""),
            (r"^Marketable securities ([\d,]+) ([\d,]+)$", "MARKETABLE_SECURITIES", "Marketable securities", "balance_sheet", ""),
            (r"^Accounts receivable, net ([\d,]+) ([\d,]+)$", "ACCOUNTS_RECEIVABLE_NET", "Accounts receivable, net", "balance_sheet", ""),
            (r"^Inventories ([\d,]+) ([\d,]+)$", "INVENTORIES", "Inventories", "balance_sheet", CONCEPT["inventory"]),
            (r"^Total current assets ([\d,]+) ([\d,]+)$", "TOTAL_CURRENT_ASSETS", "Total current assets", "balance_sheet", ""),
            (r"^Property and equipment, net ([\d,]+) ([\d,]+)$", "PROPERTY_EQUIPMENT_NET", "Property and equipment, net", "balance_sheet", CONCEPT["capex"]),
            (r"^Total assets \$ ([\d,]+) \$ ([\d,]+)$", "TOTAL_ASSETS", "Total assets", "balance_sheet", ""),
            (r"^Accounts payable \$ ([\d,]+) \$ ([\d,]+)$", "ACCOUNTS_PAYABLE", "Accounts payable", "balance_sheet", ""),
            (r"^Total current liabilities ([\d,]+) ([\d,]+)$", "TOTAL_CURRENT_LIABILITIES", "Total current liabilities", "balance_sheet", ""),
            (r"^Long-term debt ([\d,]+) ([\d,]+)$", "LONG_TERM_DEBT", "Long-term debt", "balance_sheet", ""),
            (r"^Total liabilities ([\d,]+) ([\d,]+)$", "TOTAL_LIABILITIES", "Total liabilities", "balance_sheet", ""),
            (r"^Total shareholders' equity ([\d,]+) ([\d,]+)$", "TOTAL_SHAREHOLDERS_EQUITY", "Total shareholders' equity", "balance_sheet", ""),
        ]
        for pat, code, name, cat, concept in balance:
            self.table_line(p5, pat, code, name, cat, "USD_MILLIONS", ["BS_CUR", "BS_PRI"], concept=concept)

        p7 = "UNIT:NVDA:FY2025Q1:10Q:P007:C001"
        cash = [
            (r"^Stock-based compensation expense ([\d,]+) ([\d,]+)$", "STOCK_BASED_COMPENSATION", "Stock-based compensation expense", "cash_flow", "AS_REPORTED", ""),
            (r"^Net cash provided by operating activities ([\d,]+) ([\d,]+)$", "NET_CASH_FROM_OPERATIONS", "Net cash provided by operating activities", "cash_flow", "AS_REPORTED", CONCEPT["ocf"]),
            (r"^Purchases related to property and equipment and intangible assets (\([\d,]+\)) (\([\d,]+\))$", "CAPEX_CASH_PAYMENTS", "Purchases of property, equipment and intangible assets", "cash_flow", "OUTFLOW_POSITIVE_MAGNITUDE", CONCEPT["capex"]),
            (r"^Payments related to repurchases of common stock (\([\d,]+\)) (—)$", "COMMON_STOCK_REPURCHASED", "Payments for common stock repurchases", "capital_return", "OUTFLOW_POSITIVE_MAGNITUDE", CONCEPT["repurchase"]),
            (r"^Dividends paid (\([\d,]+\)) (\([\d,]+\))$", "DIVIDENDS_PAID", "Dividends paid", "capital_return", "OUTFLOW_POSITIVE_MAGNITUDE", CONCEPT["dividend"]),
            (r"^Cash and cash equivalents at end of period \$ ([\d,]+) \$ ([\d,]+)$", "ENDING_CASH", "Cash and cash equivalents at end of period", "cash_flow", "AS_REPORTED", ""),
        ]
        for pat, code, name, cat, sign, concept in cash:
            self.table_line(p7, pat, code, name, cat, "USD_MILLIONS", cur_pri, concept=concept, sign=sign)

        p37 = "UNIT:NVDA:FY2025Q1:10Q:P037:C001"
        for pat, code, name, scope, scope_name in [
            (r"Compute & Networking \$ ([\d,]+) \$ ([\d,]+) \$ [\d,]+ 408 %", "SEGMENT_REVENUE_COMPUTE_NETWORKING", "Compute & Networking revenue", "SEGMENT:COMPUTE_NETWORKING", "Compute & Networking"),
            (r"Graphics ([\d,]+) ([\d,]+) [\d,]+ 23 %", "SEGMENT_REVENUE_GRAPHICS", "Graphics revenue", "SEGMENT:GRAPHICS", "Graphics"),
        ]:
            self.table_line(p37, pat, code, name, "segment_revenue", "USD_MILLIONS", cur_pri, scope=scope, scope_type="BUSINESS_SEGMENT", scope_name=scope_name, concept=CONCEPT["revenue"])
        p39 = "UNIT:NVDA:FY2025Q1:10Q:P039:C001"
        for pat, code, name, scope, scope_name in [
            (r"Compute & Networking \$ ([\d,]+) \$ ([\d,]+) \$ [\d,]+ 689 %", "SEGMENT_OPERATING_INCOME_COMPUTE_NETWORKING", "Compute & Networking operating income", "SEGMENT:COMPUTE_NETWORKING", "Compute & Networking"),
            (r"Graphics ([\d,]+) ([\d,]+) [\d,]+ 19 %", "SEGMENT_OPERATING_INCOME_GRAPHICS", "Graphics operating income", "SEGMENT:GRAPHICS", "Graphics"),
        ]:
            self.table_line(p39, pat, code, name, "segment_operating_income", "USD_MILLIONS", cur_pri, scope=scope, scope_type="BUSINESS_SEGMENT", scope_name=scope_name, concept=CONCEPT["operating_income"])

        self.claim("UNIT:NVDA:FY2025Q1:10Q:P035:C002", r"Data Center revenue for the (?:first|ﬁrst) quarter of (?:fiscal|ﬁscal) year 2025 was \$22\.6 billion", "DATA_CENTER_REVENUE", "Data Center revenue", "market_platform_revenue", "USD_MILLIONS", "CUR", value=22600, reported="$22.6 billion", scope="SEGMENT:DATA_CENTER", scope_type="BUSINESS_SEGMENT", scope_name="Data Center", concept=CONCEPT["revenue"])
        self.claim("UNIT:NVDA:FY2025Q1:10Q:P037:C001", r"Gaming revenue for the (?:first|ﬁrst) quarter of (?:fiscal|ﬁscal) year 2025 was \$2\.6 billion", "GAMING_REVENUE", "Gaming revenue", "market_platform_revenue", "USD_MILLIONS", "CUR", value=2600, reported="$2.6 billion", scope="SEGMENT:GAMING", scope_type="BUSINESS_SEGMENT", scope_name="Gaming", concept=CONCEPT["revenue"])
        self.claim("UNIT:NVDA:FY2025Q1:10Q:P037:C001", r"Professional Visualization revenue for the (?:first|ﬁrst) quarter of (?:fiscal|ﬁscal) year 2025 was \$427 million", "PRO_VIS_REVENUE", "Professional Visualization revenue", "market_platform_revenue", "USD_MILLIONS", "CUR", value=427, reported="$427 million", scope="SEGMENT:PRO_VIS", scope_type="BUSINESS_SEGMENT", scope_name="Professional Visualization", concept=CONCEPT["revenue"])
        self.claim("UNIT:NVDA:FY2025Q1:10Q:P037:C001", r"Automotive revenue for the (?:first|ﬁrst) quarter of (?:fiscal|ﬁscal) year 2025 was \$329 million", "AUTOMOTIVE_REVENUE", "Automotive revenue", "market_platform_revenue", "USD_MILLIONS", "CUR", value=329, reported="$329 million", scope="SEGMENT:AUTOMOTIVE", scope_type="BUSINESS_SEGMENT", scope_name="Automotive", concept=CONCEPT["revenue"])

        # Earnings call corroboration and guidance.
        self.claim("UNIT:NVDA:FY2025Q1:ECC:P0774:C001", r"Revenue of \$26 billion", "TOTAL_REVENUE", "Total revenue", "income_statement", "USD_MILLIONS", "CUR", value=26000, reported="$26 billion", concept=CONCEPT["revenue"], confidence=0.96)
        self.claim("UNIT:NVDA:FY2025Q1:ECC:P0774:C007", r"GAAP gross margin expanded sequentially to 78\.4%", "GAAP_GROSS_MARGIN_PERCENT", "GAAP gross margin", "income_statement", "PERCENT", "CUR", value=78.4, reported="78.4%", concept=CONCEPT["gross_margin"], accounting="GAAP")
        self.claim("UNIT:NVDA:FY2025Q1:ECC:P0774:C007", r"returned \$7\.8 billion to shareholders", "TOTAL_CAPITAL_RETURNED", "Capital returned to shareholders", "capital_return", "USD_MILLIONS", "CUR", value=7800, reported="$7.8 billion", concept=CONCEPT["repurchase"])
        self.claim("UNIT:NVDA:FY2025Q1:ECC:P0774:C007", r"Total revenue is expected to be \$28 billion, plus or minus 2%", "TOTAL_REVENUE_GUIDANCE", "Q2 total revenue guidance", "management_guidance", "USD_MILLIONS", "GUIDE", value=28000, low=27440, high=28560, reported="$28 billion, plus or minus 2%", concept=CONCEPT["revenue"], scenario="MANAGEMENT_GUIDANCE", confidence=0.98)
        self.claim("UNIT:NVDA:FY2025Q1:ECC:P0774:C008", r"GAAP and non-GAAP gross margins are expected to be 74\.8% and 75\.5%, respectively, plus or minus 50 basis points", "GAAP_GROSS_MARGIN_GUIDANCE", "Q2 GAAP gross-margin guidance", "management_guidance", "PERCENT", "GUIDE", value=74.8, low=74.3, high=75.3, reported="74.8%, plus or minus 50 basis points", concept=CONCEPT["gross_margin"], scenario="MANAGEMENT_GUIDANCE", accounting="GAAP", confidence=0.98)
        self.claim("UNIT:NVDA:FY2025Q1:ECC:P0774:C008", r"GAAP and non-GAAP operating expenses are expected to be approximately \$4 billion and \$2\.8 billion, respectively", "GAAP_OPERATING_EXPENSE_GUIDANCE", "Q2 GAAP operating-expense guidance", "management_guidance", "USD_MILLIONS", "GUIDE", value=4000, reported="$4 billion", concept=CONCEPT["opex"], scenario="MANAGEMENT_GUIDANCE", accounting="GAAP", confidence=0.98)
        self.claim("UNIT:NVDA:FY2025Q1:ECC:P0774:C008", r"GAAP and non-GAAP tax rates are expected to be 17%, plus or minus 1%", "EFFECTIVE_TAX_RATE_GUIDANCE", "Q2 effective tax-rate guidance", "management_guidance", "PERCENT", "GUIDE", value=17, low=16, high=18, reported="17%, plus or minus 1%", scenario="MANAGEMENT_GUIDANCE", confidence=0.98)

    def build_q4_claims(self) -> None:
        fy = ["FY_CUR", "FY_PRI", "FY_PRI2"]
        p85 = "UNIT:NVDA:FY2025Q4:10K:P085:C001"
        income = [
            (r"^Revenue \$ ([\d,]+) \$ ([\d,]+) \$ ([\d,]+)$", "TOTAL_REVENUE", "Total revenue", "income_statement", "USD_MILLIONS", CONCEPT["revenue"]),
            (r"^Cost of revenue ([\d,]+) ([\d,]+) ([\d,]+)$", "COST_OF_REVENUE", "Cost of revenue", "income_statement", "USD_MILLIONS", ""),
            (r"^Gross pro.t ([\d,]+) ([\d,]+) ([\d,]+)$", "GROSS_PROFIT", "Gross profit", "income_statement", "USD_MILLIONS", CONCEPT["gross_margin"]),
            (r"^Research and development ([\d,]+) ([\d,]+) ([\d,]+)$", "R_AND_D_EXPENSE", "Research and development expense", "income_statement", "USD_MILLIONS", CONCEPT["rnd"]),
            (r"^Sales, general and administrative ([\d,]+) ([\d,]+) ([\d,]+)$", "SGA_EXPENSE", "Sales, general and administrative expense", "income_statement", "USD_MILLIONS", CONCEPT["opex"]),
            (r"^Total operating expenses ([\d,]+) ([\d,]+) ([\d,]+)$", "TOTAL_OPERATING_EXPENSES", "Total operating expenses", "income_statement", "USD_MILLIONS", CONCEPT["opex"]),
            (r"^Operating income ([\d,]+) ([\d,]+) ([\d,]+)$", "OPERATING_INCOME", "Operating income", "income_statement", "USD_MILLIONS", CONCEPT["operating_income"]),
            (r"^Income before income tax ([\d,]+) ([\d,]+) ([\d,]+)$", "PRETAX_INCOME", "Income before income tax", "income_statement", "USD_MILLIONS", ""),
            (r"^Income tax expense \(bene.t\) ([\d,]+) ([\d,]+) (\([\d,]+\))$", "INCOME_TAX_EXPENSE", "Income tax expense", "income_statement", "USD_MILLIONS", ""),
            (r"^Net income \$ ([\d,]+) \$ ([\d,]+) \$ ([\d,]+)$", "NET_INCOME", "Net income", "income_statement", "USD_MILLIONS", CONCEPT["net_income"]),
            (r"^Basic \$ ([\d.]+) \$ ([\d.]+) \$ ([\d.]+)$", "BASIC_EPS", "Basic earnings per share", "income_statement", "USD_PER_SHARE", CONCEPT["eps"]),
            (r"^Diluted \$ ([\d.]+) \$ ([\d.]+) \$ ([\d.]+)$", "DILUTED_EPS", "Diluted earnings per share", "income_statement", "USD_PER_SHARE", CONCEPT["eps"]),
        ]
        for row in income:
            self.table_line(p85, *row[:5], fy, concept=row[5])

        p87 = "UNIT:NVDA:FY2025Q4:10K:P087:C001"
        balance = [
            (r"^Cash and cash equivalents \$ ([\d,]+) \$ ([\d,]+)$", "CASH_AND_CASH_EQUIVALENTS", "Cash and cash equivalents", ""),
            (r"^Marketable securities ([\d,]+) ([\d,]+)$", "MARKETABLE_SECURITIES", "Marketable securities", ""),
            (r"^Accounts receivable, net ([\d,]+) ([\d,]+)$", "ACCOUNTS_RECEIVABLE_NET", "Accounts receivable, net", ""),
            (r"^Inventories ([\d,]+) ([\d,]+)$", "INVENTORIES", "Inventories", CONCEPT["inventory"]),
            (r"^Total current assets ([\d,]+) ([\d,]+)$", "TOTAL_CURRENT_ASSETS", "Total current assets", ""),
            (r"^Property and equipment, net ([\d,]+) ([\d,]+)$", "PROPERTY_EQUIPMENT_NET", "Property and equipment, net", CONCEPT["capex"]),
            (r"^Total assets \$ ([\d,]+) \$ ([\d,]+)$", "TOTAL_ASSETS", "Total assets", ""),
            (r"^Accounts payable \$ ([\d,]+) \$ ([\d,]+)$", "ACCOUNTS_PAYABLE", "Accounts payable", ""),
            (r"^Total current liabilities ([\d,]+) ([\d,]+)$", "TOTAL_CURRENT_LIABILITIES", "Total current liabilities", ""),
            (r"^Long-term debt ([\d,]+) ([\d,]+)$", "LONG_TERM_DEBT", "Long-term debt", ""),
            (r"^Total liabilities ([\d,]+) ([\d,]+)$", "TOTAL_LIABILITIES", "Total liabilities", ""),
        ]
        for pat, code, name, concept in balance:
            self.table_line(p87, pat, code, name, "balance_sheet", "USD_MILLIONS", ["BS_CUR", "BS_PRI"], concept=concept)

        p89 = "UNIT:NVDA:FY2025Q4:10K:P089:C001"
        cash = [
            (r"^Stock-based compensation expense ([\d,]+) ([\d,]+) ([\d,]+)$", "STOCK_BASED_COMPENSATION", "Stock-based compensation expense", "AS_REPORTED", ""),
            (r"^Net cash provided by operating activities ([\d,]+) ([\d,]+) ([\d,]+)$", "NET_CASH_FROM_OPERATIONS", "Net cash provided by operating activities", "AS_REPORTED", CONCEPT["ocf"]),
            (r"^Purchases related to property and equipment and intangible assets (\([\d,]+\)) (\([\d,]+\)) (\([\d,]+\))$", "CAPEX_CASH_PAYMENTS", "Purchases of property, equipment and intangible assets", "OUTFLOW_POSITIVE_MAGNITUDE", CONCEPT["capex"]),
            (r"^Payments related to repurchases of common stock (\([\d,]+\)) (\([\d,]+\)) (\([\d,]+\))$", "COMMON_STOCK_REPURCHASED", "Payments for common stock repurchases", "OUTFLOW_POSITIVE_MAGNITUDE", CONCEPT["repurchase"]),
            (r"^Dividends paid (\([\d,]+\)) (\([\d,]+\)) (\([\d,]+\))$", "DIVIDENDS_PAID", "Dividends paid", "OUTFLOW_POSITIVE_MAGNITUDE", CONCEPT["dividend"]),
            (r"^Cash and cash equivalents at end of period \$ ([\d,]+) \$ ([\d,]+) \$ ([\d,]+)$", "ENDING_CASH", "Cash and cash equivalents at end of period", "AS_REPORTED", ""),
        ]
        for pat, code, name, sign, concept in cash:
            self.table_line(p89, pat, code, name, "cash_flow", "USD_MILLIONS", fy, concept=concept, sign=sign)

        p72 = "UNIT:NVDA:FY2025Q4:10K:P072:C001"
        for pat, code, name, cat, scope, scope_name, concept in [
            (r"Compute & Networking \$ ([\d,]+) \$ ([\d,]+) \$ [\d,]+ 145 %", "SEGMENT_REVENUE_COMPUTE_NETWORKING", "Compute & Networking revenue", "segment_revenue", "SEGMENT:COMPUTE_NETWORKING", "Compute & Networking", CONCEPT["revenue"]),
            (r"Graphics ([\d,]+) ([\d,]+) [\d,]+ 6 %", "SEGMENT_REVENUE_GRAPHICS", "Graphics revenue", "segment_revenue", "SEGMENT:GRAPHICS", "Graphics", CONCEPT["revenue"]),
            (r"Compute & Networking \$ ([\d,]+) \$ ([\d,]+) \$ [\d,]+ 159 %", "SEGMENT_OPERATING_INCOME_COMPUTE_NETWORKING", "Compute & Networking operating income", "segment_operating_income", "SEGMENT:COMPUTE_NETWORKING", "Compute & Networking", CONCEPT["operating_income"]),
            (r"Graphics ([\d,]+) ([\d,]+) \(761\) \(13\)%", "SEGMENT_OPERATING_INCOME_GRAPHICS", "Graphics operating income", "segment_operating_income", "SEGMENT:GRAPHICS", "Graphics", CONCEPT["operating_income"]),
        ]:
            self.table_line(p72, pat, code, name, cat, "USD_MILLIONS", ["FY_CUR", "FY_PRI"], scope=scope, scope_type="BUSINESS_SEGMENT", scope_name=scope_name, concept=concept)

        # Q4-only actuals and next-quarter guidance from the earnings call.
        self.claim("UNIT:NVDA:FY2025Q4:ECC:P0907:C001", r"Revenue of \$39\.3 billion", "TOTAL_REVENUE", "Total revenue", "income_statement", "USD_MILLIONS", "Q_CUR", value=39300, reported="$39.3 billion", concept=CONCEPT["revenue"])
        self.claim("UNIT:NVDA:FY2025Q4:ECC:P0907:C001", r"Data Center revenue of \$35\.6 billion", "DATA_CENTER_REVENUE", "Data Center revenue", "market_platform_revenue", "USD_MILLIONS", "Q_CUR", value=35600, reported="$35.6 billion", scope="SEGMENT:DATA_CENTER", scope_type="BUSINESS_SEGMENT", scope_name="Data Center", concept=CONCEPT["revenue"])
        self.claim("UNIT:NVDA:FY2025Q4:ECC:P0907:C001", r"delivered \$11 billion of Blackwell revenue", "BLACKWELL_REVENUE", "Blackwell revenue", "product_revenue", "USD_MILLIONS", "Q_CUR", value=11000, reported="$11 billion", scope="PRODUCT:BLACKWELL", scope_type="PRODUCT", scope_name="Blackwell", concept=CONCEPT["revenue"])
        self.claim("UNIT:NVDA:FY2025Q4:ECC:P0907:C005", r"Gaming revenue of \$2\.5 billion", "GAMING_REVENUE", "Gaming revenue", "market_platform_revenue", "USD_MILLIONS", "Q_CUR", value=2500, reported="$2.5 billion", scope="SEGMENT:GAMING", scope_type="BUSINESS_SEGMENT", scope_name="Gaming", concept=CONCEPT["revenue"])
        self.claim("UNIT:NVDA:FY2025Q4:ECC:P0907:C005", r"Revenue of \$511 million", "PRO_VIS_REVENUE", "Professional Visualization revenue", "market_platform_revenue", "USD_MILLIONS", "Q_CUR", value=511, reported="$511 million", scope="SEGMENT:PRO_VIS", scope_type="BUSINESS_SEGMENT", scope_name="Professional Visualization", concept=CONCEPT["revenue"])
        self.claim("UNIT:NVDA:FY2025Q4:ECC:P0907:C005", r"Revenue was a record \$570 million", "AUTOMOTIVE_REVENUE", "Automotive revenue", "market_platform_revenue", "USD_MILLIONS", "Q_CUR", value=570, reported="$570 million", scope="SEGMENT:AUTOMOTIVE", scope_type="BUSINESS_SEGMENT", scope_name="Automotive", concept=CONCEPT["revenue"])
        self.claim("UNIT:NVDA:FY2025Q4:ECC:P0907:C006", r"GAAP gross margin was 73%", "GAAP_GROSS_MARGIN_PERCENT", "GAAP gross margin", "income_statement", "PERCENT", "Q_CUR", value=73, reported="73%", concept=CONCEPT["gross_margin"], accounting="GAAP")
        self.claim("UNIT:NVDA:FY2025Q4:ECC:P0907:C006", r"returned \$8\.1 billion to shareholders", "TOTAL_CAPITAL_RETURNED", "Capital returned to shareholders", "capital_return", "USD_MILLIONS", "Q_CUR", value=8100, reported="$8.1 billion", concept=CONCEPT["repurchase"])
        self.claim("UNIT:NVDA:FY2025Q4:ECC:P0907:C006", r"Total revenue is expected to be \$43 billion, plus or minus 2%", "TOTAL_REVENUE_GUIDANCE", "FY2026 Q1 total revenue guidance", "management_guidance", "USD_MILLIONS", "GUIDE", value=43000, low=42140, high=43860, reported="$43 billion, plus or minus 2%", concept=CONCEPT["revenue"], scenario="MANAGEMENT_GUIDANCE", confidence=0.98)
        self.claim("UNIT:NVDA:FY2025Q4:ECC:P0907:C007", r"GAAP and non-GAAP gross margins are expected to be 70\.6% and 71%, respectively, plus or minus 50 basis points", "GAAP_GROSS_MARGIN_GUIDANCE", "FY2026 Q1 GAAP gross-margin guidance", "management_guidance", "PERCENT", "GUIDE", value=70.6, low=70.1, high=71.1, reported="70.6%, plus or minus 50 basis points", concept=CONCEPT["gross_margin"], scenario="MANAGEMENT_GUIDANCE", accounting="GAAP", confidence=0.98)
        self.claim("UNIT:NVDA:FY2025Q4:ECC:P0907:C007", r"GAAP and non-GAAP operating expenses are expected to be approximately \$5\.2 billion and \$3\.6 billion, respectively", "GAAP_OPERATING_EXPENSE_GUIDANCE", "FY2026 Q1 GAAP operating-expense guidance", "management_guidance", "USD_MILLIONS", "GUIDE", value=5200, reported="$5.2 billion", concept=CONCEPT["opex"], scenario="MANAGEMENT_GUIDANCE", accounting="GAAP", confidence=0.98)
        self.claim("UNIT:NVDA:FY2025Q4:ECC:P0907:C007", r"GAAP and non-GAAP tax rates are expected to be 17%, plus or minus 1%", "EFFECTIVE_TAX_RATE_GUIDANCE", "FY2026 Q1 effective tax-rate guidance", "management_guidance", "PERCENT", "GUIDE", value=17, low=16, high=18, reported="17%, plus or minus 1%", scenario="MANAGEMENT_GUIDANCE", confidence=0.98)

    def run(self) -> dict[str, Any]:
        if self.quarter == "Q1":
            self.build_q1_claims()
        else:
            self.build_q4_claims()

        groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for claim in self.claims:
            groups[(claim["metric_id"], claim["scope"], claim["period_key"], claim["scenario"])].append(claim)

        nodes: list[dict[str, Any]] = []
        evidence: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []
        reconciliations: list[dict[str, Any]] = []

        for key, claims in sorted(groups.items()):
            claims.sort(key=lambda row: (0 if self.units[row["source_unit_id"]]["document_type"].startswith("SEC_") else 1, row["source_unit_id"]))
            primary = claims[0]
            period = self.periods[primary["period_key"]]
            attr_id = sid("ATTR", self.spec["quarter_id"], *key)
            evidence_ids: list[str] = []
            source_docs: set[str] = set()
            for index, claim in enumerate(claims):
                unit = self.units[claim["source_unit_id"]]
                doc = self.docs[unit["source_document_id"]]
                evid_id = sid("ATTR_EVIDENCE", attr_id, claim["source_unit_id"], claim["match_start"], claim["match_end"])
                evidence_ids.append(evid_id)
                source_docs.add(doc["node_id"])
                evidence.append({
                    "evidence_id": evid_id, "attribute_id": attr_id,
                    "evidence_role": "PRIMARY" if index == 0 else "CORROBORATING",
                    "source_document_id": doc["node_id"], "source_document_type": doc["document_type"],
                    "source_unit_id": unit["unit_id"], "evidence_text": claim["evidence_text"],
                    "unit_char_start": claim["match_start"], "unit_char_end": claim["match_end"],
                    "document_char_start": int(unit["document_char_start"]) + claim["match_start"],
                    "document_char_end": int(unit["document_char_start"]) + claim["match_end"],
                    "available_time": doc["available_time"], "reported_value_text": claim["reported"],
                    "extraction_method": "DETERMINISTIC_EVIDENCE_EXTRACTION",
                    "provenance_locator": unit["provenance_locator"],
                    "source_content_sha256": unit["content_sha256"], "dataset_version": self.version,
                })
            primary_unit = self.units[primary["source_unit_id"]]
            primary_doc = self.docs[primary_unit["source_document_id"]]
            nodes.append({
                "attribute_id": attr_id, "layer": "ATTRIBUTE", "node_type": "AttributeObservation",
                "company_id": COMPANY_ID, "quarter_id": self.spec["quarter_id"],
                "metric_id": primary["metric_id"], "metric_name": primary["metric_name"],
                "metric_category": primary["metric_category"], "financial_concept_id": primary["concept"],
                "scope_key": primary["scope"], "scope_type": primary["scope_type"], "scope_name": primary["scope_name"],
                "linked_scope_entity_id": primary["scope"] if primary["scope"] in self.entity_ids else "",
                "value_numeric": display(primary["value"]), "value_low": display(primary["low"]),
                "value_high": display(primary["high"]), "value_text": primary["value_text"],
                "unit": primary["unit"], "currency": "USD" if primary["unit"].startswith("USD") else "",
                "sign_convention": primary["sign"], "period_key": period.key, "period_type": period.kind,
                "period_start": period.start, "period_end": period.end, "as_of_date": period.asof,
                "fiscal_year": period.fy, "fiscal_quarter": period.fq, "comparison_role": period.role,
                "scenario": primary["scenario"], "accounting_basis": primary["accounting"],
                "available_time_first": min(str(self.docs[self.units[row["source_unit_id"]]["source_document_id"]]["available_time"]) for row in claims),
                "primary_source_document_id": primary_doc["node_id"], "primary_source_unit_id": primary_unit["unit_id"],
                "source_document_count": len(source_docs), "evidence_count": len(evidence_ids),
                "supporting_document_ids_json": json.dumps(sorted(source_docs), ensure_ascii=False),
                "calculation_expression": "", "status": "SOURCE_VERIFIED", "confidence": f"{primary['confidence']:.2f}",
                "dataset_version": self.version,
            })
            primary_evid = evidence_ids[0]
            relations = {(COMPANY_ID, attr_id, "HAS_ATTRIBUTE")}
            for doc_id in source_docs:
                relations.add((doc_id, attr_id, "EVIDENCES_ATTRIBUTE"))
            if primary["scope"] != COMPANY_ID and primary["scope"] in self.entity_ids:
                relations.add((primary["scope"], attr_id, "HAS_ATTRIBUTE"))
            if primary["concept"] and primary["concept"] in self.entity_ids:
                relations.add((attr_id, primary["concept"], "OBSERVES_FINANCIAL_CONCEPT"))
            for source, target, relation in sorted(relations):
                edges.append({
                    "edge_id": sid("ATTR_EDGE", source, target, relation), "source_id": source,
                    "target_id": target, "relation_type": relation, "primary_evidence_id": primary_evid,
                    "supporting_evidence_ids_json": json.dumps(evidence_ids, ensure_ascii=False),
                    "confidence": f"{primary['confidence']:.2f}", "status": "VERIFIED", "dataset_version": self.version,
                })
            if len(claims) > 1 and all(row["value"] is not None for row in claims):
                for other in claims[1:]:
                    diff = abs(float(primary["value"]) - float(other["value"]))
                    reconciliations.append({
                        "reconciliation_id": sid("RECON", attr_id, other["source_unit_id"]),
                        "attribute_id": attr_id, "metric_id": primary["metric_id"], "scope_key": primary["scope"],
                        "period_key": period.key, "primary_document_id": primary_doc["node_id"],
                        "primary_value": display(primary["value"]),
                        "secondary_document_id": self.units[other["source_unit_id"]]["source_document_id"],
                        "secondary_value": display(other["value"]), "unit": primary["unit"],
                        "absolute_difference": display(diff), "allowed_tolerance": "600" if primary["unit"] == "USD_MILLIONS" else "0.2",
                        "verdict": "MATCH" if diff <= (600 if primary["unit"] == "USD_MILLIONS" else 0.2) else "MISMATCH",
                        "note": "SEC precise value retained; earnings-call rounded value is corroborating evidence.",
                        "dataset_version": self.version,
                    })

        nodes.sort(key=lambda row: row["attribute_id"])
        evidence.sort(key=lambda row: row["evidence_id"])
        edges.sort(key=lambda row: row["edge_id"])
        valid_ids = set(self.entity_ids) | set(self.docs) | {row["attribute_id"] for row in nodes}
        checks = {
            "attributes_nonempty_and_unique": bool(nodes) and len({row["attribute_id"] for row in nodes}) == len(nodes),
            "all_attributes_have_evidence": {row["attribute_id"] for row in nodes} == {row["attribute_id"] for row in evidence},
            "all_evidence_offsets_exact": all(self.units[row["source_unit_id"]]["content"][int(row["unit_char_start"]):int(row["unit_char_end"])] == row["evidence_text"] for row in evidence),
            "all_attributes_have_company_edge": {row["attribute_id"] for row in nodes} == {row["target_id"] for row in edges if row["source_id"] == COMPANY_ID and row["relation_type"] == "HAS_ATTRIBUTE"},
            "no_news_formal_attributes": not any(row["source_document_type"] == "NEWS" for row in evidence),
            "no_orphan_edges": all(row["source_id"] in valid_ids and row["target_id"] in valid_ids for row in edges),
            "no_future_evidence": all(str(row["available_time"])[:19].replace(" ", "T") <= self.spec["graph_as_of"][:19] for row in evidence),
            "chunks_not_promoted_to_nodes": all(row["node_type"] == "AttributeObservation" for row in nodes),
        }
        report = {
            "dataset_version": self.version, "verification_status": "VERIFIED" if all(checks.values()) else "FAILED",
            "checks": checks,
            "counts": {"attribute_nodes": len(nodes), "attribute_edges": len(edges), "evidence_spans": len(evidence),
                       "metric_definitions": len(self.metrics), "reconciliations": len(reconciliations),
                       "news_sourced_formal_attributes": 0,
                       "by_category": dict(Counter(row["metric_category"] for row in nodes)),
                       "by_scenario": dict(Counter(row["scenario"] for row in nodes))},
            "notes": ["SEC filing is canonical for precise historical values.", "Earnings-call values provide quarter-only Q4 values, corroboration and management guidance.", "News does not create formal numeric attributes.", "Extraction units are processing artifacts, not graph nodes."],
        }
        if report["verification_status"] != "VERIFIED":
            raise RuntimeError(json.dumps(report, ensure_ascii=False, indent=2))

        out = self.root / "06_属性层"
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "attribute_nodes.csv", nodes, NODE_FIELDS)
        write_csv(out / "attribute_edges.csv", edges, EDGE_FIELDS)
        write_csv(out / "attribute_evidence_spans.csv", evidence, EVID_FIELDS)
        write_jsonl(out / "attribute_assertions.jsonl", [{"attribute_id": row["attribute_id"], "metric_id": row["metric_id"], "period_key": row["period_key"], "scope_key": row["scope_key"], "value_numeric": row["value_numeric"], "value_low": row["value_low"], "value_high": row["value_high"], "value_text": row["value_text"], "status": row["status"], "dataset_version": self.version} for row in nodes])
        write_csv(out / "metric_dictionary.csv", sorted(self.metrics.values(), key=lambda row: row["metric_id"]), METRIC_FIELDS)
        recon_fields = ["reconciliation_id","attribute_id","metric_id","scope_key","period_key","primary_document_id","primary_value","secondary_document_id","secondary_value","unit","absolute_difference","allowed_tolerance","verdict","note","dataset_version"]
        write_csv(out / "reconciliation_report.csv", reconciliations, recon_fields)
        write_json(out / "stage3_quality_report.json", report)
        sources = {"document_nodes": str(self.root / "04_统一文档层" / "document_nodes.jsonl"), "extraction_units": str(self.root / "04_统一文档层" / "extraction_units.jsonl"), "knowledge_entities": str(self.root / "05_知识图谱层" / "entity_nodes.csv")}
        write_json(out / "source_manifest.json", {"dataset_version": self.version, "generated_at_utc": datetime.now(timezone.utc).isoformat(), "sources": sources})
        (out / "README.md").write_text(
            f"# NVIDIA FY2025 {self.quarter} 属性层\n\n"
            f"本层包含 {len(nodes)} 个带期间、单位、具体数值和精确证据偏移的客观属性节点。"
            "SEC 文件是精确历史数值主来源，电话会提供交叉印证、Q4季度值和下一季度管理层指引；新闻不生成正式数值属性。\n",
            encoding="utf-8",
        )
        return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--quarter", choices=["Q1", "Q4"], required=True)
    args = parser.parse_args()
    print(json.dumps(Builder(args.project_root.resolve(), args.quarter).run(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
