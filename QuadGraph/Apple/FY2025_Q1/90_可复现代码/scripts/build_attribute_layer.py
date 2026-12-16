#!/usr/bin/env python3
"""Build an evidence-linked Apple financial attribute layer for FY2025 Q1 or Q4.

The builder uses exact SEC table rows for historical values and earnings-call
statements for rounded quarterly values and management guidance.  News is never
used as a formal numeric attribute source.  Text chunks remain processing
artifacts and are not promoted to graph nodes.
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
from typing import Any, Iterable


COMPANY_ID = "COMPANY:AAPL"
NUMBER_RE = re.compile(r"(?:\(\s*)?\$?\s*-?\d[\d,]*(?:\.\d+)?\s*%?\s*\)?")


@dataclass(frozen=True)
class Period:
    key: str
    period_type: str
    start: str = ""
    end: str = ""
    as_of: str = ""
    fiscal_year: str = ""
    fiscal_quarter: str = ""
    comparison_role: str = "CURRENT"


FIN = {
    "revenue": "FIN:REVENUE",
    "net_income": "FIN:NET_INCOME",
    "eps": "FIN:EPS",
    "gross_margin": "FIN:GROSS_MARGIN",
    "opex": "FIN:OPERATING_EXPENSES",
    "rd": "FIN:R_AND_D",
    "operating_income": "FIN:OPERATING_INCOME",
    "ocf": "FIN:CASH_FLOW_OPERATIONS",
    "capex": "FIN:CAPEX",
    "repurchase": "FIN:SHARE_REPURCHASE",
    "dividend": "FIN:DIVIDEND",
}


ATTR_FIELDS = [
    "attribute_id", "layer", "node_type", "company_id", "quarter_id", "metric_id",
    "metric_name", "metric_category", "financial_concept_id", "scope_key", "scope_type",
    "scope_name", "linked_scope_entity_id", "value_numeric", "value_low", "value_high",
    "value_text", "unit", "currency", "sign_convention", "period_key", "period_type",
    "period_start", "period_end", "as_of_date", "fiscal_year", "fiscal_quarter",
    "comparison_role", "scenario", "accounting_basis", "available_time_first",
    "primary_source_document_id", "primary_source_unit_id", "source_document_count",
    "evidence_count", "supporting_document_ids_json", "calculation_expression", "status",
    "confidence", "dataset_version",
]
EVIDENCE_FIELDS = [
    "evidence_id", "attribute_id", "evidence_role", "source_document_id",
    "source_document_type", "source_unit_id", "evidence_text", "unit_char_start",
    "unit_char_end", "document_char_start", "document_char_end", "available_time",
    "reported_value_text", "extraction_method", "provenance_locator",
    "source_content_sha256", "dataset_version",
]
EDGE_FIELDS = [
    "edge_id", "source_id", "target_id", "relation_type", "primary_evidence_id",
    "supporting_evidence_ids_json", "confidence", "status", "dataset_version",
]
METRIC_FIELDS = [
    "metric_id", "metric_name", "category", "canonical_unit", "financial_concept_id",
    "description", "sign_convention", "source_priority", "included_reason", "dataset_version",
]
RECON_FIELDS = [
    "reconciliation_id", "attribute_id", "metric_id", "scope_key", "period_key",
    "primary_document_id", "primary_value", "secondary_document_id", "secondary_value",
    "unit", "absolute_difference", "allowed_tolerance", "verdict", "note", "dataset_version",
]


def stable_id(prefix: str, *parts: Any, length: int = 20) -> str:
    payload = "\u241f".join(str(part) for part in parts)
    return f"{prefix}:{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:length]}"


def parse_number(token: str) -> float:
    raw = token.strip()
    negative = raw.startswith("(") and raw.endswith(")")
    raw = raw.replace("$", "").replace(",", "").replace("%", "").replace("(", "").replace(")", "").strip()
    value = float(raw)
    return -value if negative else value


def display_number(value: float | None) -> str:
    if value is None:
        return ""
    if float(value).is_integer():
        return str(int(value))
    return (f"{value:.6f}").rstrip("0").rstrip(".")


def iso_time(value: str) -> str:
    raw = (value or "").strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Builder:
    def __init__(self, root: Path, config: dict[str, Any]) -> None:
        self.root = root
        self.config = config
        self.version = config["dataset_version"]
        self.quarter_id = config["quarter_id"]
        self.docs = {row["node_id"]: row for row in read_jsonl(root / config["inputs"]["document_nodes"])}
        self.units = {row["unit_id"]: row for row in read_jsonl(root / config["inputs"]["extraction_units"])}
        self.entity_ids = {row["entity_id"] for row in read_csv(root / config["inputs"]["entity_nodes"])}
        self.assertions: list[dict[str, Any]] = []
        self.metrics: dict[str, dict[str, Any]] = {}
        if self.quarter_id == "APPLE_FY2025_Q1":
            self.periods = self.q1_periods()
        elif self.quarter_id == "APPLE_FY2025_Q4":
            self.periods = self.q4_periods()
        else:
            raise ValueError(f"Unsupported quarter: {self.quarter_id}")

    @staticmethod
    def q1_periods() -> dict[str, Period]:
        return {
            "CUR": Period("FY2025_Q1", "DURATION", "2024-09-29", "2024-12-28", fiscal_year="2025", fiscal_quarter="Q1"),
            "PRI": Period("FY2024_Q1_COMPARATIVE", "DURATION", "2023-10-01", "2023-12-30", fiscal_year="2024", fiscal_quarter="Q1", comparison_role="COMPARATIVE"),
            "BS_CUR": Period("2024-12-28_INSTANT", "INSTANT", as_of="2024-12-28", fiscal_year="2025", fiscal_quarter="Q1"),
            "BS_PRI": Period("2024-09-28_COMPARATIVE_INSTANT", "INSTANT", as_of="2024-09-28", fiscal_year="2024", fiscal_quarter="FY_END", comparison_role="COMPARATIVE"),
            "GUIDANCE": Period("FY2025_Q2_GUIDANCE", "GUIDANCE", "2024-12-29", "2025-03-29", fiscal_year="2025", fiscal_quarter="Q2", comparison_role="FORWARD_LOOKING"),
        }

    @staticmethod
    def q4_periods() -> dict[str, Period]:
        return {
            "Q_CUR": Period("FY2025_Q4", "DURATION", "2025-06-29", "2025-09-27", fiscal_year="2025", fiscal_quarter="Q4"),
            "FY_CUR": Period("FY2025", "DURATION", "2024-09-29", "2025-09-27", fiscal_year="2025", fiscal_quarter="FY"),
            "FY_PRI": Period("FY2024_COMPARATIVE", "DURATION", "2023-10-01", "2024-09-28", fiscal_year="2024", fiscal_quarter="FY", comparison_role="COMPARATIVE"),
            "FY_PRI2": Period("FY2023_COMPARATIVE", "DURATION", "2022-09-25", "2023-09-30", fiscal_year="2023", fiscal_quarter="FY", comparison_role="COMPARATIVE"),
            "BS_CUR": Period("2025-09-27_INSTANT", "INSTANT", as_of="2025-09-27", fiscal_year="2025", fiscal_quarter="Q4"),
            "BS_PRI": Period("2024-09-28_COMPARATIVE_INSTANT", "INSTANT", as_of="2024-09-28", fiscal_year="2024", fiscal_quarter="FY_END", comparison_role="COMPARATIVE"),
            "GUIDANCE": Period("FY2026_Q1_GUIDANCE", "GUIDANCE", "2025-09-28", "2025-12-27", fiscal_year="2026", fiscal_quarter="Q1", comparison_role="FORWARD_LOOKING"),
        }

    def register_metric(self, metric_id: str, name: str, category: str, unit: str, concept: str = "", sign: str = "AS_REPORTED") -> None:
        payload = {
            "metric_id": metric_id,
            "metric_name": name,
            "category": category,
            "canonical_unit": unit,
            "financial_concept_id": concept,
            "description": name,
            "sign_convention": sign,
            "source_priority": "SEC filing > EARNINGS_CALL > NEWS_EXCLUDED",
            "included_reason": "Objective numeric or explicitly qualitative management-guidance attribute",
            "dataset_version": self.version,
        }
        current = self.metrics.get(metric_id)
        if current and (current["canonical_unit"] != unit or current["financial_concept_id"] != concept):
            raise ValueError(f"Metric conflict: {metric_id}")
        self.metrics[metric_id] = payload

    def add_assertion(
        self,
        *,
        unit_id: str,
        start: int,
        end: int,
        metric_id: str,
        name: str,
        category: str,
        unit: str,
        period: Period,
        value: float | None = None,
        value_low: float | None = None,
        value_high: float | None = None,
        value_text: str = "",
        reported: str = "",
        scope_key: str = COMPANY_ID,
        scope_type: str = "COMPANY",
        scope_name: str = "Apple Inc.",
        linked_scope: str = COMPANY_ID,
        concept: str = "",
        scenario: str = "ACTUAL",
        accounting_basis: str = "US_GAAP",
        sign: str = "AS_REPORTED",
        method: str = "DETERMINISTIC_TABLE_ROW",
        calculation: str = "",
        priority: int | None = None,
    ) -> None:
        source_unit = self.units[unit_id]
        source_doc = self.docs[source_unit["source_document_id"]]
        evidence = source_unit["content"][start:end]
        self.register_metric(metric_id, name, category, unit, concept, sign)
        self.assertions.append(
            {
                "metric_id": metric_id,
                "metric_name": name,
                "category": category,
                "unit": unit,
                "period": period,
                "value": value,
                "value_low": value_low,
                "value_high": value_high,
                "value_text": value_text,
                "reported": reported or evidence,
                "scope_key": scope_key,
                "scope_type": scope_type,
                "scope_name": scope_name,
                "linked_scope": linked_scope,
                "concept": concept,
                "scenario": scenario,
                "accounting_basis": accounting_basis,
                "sign": sign,
                "source_unit_id": unit_id,
                "source_document_id": source_doc["node_id"],
                "source_document_type": source_doc["document_type"],
                "available_time": iso_time(source_doc["available_time"]),
                "evidence": evidence,
                "unit_start": start,
                "unit_end": end,
                "document_start": int(source_unit["document_char_start"]) + start,
                "document_end": int(source_unit["document_char_start"]) + end,
                "method": method,
                "provenance": source_unit["provenance_locator"],
                "source_sha256": source_unit["content_sha256"],
                "calculation": calculation,
                "priority": priority if priority is not None else (100 if source_doc["document_type"].startswith("SEC_") else 80),
            }
        )

    def add_table(
        self,
        unit_id: str,
        label: str,
        metric_id: str,
        name: str,
        category: str,
        unit: str,
        periods: list[Period],
        indices: list[int],
        *,
        occurrence: int = 0,
        scope_key: str = COMPANY_ID,
        scope_type: str = "COMPANY",
        scope_name: str = "Apple Inc.",
        linked_scope: str = COMPANY_ID,
        concept: str = "",
        transform: str = "NONE",
    ) -> None:
        content = self.units[unit_id]["content"]
        matches = []
        for match in re.finditer(rf"(?m)^{re.escape(label)}(?:\s+.*)?$", content):
            tokens = [item.group(0).strip() for item in NUMBER_RE.finditer(match.group(0)[len(label):])]
            if tokens and len(tokens) > max(indices):
                matches.append((match, tokens))
        if len(matches) <= occurrence:
            raise ValueError(f"Missing table row {label!r} occurrence {occurrence} in {unit_id}")
        match, tokens = matches[occurrence]
        for period, index in zip(periods, indices):
            raw = parse_number(tokens[index])
            sign = "AS_REPORTED"
            value = raw
            if transform == "THOUSANDS_TO_MILLIONS":
                value = raw / 1000.0
            elif transform == "OUTFLOW_TO_POSITIVE_MAGNITUDE":
                value = abs(raw)
                sign = "OUTFLOW_POSITIVE_MAGNITUDE"
            self.add_assertion(
                unit_id=unit_id, start=match.start(), end=match.end(), metric_id=metric_id,
                name=name, category=category, unit=unit, period=period, value=value,
                reported=tokens[index], scope_key=scope_key, scope_type=scope_type,
                scope_name=scope_name, linked_scope=linked_scope, concept=concept,
                sign=sign, method="DETERMINISTIC_TABLE_ROW",
            )

    def add_regex(
        self,
        unit_id: str,
        pattern: str,
        metric_id: str,
        name: str,
        category: str,
        unit: str,
        period: Period,
        *,
        value: float | None = None,
        value_low: float | None = None,
        value_high: float | None = None,
        value_text: str = "",
        reported: str = "",
        scope_key: str = COMPANY_ID,
        scope_type: str = "COMPANY",
        scope_name: str = "Apple Inc.",
        linked_scope: str = COMPANY_ID,
        concept: str = "",
        scenario: str = "ACTUAL",
        sign: str = "AS_REPORTED",
    ) -> None:
        content = self.units[unit_id]["content"]
        match = re.search(pattern, content, re.I | re.S)
        if not match:
            raise ValueError(f"Missing narrative pattern {pattern!r} in {unit_id}")
        self.add_assertion(
            unit_id=unit_id, start=match.start(), end=match.end(), metric_id=metric_id,
            name=name, category=category, unit=unit, period=period, value=value,
            value_low=value_low, value_high=value_high, value_text=value_text,
            reported=reported or match.group(0), scope_key=scope_key, scope_type=scope_type,
            scope_name=scope_name, linked_scope=linked_scope, concept=concept,
            scenario=scenario, accounting_basis="MANAGEMENT_REPORTED", sign=sign,
            method="DETERMINISTIC_NARRATIVE_PATTERN",
        )

    def operations_specs(self) -> list[tuple[str, int, str, str, str, str, str, str]]:
        return [
            ("Products", 0, "METRIC:NET_SALES_PRODUCTS", "Products net sales", "income_statement", "USD_MILLIONS", FIN["revenue"], "NONE"),
            ("Services", 0, "METRIC:NET_SALES_SERVICES", "Services net sales", "income_statement", "USD_MILLIONS", FIN["revenue"], "NONE"),
            ("Total net sales", 0, "METRIC:TOTAL_NET_SALES", "Total net sales", "income_statement", "USD_MILLIONS", FIN["revenue"], "NONE"),
            ("Products", 1, "METRIC:COST_OF_SALES_PRODUCTS", "Products cost of sales", "income_statement", "USD_MILLIONS", "", "NONE"),
            ("Services", 1, "METRIC:COST_OF_SALES_SERVICES", "Services cost of sales", "income_statement", "USD_MILLIONS", "", "NONE"),
            ("Total cost of sales", 0, "METRIC:TOTAL_COST_OF_SALES", "Total cost of sales", "income_statement", "USD_MILLIONS", "", "NONE"),
            ("Gross margin", 0, "METRIC:GROSS_MARGIN_DOLLARS", "Gross margin", "gross_margin", "USD_MILLIONS", FIN["gross_margin"], "NONE"),
            ("Research and development", 0, "METRIC:R_AND_D_EXPENSE", "Research and development expense", "income_statement", "USD_MILLIONS", FIN["rd"], "NONE"),
            ("Selling, general and administrative", 0, "METRIC:SG_AND_A_EXPENSE", "Selling, general and administrative expense", "income_statement", "USD_MILLIONS", FIN["opex"], "NONE"),
            ("Total operating expenses", 0, "METRIC:TOTAL_OPERATING_EXPENSES", "Total operating expenses", "income_statement", "USD_MILLIONS", FIN["opex"], "NONE"),
            ("Operating income", 0, "METRIC:OPERATING_INCOME", "Operating income", "income_statement", "USD_MILLIONS", FIN["operating_income"], "NONE"),
            ("Other income/(expense), net", 0, "METRIC:OTHER_INCOME_EXPENSE_NET", "Other income/(expense), net", "income_statement", "USD_MILLIONS", "", "NONE"),
            ("Income before provision for income taxes", 0, "METRIC:PRETAX_INCOME", "Income before provision for income taxes", "income_statement", "USD_MILLIONS", "", "NONE"),
            ("Provision for income taxes", 0, "METRIC:INCOME_TAX_PROVISION", "Provision for income taxes", "income_statement", "USD_MILLIONS", "", "NONE"),
            ("Net income", 0, "METRIC:NET_INCOME", "Net income", "income_statement", "USD_MILLIONS", FIN["net_income"], "NONE"),
            ("Basic", 0, "METRIC:BASIC_EPS", "Basic earnings per share", "income_statement", "USD_PER_SHARE", FIN["eps"], "NONE"),
            ("Diluted", 0, "METRIC:DILUTED_EPS", "Diluted earnings per share", "income_statement", "USD_PER_SHARE", FIN["eps"], "NONE"),
            ("Basic", 1, "METRIC:WEIGHTED_AVERAGE_SHARES_BASIC", "Weighted-average shares used for basic EPS", "company_scale", "SHARES_MILLIONS", "", "THOUSANDS_TO_MILLIONS"),
            ("Diluted", 1, "METRIC:WEIGHTED_AVERAGE_SHARES_DILUTED", "Weighted-average shares used for diluted EPS", "company_scale", "SHARES_MILLIONS", "", "THOUSANDS_TO_MILLIONS"),
        ]

    def add_common_sec_tables(self, operation_unit: str, operation_periods: list[Period], operation_indices: list[int], balance_unit: str, balance_periods: list[Period]) -> None:
        for label, occurrence, metric, name, category, unit, concept, transform in self.operations_specs():
            self.add_table(operation_unit, label, metric, name, category, unit, operation_periods, operation_indices, occurrence=occurrence, concept=concept, transform=transform)
        balance_specs = [
            ("Cash and cash equivalents", 0, "METRIC:CASH_AND_CASH_EQUIVALENTS", "Cash and cash equivalents"),
            ("Marketable securities", 0, "METRIC:CURRENT_MARKETABLE_SECURITIES", "Current marketable securities"),
            ("Accounts receivable, net", 0, "METRIC:ACCOUNTS_RECEIVABLE_NET", "Accounts receivable, net"),
            ("Vendor non-trade receivables", 0, "METRIC:VENDOR_NON_TRADE_RECEIVABLES", "Vendor non-trade receivables"),
            ("Inventories", 0, "METRIC:INVENTORIES", "Inventories"),
            ("Other current assets", 0, "METRIC:OTHER_CURRENT_ASSETS", "Other current assets"),
            ("Total current assets", 0, "METRIC:TOTAL_CURRENT_ASSETS", "Total current assets"),
            ("Marketable securities", 1, "METRIC:NONCURRENT_MARKETABLE_SECURITIES", "Non-current marketable securities"),
            ("Property, plant and equipment, net", 0, "METRIC:PP_AND_E_NET", "Property, plant and equipment, net"),
            ("Total non-current assets", 0, "METRIC:TOTAL_NONCURRENT_ASSETS", "Total non-current assets"),
            ("Total assets", 0, "METRIC:TOTAL_ASSETS", "Total assets"),
            ("Accounts payable", 0, "METRIC:ACCOUNTS_PAYABLE", "Accounts payable"),
            ("Deferred revenue", 0, "METRIC:DEFERRED_REVENUE", "Deferred revenue"),
            ("Commercial paper", 0, "METRIC:COMMERCIAL_PAPER", "Commercial paper"),
            ("Term debt", 0, "METRIC:CURRENT_TERM_DEBT", "Current term debt"),
            ("Total current liabilities", 0, "METRIC:TOTAL_CURRENT_LIABILITIES", "Total current liabilities"),
            ("Term debt", 1, "METRIC:NONCURRENT_TERM_DEBT", "Non-current term debt"),
            ("Total non-current liabilities", 0, "METRIC:TOTAL_NONCURRENT_LIABILITIES", "Total non-current liabilities"),
            ("Total liabilities", 0, "METRIC:TOTAL_LIABILITIES", "Total liabilities"),
            ("Total shareholders’ equity", 0, "METRIC:TOTAL_SHAREHOLDERS_EQUITY", "Total shareholders’ equity"),
        ]
        for label, occurrence, metric, name in balance_specs:
            self.add_table(balance_unit, label, metric, name, "balance_sheet", "USD_MILLIONS", balance_periods, list(range(len(balance_periods))), occurrence=occurrence)

    def add_equity_and_cash(self, equity_unit: str, cash_unit: str, periods: list[Period], indices: list[int]) -> None:
        equity = [
            ("Common stock repurchased", "METRIC:COMMON_STOCK_REPURCHASED", "Common stock repurchased", FIN["repurchase"], "USD_MILLIONS", "OUTFLOW_TO_POSITIVE_MAGNITUDE"),
            ("Dividends and dividend equivalents declared", "METRIC:DIVIDENDS_DECLARED", "Dividends and dividend equivalents declared", FIN["dividend"], "USD_MILLIONS", "OUTFLOW_TO_POSITIVE_MAGNITUDE"),
            ("Dividends and dividend equivalents declared per share or RSU", "METRIC:DIVIDEND_DECLARED_PER_SHARE", "Dividend declared per share or RSU", FIN["dividend"], "USD_PER_SHARE", "NONE"),
        ]
        for label, metric, name, concept, unit, transform in equity:
            self.add_table(equity_unit, label, metric, name, "capital_return", unit, periods, indices, concept=concept, transform=transform)
        cash = [
            ("Depreciation and amortization", "METRIC:DEPRECIATION_AND_AMORTIZATION", "Depreciation and amortization", "", "NONE"),
            ("Share-based compensation expense", "METRIC:SHARE_BASED_COMPENSATION", "Share-based compensation expense", "", "NONE"),
            ("Cash generated by operating activities", "METRIC:OPERATING_CASH_FLOW", "Cash generated by operating activities", FIN["ocf"], "NONE"),
            ("Payments for acquisition of property, plant and equipment", "METRIC:CAPEX_CASH_PAYMENTS", "Capital expenditure cash payments", FIN["capex"], "OUTFLOW_TO_POSITIVE_MAGNITUDE"),
            ("Cash generated by investing activities", "METRIC:INVESTING_CASH_FLOW", "Cash generated by investing activities", "", "NONE"),
            ("Payments for dividends and dividend equivalents", "METRIC:DIVIDEND_CASH_PAYMENTS", "Dividend cash payments", FIN["dividend"], "OUTFLOW_TO_POSITIVE_MAGNITUDE"),
            ("Repurchases of common stock", "METRIC:SHARE_REPURCHASE_CASH_PAYMENTS", "Share repurchase cash payments", FIN["repurchase"], "OUTFLOW_TO_POSITIVE_MAGNITUDE"),
            ("Cash used in financing activities", "METRIC:FINANCING_CASH_FLOW_USED", "Cash used in financing activities", "", "OUTFLOW_TO_POSITIVE_MAGNITUDE"),
            ("Cash, cash equivalents, and restricted cash and cash equivalents, ending balances", "METRIC:ENDING_CASH_AND_RESTRICTED_CASH", "Ending cash, cash equivalents and restricted cash", "", "NONE"),
            ("Cash paid for income taxes, net", "METRIC:CASH_TAXES_PAID", "Cash paid for income taxes, net", "", "NONE"),
        ]
        for label, metric, name, concept, transform in cash:
            self.add_table(cash_unit, label, metric, name, "cash_flow", "USD_MILLIONS", periods, indices, concept=concept, transform=transform)

    def add_product_table(self, unit_id: str, periods: list[Period], indices: list[int]) -> None:
        products = [
            ("iPhone", "PRODUCT:IPHONE", "iPhone"),
            ("Mac", "PRODUCT:MAC", "Mac"),
            ("iPad", "PRODUCT:IPAD", "iPad"),
            ("Wearables, Home and Accessories", "SEGMENT:WEARABLES_HOME_ACCESSORIES", "Wearables, Home and Accessories"),
            ("Services", "SEGMENT:SERVICES", "Services"),
        ]
        for label, scope, name in products:
            self.add_table(unit_id, label, "METRIC:PRODUCT_CATEGORY_NET_SALES", "Product-category net sales", "product_revenue", "USD_MILLIONS", periods, indices, scope_key=scope, scope_type="PRODUCT_OR_SEGMENT", scope_name=name, linked_scope=scope, concept=FIN["revenue"])

    def add_derived_liquidity(self, balance_unit: str, period: Period, cash: float, current_sec: float, noncurrent_sec: float, commercial: float, current_debt: float, noncurrent_debt: float) -> None:
        content = self.units[balance_unit]["content"]
        cash_total = cash + current_sec + noncurrent_sec
        debt_total = commercial + current_debt + noncurrent_debt
        values = [
            ("METRIC:CASH_AND_MARKETABLE_SECURITIES", "Cash and marketable securities", cash_total, f"{cash} + {current_sec} + {noncurrent_sec}"),
            ("METRIC:TOTAL_DEBT", "Total debt", debt_total, f"{commercial} + {current_debt} + {noncurrent_debt}"),
            ("METRIC:NET_CASH", "Net cash", cash_total - debt_total, f"{cash_total} - {debt_total}"),
        ]
        for metric, name, value, expression in values:
            self.add_assertion(unit_id=balance_unit, start=0, end=len(content), metric_id=metric, name=name, category="liquidity_and_debt", unit="USD_MILLIONS", period=period, value=value, reported=expression, method="DETERMINISTIC_DERIVED_FROM_SEC_COMPONENTS", calculation=expression, priority=95)

    def extract_q1(self) -> None:
        p = self.periods
        self.add_common_sec_tables("UNIT:AAPL:FY2025Q1:10Q:P004:C001", [p["CUR"], p["PRI"]], [0, 1], "UNIT:AAPL:FY2025Q1:10Q:P006:C001", [p["BS_CUR"], p["BS_PRI"]])
        self.add_equity_and_cash("UNIT:AAPL:FY2025Q1:10Q:P007:C001", "UNIT:AAPL:FY2025Q1:10Q:P008:C001", [p["CUR"], p["PRI"]], [0, 1])
        self.add_product_table("UNIT:AAPL:FY2025Q1:10Q:P018:C001", [p["CUR"], p["PRI"]], [0, 1])
        for label, scope in [("Americas", "GEO:AMERICAS"), ("Europe", "GEO:EUROPE"), ("Greater China", "GEO:GREATER_CHINA"), ("Japan", "GEO:JAPAN"), ("Rest of Asia Pacific", "GEO:REST_ASIA_PACIFIC")]:
            self.add_table("UNIT:AAPL:FY2025Q1:10Q:P017:C001", label, "METRIC:GEOGRAPHIC_NET_SALES", "Geographic net sales", "geographic_revenue", "USD_MILLIONS", [p["CUR"], p["PRI"]], [0, 1], scope_key=scope, scope_type="GEOGRAPHIC_SEGMENT", scope_name=label, linked_scope=scope, concept=FIN["revenue"])
        self.add_derived_liquidity("UNIT:AAPL:FY2025Q1:10Q:P006:C001", p["BS_CUR"], 30299, 23476, 87593, 1995, 10848, 83956)
        self.extract_ecc_q1()

    def extract_q4(self) -> None:
        p = self.periods
        years = [p["FY_CUR"], p["FY_PRI"], p["FY_PRI2"]]
        self.add_common_sec_tables("UNIT:AAPL:FY2025Q4:10K:P033:C001", years, [0, 1, 2], "UNIT:AAPL:FY2025Q4:10K:P035:C001", [p["BS_CUR"], p["BS_PRI"]])
        self.add_equity_and_cash("UNIT:AAPL:FY2025Q4:10K:P036:C001", "UNIT:AAPL:FY2025Q4:10K:P037:C001", years, [0, 1, 2])
        self.add_product_table("UNIT:AAPL:FY2025Q4:10K:P040:C001", years, [0, 1, 2])
        self.add_derived_liquidity("UNIT:AAPL:FY2025Q4:10K:P035:C001", p["BS_CUR"], 35934, 18763, 77723, 7979, 12350, 78328)
        self.extract_ecc_q4()

    def extract_ecc_q1(self) -> None:
        p, u1, u2, u3, u4 = self.periods, "UNIT:AAPL:FY2025Q1:ECC:P1242:C001", "UNIT:AAPL:FY2025Q1:ECC:P1242:C002", "UNIT:AAPL:FY2025Q1:ECC:P1242:C003", "UNIT:AAPL:FY2025Q1:ECC:P1242:C004"
        actuals = [
            (u1, r"December quarter revenue of \$124\.3 billion", "METRIC:TOTAL_NET_SALES", "Total net sales", "income_statement", "USD_MILLIONS", 124300, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN["revenue"]),
            (u1, r"Products revenue was \$98 billion", "METRIC:NET_SALES_PRODUCTS", "Products net sales", "income_statement", "USD_MILLIONS", 98000, "SEGMENT:PRODUCTS", "BUSINESS_SEGMENT", "Products", "SEGMENT:PRODUCTS", FIN["revenue"]),
            (u1, r"Services revenue reached an all-time record of \$26\.3 billion", "METRIC:NET_SALES_SERVICES", "Services net sales", "income_statement", "USD_MILLIONS", 26300, "SEGMENT:SERVICES", "BUSINESS_SEGMENT", "Services", "SEGMENT:SERVICES", FIN["revenue"]),
            (u1, r"Company gross margin was 46\.9%", "METRIC:GROSS_MARGIN_PERCENTAGE", "Gross margin percentage", "gross_margin", "PERCENT", 46.9, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN["gross_margin"]),
            (u1, r"Products gross margin was 39\.3%", "METRIC:GROSS_MARGIN_PERCENTAGE", "Gross margin percentage", "gross_margin", "PERCENT", 39.3, "SEGMENT:PRODUCTS", "BUSINESS_SEGMENT", "Products", "SEGMENT:PRODUCTS", FIN["gross_margin"]),
            (u1, r"Services gross margin was 75%", "METRIC:GROSS_MARGIN_PERCENTAGE", "Gross margin percentage", "gross_margin", "PERCENT", 75.0, "SEGMENT:SERVICES", "BUSINESS_SEGMENT", "Services", "SEGMENT:SERVICES", FIN["gross_margin"]),
            (u1, r"Operating expenses of \$15\.4 billion", "METRIC:TOTAL_OPERATING_EXPENSES", "Total operating expenses", "income_statement", "USD_MILLIONS", 15400, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN["opex"]),
            (u1, r"net income at \$36\.3 billion", "METRIC:NET_INCOME", "Net income", "income_statement", "USD_MILLIONS", 36300, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN["net_income"]),
            (u1, r"diluted earnings per share of \$2\.40", "METRIC:DILUTED_EPS", "Diluted earnings per share", "income_statement", "USD_PER_SHARE", 2.40, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN["eps"]),
            (u1, r"Operating cash flow was also strong at \$29\.9 billion", "METRIC:OPERATING_CASH_FLOW", "Operating cash flow", "cash_flow", "USD_MILLIONS", 29900, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN["ocf"]),
            (u1, r"iPhone revenue was \$69\.1 billion", "METRIC:PRODUCT_CATEGORY_NET_SALES", "Product-category net sales", "product_revenue", "USD_MILLIONS", 69100, "PRODUCT:IPHONE", "PRODUCT_OR_SEGMENT", "iPhone", "PRODUCT:IPHONE", FIN["revenue"]),
            (u2, r"Mac generated \$9 billion in revenue", "METRIC:PRODUCT_CATEGORY_NET_SALES", "Product-category net sales", "product_revenue", "USD_MILLIONS", 9000, "PRODUCT:MAC", "PRODUCT_OR_SEGMENT", "Mac", "PRODUCT:MAC", FIN["revenue"]),
            (u2, r"iPad revenue was \$8\.1 billion", "METRIC:PRODUCT_CATEGORY_NET_SALES", "Product-category net sales", "product_revenue", "USD_MILLIONS", 8100, "PRODUCT:IPAD", "PRODUCT_OR_SEGMENT", "iPad", "PRODUCT:IPAD", FIN["revenue"]),
            (u2, r"Wearables, Home and Accessories revenue was \$11\.7 billion", "METRIC:PRODUCT_CATEGORY_NET_SALES", "Product-category net sales", "product_revenue", "USD_MILLIONS", 11700, "SEGMENT:WEARABLES_HOME_ACCESSORIES", "PRODUCT_OR_SEGMENT", "Wearables, Home and Accessories", "SEGMENT:WEARABLES_HOME_ACCESSORIES", FIN["revenue"]),
        ]
        for unit_id, pattern, metric, name, cat, unit, value, sk, st, sn, linked, concept in actuals:
            self.add_regex(unit_id, pattern, metric, name, cat, unit, p["CUR"], value=value, scope_key=sk, scope_type=st, scope_name=sn, linked_scope=linked, concept=concept)
        balances = [(r"ended the quarter with \$141 billion in cash and marketable securities", "METRIC:CASH_AND_MARKETABLE_SECURITIES", "Cash and marketable securities", 141000), (r"resulting in \$97 billion in total debt", "METRIC:TOTAL_DEBT", "Total debt", 97000), (r"net cash at the end of the quarter was \$45 billion", "METRIC:NET_CASH", "Net cash", 45000)]
        for pattern, metric, name, value in balances:
            self.add_regex(u3, pattern, metric, name, "liquidity_and_debt", "USD_MILLIONS", p["BS_CUR"], value=value)
        capital = [(r"returned over \$30 billion to shareholders", "METRIC:TOTAL_CAPITAL_RETURNED", "Total capital returned", "USD_MILLIONS", 30000, "APPROXIMATE_MINIMUM"), (r"\$3\.9 billion in dividends and equivalents", "METRIC:QUARTERLY_DIVIDENDS_AND_EQUIVALENTS_APPROX", "Quarterly dividends and equivalents", "USD_MILLIONS", 3900, "AS_REPORTED"), (r"\$23\.3 billion through open market repurchases", "METRIC:OPEN_MARKET_SHARE_REPURCHASES", "Open-market share repurchases", "USD_MILLIONS", 23300, "AS_REPORTED"), (r"repurchases of 100 million Apple shares", "METRIC:SHARES_REPURCHASED", "Shares repurchased", "SHARES_MILLIONS", 100, "AS_REPORTED")]
        for pattern, metric, name, unit, value, sign in capital:
            self.add_regex(u3, pattern, metric, name, "capital_return", unit, p["CUR"], value=value, concept=FIN["repurchase"] if "REPURCHASE" in metric or "SHARES" in metric else FIN["dividend"] if "DIVIDEND" in metric else "", sign=sign)
        g = p["GUIDANCE"]
        self.add_regex(u4, r"revenue to grow low to mid-single digits year-over-year", "METRIC:REVENUE_GROWTH_GUIDANCE", "Revenue growth guidance", "management_guidance", "QUALITATIVE", g, value_text="low to mid-single digits year-over-year", concept=FIN["revenue"], scenario="MANAGEMENT_GUIDANCE")
        self.add_regex(u4, r"Services revenue to grow low double digits year-over-year", "METRIC:SERVICES_REVENUE_GROWTH_GUIDANCE", "Services revenue growth guidance", "management_guidance", "QUALITATIVE", g, value_text="low double digits year-over-year", scope_key="SEGMENT:SERVICES", scope_type="BUSINESS_SEGMENT", scope_name="Services", linked_scope="SEGMENT:SERVICES", concept=FIN["revenue"], scenario="MANAGEMENT_GUIDANCE")
        self.add_regex(u4, r"gross margin to be between 46\.5% and 47\.5%", "METRIC:GROSS_MARGIN_GUIDANCE", "Gross margin guidance", "management_guidance", "PERCENT", g, value_low=46.5, value_high=47.5, concept=FIN["gross_margin"], scenario="MANAGEMENT_GUIDANCE", sign="RANGE")
        self.add_regex(u4, r"operating expenses to be between \$15\.1 billion and \$15\.3 billion", "METRIC:OPERATING_EXPENSE_GUIDANCE", "Operating expense guidance", "management_guidance", "USD_MILLIONS", g, value_low=15100, value_high=15300, concept=FIN["opex"], scenario="MANAGEMENT_GUIDANCE", sign="RANGE")
        self.add_regex(u4, r"OI&E to be around negative \$300 million", "METRIC:OI_AND_E_GUIDANCE", "Other income/(expense) guidance", "management_guidance", "USD_MILLIONS", g, value=-300, scenario="MANAGEMENT_GUIDANCE", sign="APPROXIMATE")
        self.add_regex(u4, r"tax rate to be around 16%", "METRIC:EFFECTIVE_TAX_RATE_GUIDANCE", "Effective tax rate guidance", "management_guidance", "PERCENT", g, value=16, scenario="MANAGEMENT_GUIDANCE", sign="APPROXIMATE")
        self.add_regex(u4, r"cash dividend of \$0\.25 per share", "METRIC:ANNOUNCED_QUARTERLY_DIVIDEND_PER_SHARE", "Announced quarterly cash dividend per share", "capital_return", "USD_PER_SHARE", g, value=0.25, concept=FIN["dividend"], scenario="ANNOUNCED")

    def extract_ecc_q4(self) -> None:
        p, u1, u2, u3, u4 = self.periods, "UNIT:AAPL:FY2025Q4:ECC:P1435:C001", "UNIT:AAPL:FY2025Q4:ECC:P1435:C002", "UNIT:AAPL:FY2025Q4:ECC:P1435:C003", "UNIT:AAPL:FY2025Q4:ECC:P1435:C004"
        actuals = [
            (u1, r"revenue of \$102\.5 billion", "METRIC:TOTAL_NET_SALES", "Total net sales", "income_statement", "USD_MILLIONS", 102500, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN["revenue"]),
            (u1, r"Products revenue was \$73\.7 billion", "METRIC:NET_SALES_PRODUCTS", "Products net sales", "income_statement", "USD_MILLIONS", 73700, "SEGMENT:PRODUCTS", "BUSINESS_SEGMENT", "Products", "SEGMENT:PRODUCTS", FIN["revenue"]),
            (u1, r"Services revenue was \$28\.8 billion", "METRIC:NET_SALES_SERVICES", "Services net sales", "income_statement", "USD_MILLIONS", 28800, "SEGMENT:SERVICES", "BUSINESS_SEGMENT", "Services", "SEGMENT:SERVICES", FIN["revenue"]),
            (u1, r"Company gross margin was 47\.2%", "METRIC:GROSS_MARGIN_PERCENTAGE", "Gross margin percentage", "gross_margin", "PERCENT", 47.2, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN["gross_margin"]),
            (u1, r"Products gross margin was 36\.2%", "METRIC:GROSS_MARGIN_PERCENTAGE", "Gross margin percentage", "gross_margin", "PERCENT", 36.2, "SEGMENT:PRODUCTS", "BUSINESS_SEGMENT", "Products", "SEGMENT:PRODUCTS", FIN["gross_margin"]),
            (u1, r"Services gross margin was 75\.3%", "METRIC:GROSS_MARGIN_PERCENTAGE", "Gross margin percentage", "gross_margin", "PERCENT", 75.3, "SEGMENT:SERVICES", "BUSINESS_SEGMENT", "Services", "SEGMENT:SERVICES", FIN["gross_margin"]),
            (u1, r"Operating expenses landed at \$15\.9 billion", "METRIC:TOTAL_OPERATING_EXPENSES", "Total operating expenses", "income_statement", "USD_MILLIONS", 15900, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN["opex"]),
            (u1, r"Net income was \$27\.5 billion", "METRIC:NET_INCOME", "Net income", "income_statement", "USD_MILLIONS", 27500, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN["net_income"]),
            (u1, r"diluted earnings per share was \$1\.85", "METRIC:DILUTED_EPS", "Diluted earnings per share", "income_statement", "USD_PER_SHARE", 1.85, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN["eps"]),
            (u1, r"Operating cash flow was also a September quarter record at \$29\.7 billion", "METRIC:QUARTERLY_OPERATING_CASH_FLOW", "Quarterly operating cash flow", "cash_flow", "USD_MILLIONS", 29700, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN["ocf"]),
            (u1, r"iPhone revenue was \$49 billion", "METRIC:PRODUCT_CATEGORY_NET_SALES", "Product-category net sales", "product_revenue", "USD_MILLIONS", 49000, "PRODUCT:IPHONE", "PRODUCT_OR_SEGMENT", "iPhone", "PRODUCT:IPHONE", FIN["revenue"]),
            (u2, r"Mac revenue was \$8\.7 billion", "METRIC:PRODUCT_CATEGORY_NET_SALES", "Product-category net sales", "product_revenue", "USD_MILLIONS", 8700, "PRODUCT:MAC", "PRODUCT_OR_SEGMENT", "Mac", "PRODUCT:MAC", FIN["revenue"]),
            (u2, r"iPad revenue was \$7 billion", "METRIC:PRODUCT_CATEGORY_NET_SALES", "Product-category net sales", "product_revenue", "USD_MILLIONS", 7000, "PRODUCT:IPAD", "PRODUCT_OR_SEGMENT", "iPad", "PRODUCT:IPAD", FIN["revenue"]),
            (u2, r"Wearables, Home and Accessories revenue was \$9 billion", "METRIC:PRODUCT_CATEGORY_NET_SALES", "Product-category net sales", "product_revenue", "USD_MILLIONS", 9000, "SEGMENT:WEARABLES_HOME_ACCESSORIES", "PRODUCT_OR_SEGMENT", "Wearables, Home and Accessories", "SEGMENT:WEARABLES_HOME_ACCESSORIES", FIN["revenue"]),
        ]
        for unit_id, pattern, metric, name, cat, unit, value, sk, st, sn, linked, concept in actuals:
            self.add_regex(unit_id, pattern, metric, name, cat, unit, p["Q_CUR"], value=value, scope_key=sk, scope_type=st, scope_name=sn, linked_scope=linked, concept=concept)
        balances = [(r"ended the quarter with \$132 billion in cash and marketable securities", "METRIC:CASH_AND_MARKETABLE_SECURITIES", "Cash and marketable securities", 132000), (r"resulting in \$99 billion in total debt", "METRIC:TOTAL_DEBT", "Total debt", 99000), (r"net cash was \$34 billion", "METRIC:NET_CASH", "Net cash", 34000)]
        for pattern, metric, name, value in balances:
            self.add_regex(u3, pattern, metric, name, "liquidity_and_debt", "USD_MILLIONS", p["BS_CUR"], value=value)
        capital = [(r"returned \$24 billion to shareholders", "METRIC:TOTAL_CAPITAL_RETURNED", "Total capital returned", "USD_MILLIONS", 24000), (r"\$3\.9 billion in dividends and equivalents", "METRIC:DIVIDENDS_DECLARED", "Dividends and equivalents", "USD_MILLIONS", 3900), (r"\$20 billion through open market repurchases", "METRIC:COMMON_STOCK_REPURCHASED", "Common stock repurchased", "USD_MILLIONS", 20000), (r"repurchases of 89 million Apple shares", "METRIC:SHARES_REPURCHASED", "Shares repurchased", "SHARES_MILLIONS", 89)]
        for pattern, metric, name, unit, value in capital:
            self.add_regex(u3, pattern, metric, name, "capital_return", unit, p["Q_CUR"], value=value, concept=FIN["repurchase"] if "REPURCHASE" in metric or "SHARES" in metric else FIN["dividend"] if "DIVIDEND" in metric else "")
        self.add_regex(u1, r"approximately \$1\.1 billion of tariff-related costs", "METRIC:TARIFF_COST_IMPACT_ACTUAL", "Tariff-related cost impact", "income_statement", "USD_MILLIONS", p["Q_CUR"], value=1100, scenario="ACTUAL", sign="COST_INCREASE_POSITIVE")
        g = p["GUIDANCE"]
        self.add_regex(u4, r"revenue to grow by 10% to 12% year-over-year", "METRIC:REVENUE_GROWTH_GUIDANCE", "Revenue growth guidance", "management_guidance", "PERCENT", g, value_low=10, value_high=12, concept=FIN["revenue"], scenario="MANAGEMENT_GUIDANCE", sign="RANGE")
        self.add_regex(u4, r"iPhone revenue to grow double digits year-over-year", "METRIC:IPHONE_REVENUE_GROWTH_GUIDANCE", "iPhone revenue growth guidance", "management_guidance", "QUALITATIVE", g, value_text="double digits year-over-year", scope_key="PRODUCT:IPHONE", scope_type="PRODUCT", scope_name="iPhone", linked_scope="PRODUCT:IPHONE", concept=FIN["revenue"], scenario="MANAGEMENT_GUIDANCE")
        self.add_regex(u4, r"Services revenue to grow at a year-over-year rate similar to what we reported in the fiscal year 2025", "METRIC:SERVICES_REVENUE_GROWTH_GUIDANCE", "Services revenue growth guidance", "management_guidance", "QUALITATIVE", g, value_text="similar to FY2025 year-over-year growth", scope_key="SEGMENT:SERVICES", scope_type="BUSINESS_SEGMENT", scope_name="Services", linked_scope="SEGMENT:SERVICES", concept=FIN["revenue"], scenario="MANAGEMENT_GUIDANCE")
        self.add_regex(u4, r"gross margin to be between 47% and 48%", "METRIC:GROSS_MARGIN_GUIDANCE", "Gross margin guidance", "management_guidance", "PERCENT", g, value_low=47, value_high=48, concept=FIN["gross_margin"], scenario="MANAGEMENT_GUIDANCE", sign="RANGE")
        self.add_regex(u4, r"estimated impact of \$1\.4 billion of tariff-related costs", "METRIC:TARIFF_COST_IMPACT_GUIDANCE", "Estimated tariff-related cost impact", "management_guidance", "USD_MILLIONS", g, value=1400, scenario="MANAGEMENT_GUIDANCE", sign="COST_INCREASE_POSITIVE")
        self.add_regex(u4, r"operating expenses to be between \$18\.1 billion and \$18\.5 billion", "METRIC:OPERATING_EXPENSE_GUIDANCE", "Operating expense guidance", "management_guidance", "USD_MILLIONS", g, value_low=18100, value_high=18500, concept=FIN["opex"], scenario="MANAGEMENT_GUIDANCE", sign="RANGE")
        self.add_regex(u4, r"OI&E to be around \$150 million", "METRIC:OI_AND_E_GUIDANCE", "Other income/(expense) guidance", "management_guidance", "USD_MILLIONS", g, value=150, scenario="MANAGEMENT_GUIDANCE", sign="APPROXIMATE")
        self.add_regex(u4, r"tax rate to be around 17%", "METRIC:EFFECTIVE_TAX_RATE_GUIDANCE", "Effective tax rate guidance", "management_guidance", "PERCENT", g, value=17, scenario="MANAGEMENT_GUIDANCE", sign="APPROXIMATE")
        self.add_regex(u4, r"cash dividend of \$0\.26 per share", "METRIC:ANNOUNCED_QUARTERLY_DIVIDEND_PER_SHARE", "Announced quarterly cash dividend per share", "capital_return", "USD_PER_SHARE", g, value=0.26, concept=FIN["dividend"], scenario="ANNOUNCED")

    @staticmethod
    def tolerance(primary: dict[str, Any], secondary: dict[str, Any]) -> float:
        unit = primary["unit"]
        if unit == "USD_MILLIONS":
            text = secondary["reported"]
            match = re.search(r"\$\s*([\d,]+(?:\.\d+)?)\s*(billion|million)", text, re.I)
            if match:
                decimals = len(match.group(1).replace(",", "").split(".", 1)[1]) if "." in match.group(1) else 0
                scale = 1000 if match.group(2).lower() == "billion" else 1
                return scale * (10 ** (-decimals)) / 2 + 1e-9
            return max(1.0, abs(float(primary.get("value") or 0)) * 0.011)
        if unit == "PERCENT":
            return 0.11
        if unit == "USD_PER_SHARE":
            return 0.01
        if unit == "SHARES_MILLIONS":
            return 1.0
        return 0.0

    def canonicalize(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for assertion in self.assertions:
            period: Period = assertion["period"]
            groups[(assertion["metric_id"], assertion["scope_key"], period.key, assertion["scenario"])].append(assertion)
        nodes: list[dict[str, Any]] = []
        evidence_rows: list[dict[str, Any]] = []
        reconciliations: list[dict[str, Any]] = []
        for key, assertions in sorted(groups.items()):
            assertions.sort(key=lambda item: (-item["priority"], item["available_time"], item["source_document_id"]))
            primary = assertions[0]
            period: Period = primary["period"]
            attribute_id = stable_id("ATTR:AAPL", self.quarter_id, *key)
            evidence_ids = []
            for index, assertion in enumerate(assertions):
                evidence_id = stable_id("ATTEVIDENCE", attribute_id, assertion["source_unit_id"], assertion["unit_start"], assertion["unit_end"], assertion["reported"])
                evidence_ids.append(evidence_id)
                evidence_rows.append(
                    {
                        "evidence_id": evidence_id,
                        "attribute_id": attribute_id,
                        "evidence_role": "PRIMARY" if index == 0 else "SUPPORTING",
                        "source_document_id": assertion["source_document_id"],
                        "source_document_type": assertion["source_document_type"],
                        "source_unit_id": assertion["source_unit_id"],
                        "evidence_text": assertion["evidence"],
                        "unit_char_start": assertion["unit_start"],
                        "unit_char_end": assertion["unit_end"],
                        "document_char_start": assertion["document_start"],
                        "document_char_end": assertion["document_end"],
                        "available_time": assertion["available_time"],
                        "reported_value_text": assertion["reported"],
                        "extraction_method": assertion["method"],
                        "provenance_locator": assertion["provenance"],
                        "source_content_sha256": assertion["source_sha256"],
                        "dataset_version": self.version,
                    }
                )
            status = "MANAGEMENT_GUIDANCE_PRIMARY_SOURCE" if primary["scenario"] in {"MANAGEMENT_GUIDANCE", "ANNOUNCED"} else "AUTO_VERIFIED_CROSS_SOURCE" if len({item["source_document_id"] for item in assertions}) > 1 else "AUTO_VERIFIED_PRIMARY_SOURCE"
            nodes.append(
                {
                    "attribute_id": attribute_id, "layer": "ATTRIBUTE", "node_type": "AttributeObservation",
                    "company_id": COMPANY_ID, "quarter_id": self.quarter_id, "metric_id": primary["metric_id"],
                    "metric_name": primary["metric_name"], "metric_category": primary["category"],
                    "financial_concept_id": primary["concept"], "scope_key": primary["scope_key"],
                    "scope_type": primary["scope_type"], "scope_name": primary["scope_name"],
                    "linked_scope_entity_id": primary["linked_scope"] if primary["linked_scope"] in self.entity_ids or primary["linked_scope"] == COMPANY_ID else "",
                    "value_numeric": display_number(primary["value"]), "value_low": display_number(primary["value_low"]),
                    "value_high": display_number(primary["value_high"]), "value_text": primary["value_text"],
                    "unit": primary["unit"], "currency": "USD" if primary["unit"] in {"USD_MILLIONS", "USD_PER_SHARE"} else "",
                    "sign_convention": primary["sign"], "period_key": period.key, "period_type": period.period_type,
                    "period_start": period.start, "period_end": period.end, "as_of_date": period.as_of,
                    "fiscal_year": period.fiscal_year, "fiscal_quarter": period.fiscal_quarter,
                    "comparison_role": period.comparison_role, "scenario": primary["scenario"],
                    "accounting_basis": primary["accounting_basis"],
                    "available_time_first": min(item["available_time"] for item in assertions),
                    "primary_source_document_id": primary["source_document_id"], "primary_source_unit_id": primary["source_unit_id"],
                    "source_document_count": len({item["source_document_id"] for item in assertions}),
                    "evidence_count": len(assertions),
                    "supporting_document_ids_json": json.dumps(sorted({item["source_document_id"] for item in assertions}), ensure_ascii=False),
                    "calculation_expression": primary["calculation"], "status": status,
                    "confidence": "1.00" if "CROSS_SOURCE" in status else "0.99" if primary["source_document_type"].startswith("SEC_") else "0.95",
                    "dataset_version": self.version,
                }
            )
            for secondary in assertions[1:]:
                if primary["value"] is None or secondary["value"] is None:
                    continue
                diff = abs(float(primary["value"]) - float(secondary["value"]))
                allowed = self.tolerance(primary, secondary)
                reconciliations.append(
                    {
                        "reconciliation_id": stable_id("RECON", attribute_id, secondary["source_document_id"]),
                        "attribute_id": attribute_id, "metric_id": primary["metric_id"], "scope_key": primary["scope_key"],
                        "period_key": period.key, "primary_document_id": primary["source_document_id"],
                        "primary_value": display_number(primary["value"]), "secondary_document_id": secondary["source_document_id"],
                        "secondary_value": display_number(secondary["value"]), "unit": primary["unit"],
                        "absolute_difference": display_number(diff), "allowed_tolerance": display_number(allowed),
                        "verdict": "MATCH" if diff <= allowed else "CONFLICT",
                        "note": "Exact/within-tolerance corroboration" if diff <= allowed else "Requires review",
                        "dataset_version": self.version,
                    }
                )
        return nodes, evidence_rows, reconciliations

    def make_edges(self, nodes: list[dict[str, Any]], evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_attribute: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in evidence:
            by_attribute[row["attribute_id"]].append(row)
        edges: list[dict[str, Any]] = []
        for node in nodes:
            evid = by_attribute[node["attribute_id"]]
            ids = json.dumps(sorted(item["evidence_id"] for item in evid), ensure_ascii=False)
            primary = next(item["evidence_id"] for item in evid if item["evidence_role"] == "PRIMARY")
            links = [(COMPANY_ID, "HAS_ATTRIBUTE")]
            if node["linked_scope_entity_id"] and node["linked_scope_entity_id"] != COMPANY_ID:
                links.append((node["linked_scope_entity_id"], "HAS_ATTRIBUTE"))
            if node["financial_concept_id"] and node["financial_concept_id"] in self.entity_ids:
                links.append((node["financial_concept_id"], "OBSERVES_FINANCIAL_CONCEPT"))
            for source, relation in links:
                edges.append({"edge_id": stable_id("ATTREDGE", source, node["attribute_id"], relation), "source_id": source, "target_id": node["attribute_id"], "relation_type": relation, "primary_evidence_id": primary, "supporting_evidence_ids_json": ids, "confidence": node["confidence"], "status": node["status"], "dataset_version": self.version})
            for item in evid:
                edges.append({"edge_id": stable_id("ATTREDGE", item["source_document_id"], node["attribute_id"], item["evidence_id"]), "source_id": item["source_document_id"], "target_id": node["attribute_id"], "relation_type": "EVIDENCES_ATTRIBUTE", "primary_evidence_id": item["evidence_id"], "supporting_evidence_ids_json": json.dumps([item["evidence_id"]]), "confidence": node["confidence"], "status": node["status"], "dataset_version": self.version})
        return sorted(edges, key=lambda row: row["edge_id"])

    def validate(self, nodes: list[dict[str, Any]], evidence: list[dict[str, Any]], edges: list[dict[str, Any]], reconciliations: list[dict[str, Any]]) -> dict[str, Any]:
        node_ids = {row["attribute_id"] for row in nodes}
        evidence_ids = {row["evidence_id"] for row in evidence}
        valid_sources = set(self.docs) | self.entity_ids | {COMPANY_ID}
        offset_errors = 0
        for row in evidence:
            unit = self.units[row["source_unit_id"]]
            doc = self.docs[row["source_document_id"]]
            if unit["content"][int(row["unit_char_start"]):int(row["unit_char_end"])] != row["evidence_text"]:
                offset_errors += 1
            if doc["content"][int(row["document_char_start"]):int(row["document_char_end"])] != row["evidence_text"]:
                offset_errors += 1
        graph_as_of = iso_time(self.config["graph_as_of"])
        checks = {
            "unique_attribute_ids": len(node_ids) == len(nodes),
            "unique_evidence_ids": len(evidence_ids) == len(evidence),
            "unique_edge_ids": len({row["edge_id"] for row in edges}) == len(edges),
            "every_attribute_has_evidence": {row["attribute_id"] for row in evidence} == node_ids,
            "every_attribute_has_company_edge": all(any(edge["source_id"] == COMPANY_ID and edge["target_id"] == node_id for edge in edges) for node_id in node_ids),
            "exact_evidence_offsets": offset_errors == 0,
            "no_orphan_edge_endpoints": all(edge["source_id"] in valid_sources and edge["target_id"] in node_ids for edge in edges),
            "no_future_available_time": all(row["available_time"] <= graph_as_of for row in evidence),
            "no_news_formal_sources": all(row["source_document_type"] != "NEWS" for row in evidence),
            "no_unresolved_numeric_conflicts": all(row["verdict"] == "MATCH" for row in reconciliations),
            "no_legacy_189_dimension_features": all("189" not in row["metric_id"] for row in nodes),
            "all_metric_ids_defined": {row["metric_id"] for row in nodes} == set(self.metrics),
        }
        return {
            "dataset_version": self.version,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "verification_status": "VERIFIED" if all(checks.values()) else "FAILED",
            "checks": checks,
            "counts": {"attribute_nodes": len(nodes), "attribute_evidence_spans": len(evidence), "attribute_edges": len(edges), "metric_definitions": len(self.metrics), "reconciliation_rows": len(reconciliations), "unresolved_conflicts": sum(row["verdict"] != "MATCH" for row in reconciliations), "news_sourced_formal_attributes": 0, "raw_attribute_assertions": len(self.assertions)},
            "attribute_counts_by_category": dict(sorted(Counter(row["metric_category"] for row in nodes).items())),
            "attribute_counts_by_unit": dict(sorted(Counter(row["unit"] for row in nodes).items())),
            "attribute_counts_by_status": dict(sorted(Counter(row["status"] for row in nodes).items())),
            "method_notes": ["SEC exact values outrank rounded earnings-call values.", "News numbers are excluded from formal attributes.", "Qualitative guidance is not converted into fabricated numeric ranges.", "Cash outflows are stored as positive magnitudes when explicitly marked."],
            "limitations": ["This is a deterministic, curated Apple-quarter baseline, not a universal XBRL parser.", "Q4 quarter-only results come from the earnings call because the 10-K presents full-year statements."],
        }

    def build(self) -> dict[str, Any]:
        if self.quarter_id.endswith("_Q1"):
            self.extract_q1()
        else:
            self.extract_q4()
        nodes, evidence, reconciliations = self.canonicalize()
        edges = self.make_edges(nodes, evidence)
        report = self.validate(nodes, evidence, edges, reconciliations)
        if report["verification_status"] != "VERIFIED":
            raise RuntimeError(json.dumps(report["checks"], ensure_ascii=False))
        output = self.root / self.config["output_directory"]
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output / "attribute_nodes.csv", sorted(nodes, key=lambda row: row["attribute_id"]), ATTR_FIELDS)
        write_csv(output / "attribute_evidence_spans.csv", sorted(evidence, key=lambda row: row["evidence_id"]), EVIDENCE_FIELDS)
        write_csv(output / "attribute_edges.csv", edges, EDGE_FIELDS)
        write_csv(output / "metric_dictionary.csv", sorted(self.metrics.values(), key=lambda row: row["metric_id"]), METRIC_FIELDS)
        write_csv(output / "reconciliation_report.csv", sorted(reconciliations, key=lambda row: row["reconciliation_id"]), RECON_FIELDS)
        write_jsonl(output / "attribute_assertions.jsonl", [
            {key: value if not isinstance(value, Period) else value.__dict__ for key, value in row.items()}
            for row in self.assertions
        ])
        write_json(output / "stage3_quality_report.json", report)
        readme = f"""# {self.quarter_id} 属性层

本目录包含 {len(nodes)} 个正式属性节点、{len(evidence)} 条精确证据和 {len(edges)} 条属性关系。

- SEC 申报文件提供精确历史数值。
- 财报电话会提供舍入交叉印证、季度口径和下一季度管理层指引。
- 新闻中的数字不生成正式属性节点。
- 原始 189 维市场特征未被使用。
- 抽取块仅是证据定位单元，不是图节点。
"""
        (output / "README.md").write_text(readme, encoding="utf-8")
        output_files = [output / name for name in ["attribute_nodes.csv", "attribute_evidence_spans.csv", "attribute_edges.csv", "metric_dictionary.csv", "reconciliation_report.csv", "attribute_assertions.jsonl", "stage3_quality_report.json", "README.md"]]
        write_json(output / "source_manifest.json", {"dataset_version": self.version, "generated_at": report["generated_at"], "inputs": {key: {"path": str(self.root / value), "sha256": sha256_file(self.root / value)} for key, value in self.config["inputs"].items()}, "outputs": {path.name: sha256_file(path) for path in output_files}})
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    print(json.dumps(Builder(args.project_root.resolve(), config).build(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
