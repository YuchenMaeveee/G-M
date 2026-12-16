#!/usr/bin/env python3
"""Build the Apple FY2025 Q3 QuadGraph Attribute Layer.

The builder is deterministic and evidence-first.  It extracts a curated set of
objective financial observations from the 10-Q, uses the earnings call for
corroboration and management guidance, and deliberately excludes news numbers
from formal attribute nodes.  Extraction units remain processing artifacts,
not graph nodes.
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


VERSION = "apple_fy2025_q3_attribute_layer_v1.0"
COMPANY_ID = "COMPANY:AAPL"
QUARTER_ID = "APPLE_FY2025_Q3"


@dataclass(frozen=True)
class Period:
    key: str
    period_type: str
    start: str
    end: str
    as_of: str
    fiscal_year: str
    fiscal_quarter: str
    comparison_role: str


PERIODS = {
    "Q_CUR": Period("FY2025_Q3", "DURATION", "2025-03-30", "2025-06-28", "", "2025", "Q3", "CURRENT"),
    "Q_PRI": Period("FY2024_Q3_COMPARATIVE", "DURATION", "2024-03-31", "2024-06-29", "", "2024", "Q3", "COMPARATIVE"),
    "YTD_CUR": Period("FY2025_YTD_Q3", "DURATION", "2024-09-29", "2025-06-28", "", "2025", "YTD_Q3", "CURRENT"),
    "YTD_PRI": Period("FY2024_YTD_Q3_COMPARATIVE", "DURATION", "2023-10-01", "2024-06-29", "", "2024", "YTD_Q3", "COMPARATIVE"),
    "BS_CUR": Period("2025-06-28_INSTANT", "INSTANT", "", "", "2025-06-28", "2025", "Q3", "CURRENT"),
    "BS_PRI": Period("2024-09-28_COMPARATIVE_INSTANT", "INSTANT", "", "", "2024-09-28", "2024", "FY_END", "COMPARATIVE"),
    "SHARES_JUL18": Period("2025-07-18_INSTANT", "INSTANT", "", "", "2025-07-18", "2025", "Q3_POST_PERIOD", "CURRENT"),
    "GUIDANCE_Q4": Period("FY2025_Q4_GUIDANCE", "GUIDANCE", "2025-06-29", "2025-09-27", "", "2025", "Q4", "FORWARD_LOOKING"),
}


FIN_CONCEPT = {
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


EVENT_BY_GROUP = {
    "actual_results": "EVENT:AAPL:cd747a84627dadc380c6",
    "capital_return": "EVENT:AAPL:eb68d11f50b500194de1",
    "capex": "EVENT:AAPL:fcfdbe3c9f0fbf250936",
    "guidance": "EVENT:AAPL:cc00c09dbd10f26781d4",
    "tariff_guidance": "EVENT:AAPL:c1f0959d44f86ba44381",
}


NUMBER_RE = re.compile(r"(?:\(\s*)?\$?\s*-?\d[\d,]*(?:\.\d+)?\s*%?\s*\)?")


def stable_id(prefix: str, *parts: Any, length: int = 20) -> str:
    payload = "\u241f".join(str(p) for p in parts)
    return f"{prefix}:{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:length]}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def parse_datetime(value: str) -> datetime:
    raw = (value or "").strip().replace("/", "-")
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    for fmt in (None, "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.fromisoformat(raw) if fmt is None else datetime.strptime(raw, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except ValueError:
            continue
    raise ValueError(f"Unsupported datetime: {value!r}")


def iso_time(value: str) -> str:
    return parse_datetime(value).strftime("%Y-%m-%dT%H:%M:%SZ")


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


def find_line(content: str, label: str, occurrence: int = 0) -> tuple[str, int, int]:
    pattern = re.compile(rf"(?m)^{re.escape(label)}(?:\s+.*)?$")
    matches = list(pattern.finditer(content))
    if len(matches) <= occurrence:
        raise ValueError(f"Could not find occurrence {occurrence} of row {label!r}")
    match = matches[occurrence]
    return match.group(0), match.start(), match.end()


def find_regex(content: str, pattern: str, flags: int = re.I | re.S) -> tuple[str, int, int, re.Match[str]]:
    match = re.search(pattern, content, flags)
    if not match:
        raise ValueError(f"Could not find evidence pattern: {pattern}")
    return match.group(0), match.start(), match.end(), match


def row_numbers(line: str, label: str) -> tuple[list[float], list[str]]:
    tail = line[len(label):]
    tokens = [match.group(0).strip() for match in NUMBER_RE.finditer(tail)]
    return [parse_number(token) for token in tokens], tokens


def tolerance(unit: str, primary: float | None, config: dict[str, Any]) -> float:
    policy = config["reconciliation"]
    if primary is None:
        return 0.0
    if unit == "USD_MILLIONS":
        return max(float(policy["monetary_absolute_tolerance_usd_millions"]), abs(primary) * float(policy["monetary_relative_tolerance"]))
    if unit == "PERCENT":
        return float(policy["percentage_absolute_tolerance"])
    if unit == "USD_PER_SHARE":
        return float(policy["per_share_absolute_tolerance"])
    if unit == "SHARES_MILLIONS":
        return float(policy["share_count_absolute_tolerance_millions"])
    return 0.0


def assertion_tolerance(primary: dict[str, Any], secondary: dict[str, Any], config: dict[str, Any]) -> float:
    """Use disclosed rounding precision when the secondary source reports a rounded amount."""
    if primary["unit"] == "USD_MILLIONS":
        reported = str(secondary.get("reported_value_text", ""))
        match = re.search(r"\$\s*([\d,]+(?:\.\d+)?)\s*(billion|million)\b", reported, re.I)
        if match:
            numeric_text = match.group(1).replace(",", "")
            decimals = len(numeric_text.split(".", 1)[1]) if "." in numeric_text else 0
            scale = 1000.0 if match.group(2).lower() == "billion" else 1.0
            return (scale * (10.0 ** (-decimals))) / 2.0 + 1e-9
    return tolerance(primary["unit"], primary["value_numeric"], config)


class AttributeBuilder:
    def __init__(self, root: Path, config: dict[str, Any]) -> None:
        self.root = root
        self.config = config
        self.docs = {row["node_id"]: row for row in read_jsonl(root / config["inputs"]["document_nodes"])}
        self.units = {row["unit_id"]: row for row in read_jsonl(root / config["inputs"]["extraction_units"])}
        self.entities = {row["entity_id"]: row for row in read_csv(root / config["inputs"]["entity_nodes"])}
        self.events = {row["event_id"]: row for row in read_csv(root / config["inputs"]["event_nodes"])}
        self.assertions: list[dict[str, Any]] = []
        self.metric_catalog: dict[str, dict[str, Any]] = {}

    def register_metric(
        self,
        metric_id: str,
        metric_name: str,
        category: str,
        unit: str,
        concept_id: str = "",
        description: str = "",
        sign_convention: str = "AS_REPORTED",
    ) -> None:
        current = self.metric_catalog.get(metric_id)
        payload = {
            "metric_id": metric_id,
            "metric_name": metric_name,
            "category": category,
            "canonical_unit": unit,
            "financial_concept_id": concept_id,
            "description": description or metric_name,
            "sign_convention": sign_convention,
            "source_priority": "SEC_10Q > EARNINGS_CALL > NEWS_EXCLUDED",
            "included_reason": "Objective numeric or explicitly qualitative management-guidance attribute",
            "dataset_version": VERSION,
        }
        if current and (current["canonical_unit"] != unit or current["financial_concept_id"] != concept_id):
            raise ValueError(f"Metric definition conflict for {metric_id}")
        self.metric_catalog[metric_id] = payload

    def add_assertion(
        self,
        *,
        metric_id: str,
        metric_name: str,
        category: str,
        unit: str,
        period: Period,
        source_unit_id: str,
        evidence_start: int,
        evidence_end: int,
        value: float | None = None,
        value_low: float | None = None,
        value_high: float | None = None,
        value_text: str = "",
        reported_value_text: str = "",
        scope_key: str = COMPANY_ID,
        scope_type: str = "COMPANY",
        scope_name: str = "Apple Inc.",
        linked_scope_entity_id: str = COMPANY_ID,
        concept_id: str = "",
        scenario: str = "ACTUAL",
        accounting_basis: str = "US_GAAP",
        sign_convention: str = "AS_REPORTED",
        extraction_method: str = "DETERMINISTIC_TABLE_ROW",
        calculation_expression: str = "",
        priority_override: int | None = None,
        event_group: str = "actual_results",
    ) -> None:
        source_unit = self.units[source_unit_id]
        document_id = source_unit["source_document_id"]
        document = self.docs[document_id]
        document_type = document["document_type"]
        if document_type == "NEWS":
            raise ValueError("News cannot be used as a formal Attribute Layer source")
        content = source_unit["content"]
        if not (0 <= evidence_start < evidence_end <= len(content)):
            raise ValueError(f"Invalid evidence offsets for {source_unit_id}")
        evidence_text = content[evidence_start:evidence_end]
        priority_map = {item["document_type"]: int(item["priority"]) for item in self.config["source_hierarchy"]}
        priority = priority_override if priority_override is not None else priority_map[document_type]
        self.register_metric(metric_id, metric_name, category, unit, concept_id, sign_convention=sign_convention)
        assertion_key = stable_id(
            "ASSERTION",
            metric_id,
            scope_key,
            period.key,
            scenario,
            document_id,
            source_unit_id,
            evidence_start,
            evidence_end,
            value,
            value_low,
            value_high,
            value_text,
        )
        self.assertions.append({
            "assertion_id": assertion_key,
            "metric_id": metric_id,
            "metric_name": metric_name,
            "category": category,
            "unit": unit,
            "currency": "USD" if unit in {"USD_MILLIONS", "USD_PER_SHARE"} else "",
            "value_numeric": value,
            "value_low": value_low,
            "value_high": value_high,
            "value_text": value_text,
            "reported_value_text": reported_value_text or display_number(value),
            "scope_key": scope_key,
            "scope_type": scope_type,
            "scope_name": scope_name,
            "linked_scope_entity_id": linked_scope_entity_id,
            "financial_concept_id": concept_id,
            "period": period,
            "scenario": scenario,
            "accounting_basis": accounting_basis,
            "sign_convention": sign_convention,
            "source_document_id": document_id,
            "source_document_type": document_type,
            "source_unit_id": source_unit_id,
            "available_time": iso_time(document["available_time"]),
            "evidence_text": evidence_text,
            "unit_char_start": evidence_start,
            "unit_char_end": evidence_end,
            "document_char_start": int(source_unit["document_char_start"]) + evidence_start,
            "document_char_end": int(source_unit["document_char_start"]) + evidence_end,
            "source_content_sha256": source_unit["content_sha256"],
            "provenance_locator": source_unit["provenance_locator"],
            "extraction_method": extraction_method,
            "calculation_expression": calculation_expression,
            "priority": priority,
            "event_group": event_group,
        })

    def add_table(
        self,
        *,
        unit_id: str,
        label: str,
        metric_id: str,
        metric_name: str,
        category: str,
        unit: str,
        periods: list[Period],
        value_indices: list[int],
        occurrence: int = 0,
        scope_key: str = COMPANY_ID,
        scope_type: str = "COMPANY",
        scope_name: str = "Apple Inc.",
        linked_scope_entity_id: str = COMPANY_ID,
        concept_id: str = "",
        sign_convention: str = "AS_REPORTED",
        transform: str = "NONE",
        event_group: str = "actual_results",
    ) -> None:
        content = self.units[unit_id]["content"]
        pattern = re.compile(rf"(?m)^{re.escape(label)}(?:\s+.*)?$")
        candidates: list[tuple[str, int, int, list[float], list[str]]] = []
        for match in pattern.finditer(content):
            line = match.group(0)
            values, tokens = row_numbers(line, label)
            if len(values) > max(value_indices):
                candidates.append((line, match.start(), match.end(), values, tokens))
        if len(candidates) <= occurrence:
            raise ValueError(f"Could not find numeric occurrence {occurrence} of row {label!r} in {unit_id}")
        line, start, end, values, tokens = candidates[occurrence]
        for period, index in zip(periods, value_indices):
            raw_value = values[index]
            value = raw_value
            local_sign = sign_convention
            if transform == "THOUSANDS_TO_MILLIONS":
                value = raw_value / 1000.0
            elif transform == "OUTFLOW_TO_POSITIVE_MAGNITUDE":
                value = abs(raw_value)
                local_sign = "OUTFLOW_POSITIVE_MAGNITUDE"
            self.add_assertion(
                metric_id=metric_id,
                metric_name=metric_name,
                category=category,
                unit=unit,
                period=period,
                source_unit_id=unit_id,
                evidence_start=start,
                evidence_end=end,
                value=value,
                reported_value_text=tokens[index],
                scope_key=scope_key,
                scope_type=scope_type,
                scope_name=scope_name,
                linked_scope_entity_id=linked_scope_entity_id,
                concept_id=concept_id,
                sign_convention=local_sign,
                event_group=event_group,
            )

    def add_narrative(
        self,
        *,
        unit_id: str,
        pattern: str,
        metric_id: str,
        metric_name: str,
        category: str,
        unit: str,
        period: Period,
        value: float | None = None,
        value_low: float | None = None,
        value_high: float | None = None,
        value_text: str = "",
        reported_value_text: str = "",
        scope_key: str = COMPANY_ID,
        scope_type: str = "COMPANY",
        scope_name: str = "Apple Inc.",
        linked_scope_entity_id: str = COMPANY_ID,
        concept_id: str = "",
        scenario: str = "ACTUAL",
        accounting_basis: str = "MANAGEMENT_REPORTED",
        sign_convention: str = "AS_REPORTED",
        event_group: str = "actual_results",
        priority_override: int | None = None,
    ) -> None:
        content = self.units[unit_id]["content"]
        text, start, end, _ = find_regex(content, pattern)
        self.add_assertion(
            metric_id=metric_id,
            metric_name=metric_name,
            category=category,
            unit=unit,
            period=period,
            source_unit_id=unit_id,
            evidence_start=start,
            evidence_end=end,
            value=value,
            value_low=value_low,
            value_high=value_high,
            value_text=value_text,
            reported_value_text=reported_value_text or text,
            scope_key=scope_key,
            scope_type=scope_type,
            scope_name=scope_name,
            linked_scope_entity_id=linked_scope_entity_id,
            concept_id=concept_id,
            scenario=scenario,
            accounting_basis=accounting_basis,
            sign_convention=sign_convention,
            extraction_method="DETERMINISTIC_NARRATIVE_PATTERN",
            event_group=event_group,
            priority_override=priority_override,
        )

    def extract_sec_tables(self) -> None:
        q_periods = [PERIODS["Q_CUR"], PERIODS["Q_PRI"], PERIODS["YTD_CUR"], PERIODS["YTD_PRI"]]
        q_indices = [0, 1, 2, 3]
        p4 = "UNIT:AAPL:FY2025Q3:10Q:P004:C001"
        p4_specs = [
            ("Products", 0, "METRIC:NET_SALES_PRODUCTS", "Products net sales", "income_statement", FIN_CONCEPT["revenue"], "SEGMENT:PRODUCTS", "BUSINESS_SEGMENT", "Products", "SEGMENT:PRODUCTS", "USD_MILLIONS", "NONE"),
            ("Services", 0, "METRIC:NET_SALES_SERVICES", "Services net sales", "income_statement", FIN_CONCEPT["revenue"], "SEGMENT:SERVICES", "BUSINESS_SEGMENT", "Services", "SEGMENT:SERVICES", "USD_MILLIONS", "NONE"),
            ("Total net sales", 0, "METRIC:TOTAL_NET_SALES", "Total net sales", "income_statement", FIN_CONCEPT["revenue"], COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, "USD_MILLIONS", "NONE"),
            ("Products", 1, "METRIC:COST_OF_SALES_PRODUCTS", "Products cost of sales", "income_statement", "", "SEGMENT:PRODUCTS", "BUSINESS_SEGMENT", "Products", "SEGMENT:PRODUCTS", "USD_MILLIONS", "NONE"),
            ("Services", 1, "METRIC:COST_OF_SALES_SERVICES", "Services cost of sales", "income_statement", "", "SEGMENT:SERVICES", "BUSINESS_SEGMENT", "Services", "SEGMENT:SERVICES", "USD_MILLIONS", "NONE"),
            ("Total cost of sales", 0, "METRIC:TOTAL_COST_OF_SALES", "Total cost of sales", "income_statement", "", COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, "USD_MILLIONS", "NONE"),
            ("Gross margin", 0, "METRIC:GROSS_MARGIN_DOLLARS", "Gross margin", "income_statement", FIN_CONCEPT["gross_margin"], COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, "USD_MILLIONS", "NONE"),
            ("Research and development", 0, "METRIC:R_AND_D_EXPENSE", "Research and development expense", "income_statement", FIN_CONCEPT["rd"], COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, "USD_MILLIONS", "NONE"),
            ("Selling, general and administrative", 0, "METRIC:SG_AND_A_EXPENSE", "Selling, general and administrative expense", "income_statement", FIN_CONCEPT["opex"], COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, "USD_MILLIONS", "NONE"),
            ("Total operating expenses", 0, "METRIC:TOTAL_OPERATING_EXPENSES", "Total operating expenses", "income_statement", FIN_CONCEPT["opex"], COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, "USD_MILLIONS", "NONE"),
            ("Operating income", 0, "METRIC:OPERATING_INCOME", "Operating income", "income_statement", FIN_CONCEPT["operating_income"], COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, "USD_MILLIONS", "NONE"),
            ("Other income/(expense), net", 0, "METRIC:OTHER_INCOME_EXPENSE_NET", "Other income/(expense), net", "income_statement", "", COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, "USD_MILLIONS", "NONE"),
            ("Income before provision for income taxes", 0, "METRIC:PRETAX_INCOME", "Income before provision for income taxes", "income_statement", "", COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, "USD_MILLIONS", "NONE"),
            ("Provision for income taxes", 0, "METRIC:INCOME_TAX_PROVISION", "Provision for income taxes", "income_statement", "", COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, "USD_MILLIONS", "NONE"),
            ("Net income", 0, "METRIC:NET_INCOME", "Net income", "income_statement", FIN_CONCEPT["net_income"], COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, "USD_MILLIONS", "NONE"),
            ("Basic", 0, "METRIC:BASIC_EPS", "Basic earnings per share", "income_statement", FIN_CONCEPT["eps"], COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, "USD_PER_SHARE", "NONE"),
            ("Diluted", 0, "METRIC:DILUTED_EPS", "Diluted earnings per share", "income_statement", FIN_CONCEPT["eps"], COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, "USD_PER_SHARE", "NONE"),
            ("Basic", 1, "METRIC:WEIGHTED_AVERAGE_SHARES_BASIC", "Weighted-average shares used for basic EPS", "income_statement", "", COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, "SHARES_MILLIONS", "THOUSANDS_TO_MILLIONS"),
            ("Diluted", 1, "METRIC:WEIGHTED_AVERAGE_SHARES_DILUTED", "Weighted-average shares used for diluted EPS", "income_statement", "", COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, "SHARES_MILLIONS", "THOUSANDS_TO_MILLIONS"),
        ]
        for label, occurrence, metric_id, name, category, concept, scope_key, scope_type, scope_name, linked, unit, transform in p4_specs:
            self.add_table(unit_id=p4, label=label, occurrence=occurrence, metric_id=metric_id, metric_name=name, category=category, unit=unit, periods=q_periods, value_indices=q_indices, scope_key=scope_key, scope_type=scope_type, scope_name=scope_name, linked_scope_entity_id=linked, concept_id=concept, transform=transform)

        p6 = "UNIT:AAPL:FY2025Q3:10Q:P006:C001"
        bs_periods = [PERIODS["BS_CUR"], PERIODS["BS_PRI"]]
        bs_specs = [
            ("Cash and cash equivalents", "METRIC:CASH_AND_CASH_EQUIVALENTS", "Cash and cash equivalents"),
            ("Marketable securities", "METRIC:CURRENT_MARKETABLE_SECURITIES", "Current marketable securities"),
            ("Accounts receivable, net", "METRIC:ACCOUNTS_RECEIVABLE_NET", "Accounts receivable, net"),
            ("Vendor non-trade receivables", "METRIC:VENDOR_NON_TRADE_RECEIVABLES", "Vendor non-trade receivables"),
            ("Inventories", "METRIC:INVENTORIES", "Inventories"),
            ("Other current assets", "METRIC:OTHER_CURRENT_ASSETS", "Other current assets"),
            ("Total current assets", "METRIC:TOTAL_CURRENT_ASSETS", "Total current assets"),
            ("Marketable securities", "METRIC:NONCURRENT_MARKETABLE_SECURITIES", "Non-current marketable securities"),
            ("Property, plant and equipment, net", "METRIC:PP_AND_E_NET", "Property, plant and equipment, net"),
            ("Total non-current assets", "METRIC:TOTAL_NONCURRENT_ASSETS", "Total non-current assets"),
            ("Total assets", "METRIC:TOTAL_ASSETS", "Total assets"),
            ("Accounts payable", "METRIC:ACCOUNTS_PAYABLE", "Accounts payable"),
            ("Deferred revenue", "METRIC:DEFERRED_REVENUE", "Deferred revenue"),
            ("Commercial paper", "METRIC:COMMERCIAL_PAPER", "Commercial paper"),
            ("Term debt", "METRIC:CURRENT_TERM_DEBT", "Current term debt"),
            ("Total current liabilities", "METRIC:TOTAL_CURRENT_LIABILITIES", "Total current liabilities"),
            ("Term debt", "METRIC:NONCURRENT_TERM_DEBT", "Non-current term debt"),
            ("Total non-current liabilities", "METRIC:TOTAL_NONCURRENT_LIABILITIES", "Total non-current liabilities"),
            ("Total liabilities", "METRIC:TOTAL_LIABILITIES", "Total liabilities"),
            ("Total shareholders’ equity", "METRIC:TOTAL_SHAREHOLDERS_EQUITY", "Total shareholders’ equity"),
        ]
        occurrences = Counter()
        for label, metric_id, name in bs_specs:
            occurrence = occurrences[label]
            occurrences[label] += 1
            self.add_table(unit_id=p6, label=label, occurrence=occurrence, metric_id=metric_id, metric_name=name, category="balance_sheet", unit="USD_MILLIONS", periods=bs_periods, value_indices=[0, 1])

        p7 = "UNIT:AAPL:FY2025Q3:10Q:P007:C001"
        equity_specs = [
            ("Common stock repurchased", "METRIC:COMMON_STOCK_REPURCHASED", "Common stock repurchased", FIN_CONCEPT["repurchase"], "OUTFLOW_TO_POSITIVE_MAGNITUDE", "capital_return"),
            ("Dividends and dividend equivalents declared", "METRIC:DIVIDENDS_DECLARED", "Dividends and dividend equivalents declared", FIN_CONCEPT["dividend"], "OUTFLOW_TO_POSITIVE_MAGNITUDE", "capital_return"),
            ("Dividends and dividend equivalents declared per share or RSU", "METRIC:DIVIDEND_DECLARED_PER_SHARE", "Dividend declared per share or RSU", FIN_CONCEPT["dividend"], "NONE", "capital_return"),
        ]
        for label, metric_id, name, concept, transform, event_group in equity_specs:
            unit = "USD_PER_SHARE" if metric_id.endswith("PER_SHARE") else "USD_MILLIONS"
            self.add_table(unit_id=p7, label=label, metric_id=metric_id, metric_name=name, category="capital_return", unit=unit, periods=q_periods, value_indices=q_indices, concept_id=concept, transform=transform, event_group=event_group)

        p8 = "UNIT:AAPL:FY2025Q3:10Q:P008:C001"
        cash_periods = [PERIODS["YTD_CUR"], PERIODS["YTD_PRI"]]
        cash_specs = [
            ("Depreciation and amortization", "METRIC:DEPRECIATION_AND_AMORTIZATION", "Depreciation and amortization", "", "NONE", "actual_results"),
            ("Share-based compensation expense", "METRIC:SHARE_BASED_COMPENSATION", "Share-based compensation expense", "", "NONE", "actual_results"),
            ("Cash generated by operating activities", "METRIC:OPERATING_CASH_FLOW", "Cash generated by operating activities", FIN_CONCEPT["ocf"], "NONE", "actual_results"),
            ("Payments for acquisition of property, plant and equipment", "METRIC:CAPEX_CASH_PAYMENTS", "Capital expenditure cash payments", FIN_CONCEPT["capex"], "OUTFLOW_TO_POSITIVE_MAGNITUDE", "capex"),
            ("Cash generated by investing activities", "METRIC:INVESTING_CASH_FLOW", "Cash generated by investing activities", "", "NONE", "actual_results"),
            ("Payments for dividends and dividend equivalents", "METRIC:DIVIDEND_CASH_PAYMENTS", "Dividend cash payments", FIN_CONCEPT["dividend"], "OUTFLOW_TO_POSITIVE_MAGNITUDE", "capital_return"),
            ("Repurchases of common stock", "METRIC:SHARE_REPURCHASE_CASH_PAYMENTS", "Share repurchase cash payments", FIN_CONCEPT["repurchase"], "OUTFLOW_TO_POSITIVE_MAGNITUDE", "capital_return"),
            ("Cash used in financing activities", "METRIC:FINANCING_CASH_FLOW_USED", "Cash used in financing activities", "", "OUTFLOW_TO_POSITIVE_MAGNITUDE", "actual_results"),
            ("Cash, cash equivalents, and restricted cash and cash equivalents, ending balances", "METRIC:ENDING_CASH_AND_RESTRICTED_CASH", "Ending cash, cash equivalents and restricted cash", "", "NONE", "actual_results"),
            ("Cash paid for income taxes, net", "METRIC:CASH_TAXES_PAID", "Cash paid for income taxes, net", "", "NONE", "actual_results"),
        ]
        for label, metric_id, name, concept, transform, event_group in cash_specs:
            self.add_table(unit_id=p8, label=label, metric_id=metric_id, metric_name=name, category="cash_flow", unit="USD_MILLIONS", periods=cash_periods, value_indices=[0, 1], concept_id=concept, transform=transform, event_group=event_group)

    def extract_sec_dimensions_and_rates(self) -> None:
        periods = [PERIODS["Q_CUR"], PERIODS["Q_PRI"], PERIODS["YTD_CUR"], PERIODS["YTD_PRI"]]
        table_indices = [0, 1, 3, 4]
        geo_specs = [
            ("Americas", "GEO:AMERICAS", "GEO:AMERICAS"),
            ("Europe", "GEO:EUROPE", "GEO:EUROPE"),
            ("Greater China", "GEO:GREATER_CHINA", "GEO:CHINA"),
            ("Japan", "GEO:JAPAN", "GEO:JAPAN"),
            ("Rest of Asia Pacific", "GEO:REST_ASIA_PACIFIC", ""),
        ]
        for label, scope_key, linked in geo_specs:
            self.add_table(
                unit_id="UNIT:AAPL:FY2025Q3:10Q:P018:C002",
                label=label,
                metric_id="METRIC:GEOGRAPHIC_NET_SALES",
                metric_name="Geographic net sales",
                category="geographic_revenue",
                unit="USD_MILLIONS",
                periods=periods,
                value_indices=table_indices,
                scope_key=scope_key,
                scope_type="GEOGRAPHIC_SEGMENT",
                scope_name=label,
                linked_scope_entity_id=linked,
                concept_id=FIN_CONCEPT["revenue"],
            )

        product_specs = [
            ("iPhone", "PRODUCT:IPHONE", "PRODUCT:IPHONE"),
            ("Mac", "PRODUCT:MAC", "PRODUCT:MAC"),
            ("iPad", "PRODUCT:IPAD", "PRODUCT:IPAD"),
            ("Wearables, Home and Accessories", "SEGMENT:WEARABLES_HOME_ACCESSORIES", "SEGMENT:WEARABLES_HOME_ACCESSORIES"),
            ("Services", "SEGMENT:SERVICES", "SEGMENT:SERVICES"),
        ]
        for label, scope_key, linked in product_specs:
            self.add_table(
                unit_id="UNIT:AAPL:FY2025Q3:10Q:P020:C001",
                label=label,
                metric_id="METRIC:PRODUCT_CATEGORY_NET_SALES",
                metric_name="Product-category net sales",
                category="product_revenue",
                unit="USD_MILLIONS",
                periods=periods,
                value_indices=table_indices,
                scope_key=scope_key,
                scope_type="PRODUCT_OR_SEGMENT",
                scope_name=label,
                linked_scope_entity_id=linked,
                concept_id=FIN_CONCEPT["revenue"],
            )

        gm_unit = "UNIT:AAPL:FY2025Q3:10Q:P021:C001"
        gm_specs = [
            ("Products", 0, "METRIC:GROSS_MARGIN_DOLLARS", "Gross margin", "USD_MILLIONS", "SEGMENT:PRODUCTS", "Products", "SEGMENT:PRODUCTS"),
            ("Services", 0, "METRIC:GROSS_MARGIN_DOLLARS", "Gross margin", "USD_MILLIONS", "SEGMENT:SERVICES", "Services", "SEGMENT:SERVICES"),
            ("Total gross margin", 0, "METRIC:GROSS_MARGIN_DOLLARS", "Gross margin", "USD_MILLIONS", COMPANY_ID, "Apple Inc.", COMPANY_ID),
            ("Products", 1, "METRIC:GROSS_MARGIN_PERCENTAGE", "Gross margin percentage", "PERCENT", "SEGMENT:PRODUCTS", "Products", "SEGMENT:PRODUCTS"),
            ("Services", 1, "METRIC:GROSS_MARGIN_PERCENTAGE", "Gross margin percentage", "PERCENT", "SEGMENT:SERVICES", "Services", "SEGMENT:SERVICES"),
            ("Total gross margin percentage", 0, "METRIC:GROSS_MARGIN_PERCENTAGE", "Gross margin percentage", "PERCENT", COMPANY_ID, "Apple Inc.", COMPANY_ID),
        ]
        for label, occurrence, metric_id, name, unit, scope_key, scope_name, linked in gm_specs:
            self.add_table(unit_id=gm_unit, label=label, occurrence=occurrence, metric_id=metric_id, metric_name=name, category="gross_margin", unit=unit, periods=periods, value_indices=[0, 1, 2, 3], scope_key=scope_key, scope_type="COMPANY" if scope_key == COMPANY_ID else "BUSINESS_SEGMENT", scope_name=scope_name, linked_scope_entity_id=linked, concept_id=FIN_CONCEPT["gross_margin"])

        tax_unit = "UNIT:AAPL:FY2025Q3:10Q:P022:C001"
        self.add_table(unit_id=tax_unit, label="Effective tax rate", metric_id="METRIC:EFFECTIVE_TAX_RATE", metric_name="Effective tax rate", category="tax_rate", unit="PERCENT", periods=periods, value_indices=[0, 1, 2, 3])
        self.add_table(unit_id=tax_unit, label="Statutory federal income tax rate", metric_id="METRIC:STATUTORY_FEDERAL_TAX_RATE", metric_name="Statutory federal income tax rate", category="tax_rate", unit="PERCENT", periods=periods, value_indices=[0, 1, 2, 3])

    def extract_sec_narratives_and_derived(self) -> None:
        p2 = "UNIT:AAPL:FY2025Q3:10Q:P002:C001"
        self.add_narrative(unit_id=p2, pattern=r"14,840,390,000 shares of common stock were issued and outstanding as of July 18, 2025\.", metric_id="METRIC:COMMON_SHARES_OUTSTANDING", metric_name="Common shares issued and outstanding", category="company_scale", unit="SHARES_MILLIONS", period=PERIODS["SHARES_JUL18"], value=14840.390, reported_value_text="14,840,390,000 shares")

        p23 = "UNIT:AAPL:FY2025Q3:10Q:P023:C001"
        self.add_narrative(unit_id=p23, pattern=r"manufacturing purchase\s+obligations of \$44\.1 billion, with \$43\.8 billion payable within 12\s+months", metric_id="METRIC:MANUFACTURING_PURCHASE_OBLIGATIONS", metric_name="Manufacturing purchase obligations", category="liquidity_and_commitments", unit="USD_MILLIONS", period=PERIODS["BS_CUR"], value=44100.0, reported_value_text="$44.1 billion")
        self.add_narrative(unit_id=p23, pattern=r"\$43\.8 billion payable within 12 months", metric_id="METRIC:MANUFACTURING_PURCHASE_OBLIGATIONS_WITHIN_12_MONTHS", metric_name="Manufacturing purchase obligations payable within 12 months", category="liquidity_and_commitments", unit="USD_MILLIONS", period=PERIODS["BS_CUR"], value=43800.0, reported_value_text="$43.8 billion")

        balance_unit = self.units["UNIT:AAPL:FY2025Q3:10Q:P006:C001"]
        full_start, full_end = 0, len(balance_unit["content"])
        derived = [
            ("METRIC:CASH_AND_MARKETABLE_SECURITIES", "Cash and marketable securities", 132986.0, "36,269 + 19,103 + 77,614", "liquidity_and_debt"),
            ("METRIC:TOTAL_DEBT", "Total debt", 101698.0, "9,923 + 9,345 + 82,430", "liquidity_and_debt"),
            ("METRIC:NET_CASH", "Net cash", 31288.0, "132,986 - 101,698", "liquidity_and_debt"),
        ]
        for metric_id, name, value, expression, category in derived:
            self.add_assertion(metric_id=metric_id, metric_name=name, category=category, unit="USD_MILLIONS", period=PERIODS["BS_CUR"], source_unit_id=balance_unit["unit_id"], evidence_start=full_start, evidence_end=full_end, value=value, reported_value_text=expression, extraction_method="DETERMINISTIC_DERIVED_FROM_10Q_COMPONENTS", calculation_expression=expression, priority_override=95)

    def extract_ecc_actuals_and_guidance(self) -> None:
        q = PERIODS["Q_CUR"]
        ecc_actuals = [
            ("UNIT:AAPL:FY2025Q3:ECC:P1372:C001", r"Our revenue of \$94 billion", "METRIC:TOTAL_NET_SALES", "Total net sales", "income_statement", "USD_MILLIONS", 94000.0, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN_CONCEPT["revenue"], "$94 billion"),
            ("UNIT:AAPL:FY2025Q3:ECC:P1372:C001", r"Products revenue was \$66\.6 billion", "METRIC:NET_SALES_PRODUCTS", "Products net sales", "income_statement", "USD_MILLIONS", 66600.0, "SEGMENT:PRODUCTS", "BUSINESS_SEGMENT", "Products", "SEGMENT:PRODUCTS", FIN_CONCEPT["revenue"], "$66.6 billion"),
            ("UNIT:AAPL:FY2025Q3:ECC:P1372:C001", r"Services revenue was \$27\.4 billion", "METRIC:NET_SALES_SERVICES", "Services net sales", "income_statement", "USD_MILLIONS", 27400.0, "SEGMENT:SERVICES", "BUSINESS_SEGMENT", "Services", "SEGMENT:SERVICES", FIN_CONCEPT["revenue"], "$27.4 billion"),
            ("UNIT:AAPL:FY2025Q3:ECC:P1372:C001", r"Company gross margin was 46\.5%", "METRIC:GROSS_MARGIN_PERCENTAGE", "Gross margin percentage", "gross_margin", "PERCENT", 46.5, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN_CONCEPT["gross_margin"], "46.5%"),
            ("UNIT:AAPL:FY2025Q3:ECC:P1372:C001", r"Products gross margin was 34\.5%", "METRIC:GROSS_MARGIN_PERCENTAGE", "Gross margin percentage", "gross_margin", "PERCENT", 34.5, "SEGMENT:PRODUCTS", "BUSINESS_SEGMENT", "Products", "SEGMENT:PRODUCTS", FIN_CONCEPT["gross_margin"], "34.5%"),
            ("UNIT:AAPL:FY2025Q3:ECC:P1372:C001", r"Services gross margin was 75\.6%", "METRIC:GROSS_MARGIN_PERCENTAGE", "Gross margin percentage", "gross_margin", "PERCENT", 75.6, "SEGMENT:SERVICES", "BUSINESS_SEGMENT", "Services", "SEGMENT:SERVICES", FIN_CONCEPT["gross_margin"], "75.6%"),
            ("UNIT:AAPL:FY2025Q3:ECC:P1372:C001", r"Operating expenses landed at \$15\.5 billion", "METRIC:TOTAL_OPERATING_EXPENSES", "Total operating expenses", "income_statement", "USD_MILLIONS", 15500.0, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN_CONCEPT["opex"], "$15.5 billion"),
            ("UNIT:AAPL:FY2025Q3:ECC:P1372:C001", r"net income at \$23\.4 billion", "METRIC:NET_INCOME", "Net income", "income_statement", "USD_MILLIONS", 23400.0, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN_CONCEPT["net_income"], "$23.4 billion"),
            ("UNIT:AAPL:FY2025Q3:ECC:P1372:C001", r"diluted earnings per share of \$1\.57", "METRIC:DILUTED_EPS", "Diluted earnings per share", "income_statement", "USD_PER_SHARE", 1.57, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN_CONCEPT["eps"], "$1.57"),
            ("UNIT:AAPL:FY2025Q3:ECC:P1372:C001", r"Operating cash flow was also strong at \$27\.9 billion", "METRIC:QUARTERLY_OPERATING_CASH_FLOW", "Quarterly operating cash flow", "cash_flow", "USD_MILLIONS", 27900.0, COMPANY_ID, "COMPANY", "Apple Inc.", COMPANY_ID, FIN_CONCEPT["ocf"], "$27.9 billion"),
            ("UNIT:AAPL:FY2025Q3:ECC:P1372:C001", r"iPhone revenue was \$44\.6 billion", "METRIC:PRODUCT_CATEGORY_NET_SALES", "Product-category net sales", "product_revenue", "USD_MILLIONS", 44600.0, "PRODUCT:IPHONE", "PRODUCT_OR_SEGMENT", "iPhone", "PRODUCT:IPHONE", FIN_CONCEPT["revenue"], "$44.6 billion"),
            ("UNIT:AAPL:FY2025Q3:ECC:P1372:C001", r"Mac revenue was \$8 billion", "METRIC:PRODUCT_CATEGORY_NET_SALES", "Product-category net sales", "product_revenue", "USD_MILLIONS", 8000.0, "PRODUCT:MAC", "PRODUCT_OR_SEGMENT", "Mac", "PRODUCT:MAC", FIN_CONCEPT["revenue"], "$8 billion"),
            ("UNIT:AAPL:FY2025Q3:ECC:P1372:C002", r"iPad revenue was \$6\.6 billion", "METRIC:PRODUCT_CATEGORY_NET_SALES", "Product-category net sales", "product_revenue", "USD_MILLIONS", 6600.0, "PRODUCT:IPAD", "PRODUCT_OR_SEGMENT", "iPad", "PRODUCT:IPAD", FIN_CONCEPT["revenue"], "$6.6 billion"),
            ("UNIT:AAPL:FY2025Q3:ECC:P1372:C002", r"Wearables, Home and Accessories revenue was \$7\.4 billion", "METRIC:PRODUCT_CATEGORY_NET_SALES", "Product-category net sales", "product_revenue", "USD_MILLIONS", 7400.0, "SEGMENT:WEARABLES_HOME_ACCESSORIES", "PRODUCT_OR_SEGMENT", "Wearables, Home and Accessories", "SEGMENT:WEARABLES_HOME_ACCESSORIES", FIN_CONCEPT["revenue"], "$7.4 billion"),
            ("UNIT:AAPL:FY2025Q3:ECC:P1372:C002", r"Our Services revenue reached an all-time high of \$27\.4 billion", "METRIC:PRODUCT_CATEGORY_NET_SALES", "Product-category net sales", "product_revenue", "USD_MILLIONS", 27400.0, "SEGMENT:SERVICES", "PRODUCT_OR_SEGMENT", "Services", "SEGMENT:SERVICES", FIN_CONCEPT["revenue"], "$27.4 billion"),
        ]
        for unit_id, pattern, metric_id, name, category, unit, value, scope_key, scope_type, scope_name, linked, concept, reported in ecc_actuals:
            self.add_narrative(unit_id=unit_id, pattern=pattern, metric_id=metric_id, metric_name=name, category=category, unit=unit, period=q, value=value, reported_value_text=reported, scope_key=scope_key, scope_type=scope_type, scope_name=scope_name, linked_scope_entity_id=linked, concept_id=concept)

        p1372c3 = "UNIT:AAPL:FY2025Q3:ECC:P1372:C003"
        balance_actuals = [
            (r"ended the quarter with \$133 billion in cash and marketable securities", "METRIC:CASH_AND_MARKETABLE_SECURITIES", "Cash and marketable securities", 133000.0, "$133 billion"),
            (r"resulting in \$102 billion in total debt", "METRIC:TOTAL_DEBT", "Total debt", 102000.0, "$102 billion"),
            (r"net cash was \$31 billion", "METRIC:NET_CASH", "Net cash", 31000.0, "$31 billion"),
        ]
        for pattern, metric_id, name, value, reported in balance_actuals:
            self.add_narrative(unit_id=p1372c3, pattern=pattern, metric_id=metric_id, metric_name=name, category="liquidity_and_debt", unit="USD_MILLIONS", period=PERIODS["BS_CUR"], value=value, reported_value_text=reported)
        self.add_narrative(unit_id=p1372c3, pattern=r"returned over \$27 billion to shareholders", metric_id="METRIC:TOTAL_CAPITAL_RETURNED", metric_name="Total capital returned to shareholders", category="capital_return", unit="USD_MILLIONS", period=q, value=27000.0, reported_value_text="over $27 billion", sign_convention="APPROXIMATE_MINIMUM", event_group="capital_return")
        self.add_narrative(unit_id=p1372c3, pattern=r"\$21 billion through open market repurchases of 104 million Apple shares", metric_id="METRIC:COMMON_STOCK_REPURCHASED", metric_name="Common stock repurchased", category="capital_return", unit="USD_MILLIONS", period=q, value=21000.0, reported_value_text="$21 billion", concept_id=FIN_CONCEPT["repurchase"], event_group="capital_return")
        self.add_narrative(unit_id=p1372c3, pattern=r"repurchases of 104 million Apple shares", metric_id="METRIC:SHARES_REPURCHASED", metric_name="Shares repurchased", category="capital_return", unit="SHARES_MILLIONS", period=q, value=104.0, reported_value_text="104 million shares", concept_id=FIN_CONCEPT["repurchase"], event_group="capital_return")
        self.add_narrative(unit_id=p1372c3, pattern=r"This included \$3\.9 billion in dividends and equivalents", metric_id="METRIC:DIVIDENDS_DECLARED", metric_name="Dividends and dividend equivalents declared", category="capital_return", unit="USD_MILLIONS", period=q, value=3900.0, reported_value_text="$3.9 billion", concept_id=FIN_CONCEPT["dividend"], event_group="capital_return")

        guidance_unit = p1372c3
        g = PERIODS["GUIDANCE_Q4"]
        self.add_narrative(unit_id=guidance_unit, pattern=r"expect our September quarter total company revenue to grow mid- to high single digits year-over-year", metric_id="METRIC:REVENUE_GROWTH_GUIDANCE", metric_name="Revenue growth guidance", category="management_guidance", unit="QUALITATIVE", period=g, value_text="mid- to high single digits year-over-year", reported_value_text="mid- to high single digits year-over-year", concept_id=FIN_CONCEPT["revenue"], scenario="MANAGEMENT_GUIDANCE", event_group="guidance")
        self.add_narrative(unit_id=guidance_unit, pattern=r"expect Services revenue to grow at a year-over-year rate similar to what we reported in the June quarter", metric_id="METRIC:SERVICES_REVENUE_GROWTH_GUIDANCE", metric_name="Services revenue growth guidance", category="management_guidance", unit="QUALITATIVE", period=g, value_text="similar to the June-quarter year-over-year rate", reported_value_text="similar to what we reported in the June quarter", scope_key="SEGMENT:SERVICES", scope_type="BUSINESS_SEGMENT", scope_name="Services", linked_scope_entity_id="SEGMENT:SERVICES", concept_id=FIN_CONCEPT["revenue"], scenario="MANAGEMENT_GUIDANCE", event_group="guidance")
        self.add_narrative(unit_id=guidance_unit, pattern=r"expect gross margin to be between 46% and 47%", metric_id="METRIC:GROSS_MARGIN_GUIDANCE", metric_name="Gross margin guidance", category="management_guidance", unit="PERCENT", period=g, value_low=46.0, value_high=47.0, reported_value_text="46% to 47%", concept_id=FIN_CONCEPT["gross_margin"], scenario="MANAGEMENT_GUIDANCE", sign_convention="RANGE", event_group="guidance")
        self.add_narrative(unit_id=guidance_unit, pattern=r"expect operating expenses to be between \$15\.6 billion and \$15\.8 billion", metric_id="METRIC:OPERATING_EXPENSE_GUIDANCE", metric_name="Operating expense guidance", category="management_guidance", unit="USD_MILLIONS", period=g, value_low=15600.0, value_high=15800.0, reported_value_text="$15.6 billion to $15.8 billion", concept_id=FIN_CONCEPT["opex"], scenario="MANAGEMENT_GUIDANCE", sign_convention="RANGE", event_group="guidance")
        self.add_narrative(unit_id=guidance_unit, pattern=r"expect OI&E to be around negative \$25 million", metric_id="METRIC:OI_AND_E_GUIDANCE", metric_name="Other income/(expense) guidance", category="management_guidance", unit="USD_MILLIONS", period=g, value=-25.0, reported_value_text="around negative $25 million", scenario="MANAGEMENT_GUIDANCE", sign_convention="APPROXIMATE", event_group="guidance")
        self.add_narrative(unit_id=guidance_unit, pattern=r"tax rate to be around 17%", metric_id="METRIC:EFFECTIVE_TAX_RATE_GUIDANCE", metric_name="Effective tax rate guidance", category="management_guidance", unit="PERCENT", period=g, value=17.0, reported_value_text="around 17%", scenario="MANAGEMENT_GUIDANCE", sign_convention="APPROXIMATE", event_group="guidance")
        self.add_narrative(unit_id=guidance_unit, pattern=r"declared a cash dividend of \$0\.26 per share", metric_id="METRIC:ANNOUNCED_QUARTERLY_DIVIDEND_PER_SHARE", metric_name="Announced quarterly cash dividend per share", category="capital_return", unit="USD_PER_SHARE", period=g, value=0.26, reported_value_text="$0.26 per share", concept_id=FIN_CONCEPT["dividend"], scenario="ANNOUNCED", event_group="capital_return")

        tariff_unit = "UNIT:AAPL:FY2025Q3:ECC:P1371:C006"
        self.add_narrative(unit_id=tariff_unit, pattern=r"For the June quarter, we incurred approximately \$800 million of tariff-related costs", metric_id="METRIC:TARIFF_COST_IMPACT_ACTUAL", metric_name="Tariff-related cost impact", category="income_statement", unit="USD_MILLIONS", period=q, value=800.0, reported_value_text="approximately $800 million", scenario="ACTUAL", sign_convention="COST_INCREASE_POSITIVE", event_group="tariff_guidance")
        self.add_narrative(unit_id=tariff_unit, pattern=r"we estimate the impact to add about \$1\.1 billion to our costs", metric_id="METRIC:TARIFF_COST_IMPACT_GUIDANCE", metric_name="Estimated tariff-related cost impact", category="management_guidance", unit="USD_MILLIONS", period=g, value=1100.0, reported_value_text="about $1.1 billion", scenario="MANAGEMENT_GUIDANCE", sign_convention="COST_INCREASE_POSITIVE", event_group="tariff_guidance")

    def canonicalize(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for assertion in self.assertions:
            period: Period = assertion["period"]
            groups[(assertion["metric_id"], assertion["scope_key"], period.key, assertion["scenario"])].append(assertion)

        nodes: list[dict[str, Any]] = []
        evidence_rows: list[dict[str, Any]] = []
        reconciliation_rows: list[dict[str, Any]] = []
        assertion_rows: list[dict[str, Any]] = []
        for key in sorted(groups):
            items = sorted(groups[key], key=lambda row: (-int(row["priority"]), row["source_document_id"], row["source_unit_id"], int(row["unit_char_start"])))
            primary = items[0]
            period: Period = primary["period"]
            attribute_id = stable_id("ATTR:AAPL", *key)
            accepted: list[dict[str, Any]] = []
            conflict_count = 0
            for index, assertion in enumerate(items):
                verdict = "PRIMARY" if index == 0 else "MATCH"
                difference = ""
                allowed = ""
                if index > 0:
                    p_value = primary["value_numeric"]
                    s_value = assertion["value_numeric"]
                    if p_value is not None and s_value is not None:
                        difference_value = abs(float(p_value) - float(s_value))
                        allowed_value = assertion_tolerance(primary, assertion, self.config)
                        difference = display_number(difference_value)
                        allowed = display_number(allowed_value)
                        verdict = "MATCH" if difference_value <= allowed_value + 1e-12 else "CONFLICT_REVIEW"
                    elif primary["value_low"] is not None or primary["value_high"] is not None:
                        verdict = "MATCH" if (primary["value_low"], primary["value_high"]) == (assertion["value_low"], assertion["value_high"]) else "CONFLICT_REVIEW"
                    else:
                        verdict = "MATCH" if primary["value_text"] == assertion["value_text"] else "CONFLICT_REVIEW"
                    reconciliation_rows.append({
                        "reconciliation_id": stable_id("RECON", attribute_id, assertion["assertion_id"]),
                        "attribute_id": attribute_id,
                        "metric_id": primary["metric_id"],
                        "scope_key": primary["scope_key"],
                        "period_key": period.key,
                        "primary_document_id": primary["source_document_id"],
                        "primary_value": display_number(primary["value_numeric"]),
                        "secondary_document_id": assertion["source_document_id"],
                        "secondary_value": display_number(assertion["value_numeric"]),
                        "unit": primary["unit"],
                        "absolute_difference": difference,
                        "allowed_tolerance": allowed,
                        "verdict": verdict,
                        "note": "Exact/within-tolerance corroboration" if verdict == "MATCH" else "Primary value retained; secondary assertion requires review",
                        "dataset_version": VERSION,
                    })
                if verdict in {"PRIMARY", "MATCH"}:
                    accepted.append(assertion)
                else:
                    conflict_count += 1

                assertion_rows.append({
                    "assertion_id": assertion["assertion_id"],
                    "canonical_attribute_id": attribute_id,
                    "metric_id": assertion["metric_id"],
                    "scope_key": assertion["scope_key"],
                    "period_key": period.key,
                    "scenario": assertion["scenario"],
                    "value_numeric": assertion["value_numeric"],
                    "value_low": assertion["value_low"],
                    "value_high": assertion["value_high"],
                    "value_text": assertion["value_text"],
                    "unit": assertion["unit"],
                    "source_document_id": assertion["source_document_id"],
                    "source_document_type": assertion["source_document_type"],
                    "source_unit_id": assertion["source_unit_id"],
                    "available_time": assertion["available_time"],
                    "unit_char_start": assertion["unit_char_start"],
                    "unit_char_end": assertion["unit_char_end"],
                    "evidence_text": assertion["evidence_text"],
                    "reconciliation_verdict": verdict,
                    "dataset_version": VERSION,
                })

            doc_ids = sorted({item["source_document_id"] for item in accepted})
            doc_types = sorted({item["source_document_type"] for item in accepted})
            available_time = min((item["available_time"] for item in accepted), key=parse_datetime)
            if primary["scenario"] == "MANAGEMENT_GUIDANCE":
                status = "MANAGEMENT_GUIDANCE_PRIMARY_SOURCE"
                confidence = 0.95
            elif conflict_count:
                status = "CONFLICT_REVIEW"
                confidence = 0.70
            elif len(doc_types) >= 2:
                status = "AUTO_VERIFIED_CROSS_SOURCE"
                confidence = 1.00
            elif primary["extraction_method"].startswith("DETERMINISTIC_DERIVED"):
                status = "DERIVED_FROM_PRIMARY_SOURCE"
                confidence = 0.95
            elif primary["source_document_type"] == "SEC_10Q":
                status = "AUTO_VERIFIED_PRIMARY_SOURCE"
                confidence = 0.99
            else:
                status = "MANAGEMENT_REPORTED_PRIMARY_SOURCE"
                confidence = 0.90

            node = {
                "attribute_id": attribute_id,
                "layer": "ATTRIBUTE",
                "node_type": "AttributeObservation",
                "company_id": COMPANY_ID,
                "quarter_id": QUARTER_ID,
                "metric_id": primary["metric_id"],
                "metric_name": primary["metric_name"],
                "metric_category": primary["category"],
                "financial_concept_id": primary["financial_concept_id"],
                "scope_key": primary["scope_key"],
                "scope_type": primary["scope_type"],
                "scope_name": primary["scope_name"],
                "linked_scope_entity_id": primary["linked_scope_entity_id"],
                "value_numeric": display_number(primary["value_numeric"]),
                "value_low": display_number(primary["value_low"]),
                "value_high": display_number(primary["value_high"]),
                "value_text": primary["value_text"],
                "unit": primary["unit"],
                "currency": primary["currency"],
                "sign_convention": primary["sign_convention"],
                "period_key": period.key,
                "period_type": period.period_type,
                "period_start": period.start,
                "period_end": period.end,
                "as_of_date": period.as_of,
                "fiscal_year": period.fiscal_year,
                "fiscal_quarter": period.fiscal_quarter,
                "comparison_role": period.comparison_role,
                "scenario": primary["scenario"],
                "accounting_basis": primary["accounting_basis"],
                "available_time_first": available_time,
                "primary_source_document_id": primary["source_document_id"],
                "primary_source_unit_id": primary["source_unit_id"],
                "source_document_count": len(doc_ids),
                "evidence_count": len(accepted),
                "supporting_document_ids_json": json.dumps(doc_ids, ensure_ascii=False),
                "calculation_expression": primary["calculation_expression"],
                "status": status,
                "confidence": f"{confidence:.2f}",
                "dataset_version": VERSION,
            }
            nodes.append(node)

            for evidence_index, assertion in enumerate(accepted):
                evidence_id = stable_id("ATTEVIDENCE", attribute_id, assertion["source_unit_id"], assertion["unit_char_start"], assertion["unit_char_end"])
                evidence_rows.append({
                    "evidence_id": evidence_id,
                    "attribute_id": attribute_id,
                    "evidence_role": "PRIMARY" if assertion is primary else "CORROBORATING",
                    "source_document_id": assertion["source_document_id"],
                    "source_document_type": assertion["source_document_type"],
                    "source_unit_id": assertion["source_unit_id"],
                    "evidence_text": assertion["evidence_text"],
                    "unit_char_start": assertion["unit_char_start"],
                    "unit_char_end": assertion["unit_char_end"],
                    "document_char_start": assertion["document_char_start"],
                    "document_char_end": assertion["document_char_end"],
                    "available_time": assertion["available_time"],
                    "reported_value_text": assertion["reported_value_text"],
                    "extraction_method": assertion["extraction_method"],
                    "provenance_locator": assertion["provenance_locator"],
                    "source_content_sha256": assertion["source_content_sha256"],
                    "dataset_version": VERSION,
                })
        return nodes, evidence_rows, reconciliation_rows, assertion_rows

    def make_edges(self, nodes: list[dict[str, Any]], evidence_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        evidence_by_attr: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in evidence_rows:
            evidence_by_attr[row["attribute_id"]].append(row)
        edges: list[dict[str, Any]] = []

        def add_edge(source: str, target: str, relation: str, evidence_ids: list[str], confidence: str, status: str) -> None:
            unique_evidence = sorted(set(evidence_ids))
            edges.append({
                "edge_id": stable_id("ATTREDGE", source, target, relation),
                "source_id": source,
                "target_id": target,
                "relation_type": relation,
                "primary_evidence_id": unique_evidence[0] if unique_evidence else "",
                "supporting_evidence_ids_json": json.dumps(unique_evidence, ensure_ascii=False),
                "confidence": confidence,
                "status": status,
                "dataset_version": VERSION,
            })

        for node in nodes:
            attribute_id = node["attribute_id"]
            evidence = evidence_by_attr[attribute_id]
            evidence_ids = [row["evidence_id"] for row in evidence]
            add_edge(COMPANY_ID, attribute_id, "HAS_ATTRIBUTE", evidence_ids, node["confidence"], node["status"])
            scope_id = node["linked_scope_entity_id"]
            if scope_id and scope_id != COMPANY_ID:
                add_edge(scope_id, attribute_id, "HAS_ATTRIBUTE", evidence_ids, node["confidence"], node["status"])
            concept_id = node["financial_concept_id"]
            if concept_id:
                add_edge(attribute_id, concept_id, "OBSERVES_FINANCIAL_CONCEPT", evidence_ids, node["confidence"], node["status"])
            by_doc: dict[str, list[str]] = defaultdict(list)
            for item in evidence:
                by_doc[item["source_document_id"]].append(item["evidence_id"])
            for document_id, doc_evidence in sorted(by_doc.items()):
                add_edge(document_id, attribute_id, "EVIDENCES_ATTRIBUTE", doc_evidence, node["confidence"], node["status"])

            group = "guidance" if node["scenario"] == "MANAGEMENT_GUIDANCE" else "actual_results"
            if node["metric_category"] == "capital_return":
                group = "capital_return"
            if node["metric_id"] == "METRIC:CAPEX_CASH_PAYMENTS":
                group = "capex"
            if node["metric_id"] == "METRIC:TARIFF_COST_IMPACT_GUIDANCE":
                group = "tariff_guidance"
            event_id = EVENT_BY_GROUP.get(group, "")
            if event_id in self.events:
                add_edge(event_id, attribute_id, "HAS_NUMERIC_EVIDENCE", evidence_ids, node["confidence"], node["status"])
        return sorted(edges, key=lambda row: row["edge_id"])

    def validate(
        self,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        evidence: list[dict[str, Any]],
        reconciliations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        node_ids = {row["attribute_id"] for row in nodes}
        evidence_ids = {row["evidence_id"] for row in evidence}
        graph_ids = node_ids | set(self.docs) | set(self.entities) | set(self.events)
        graph_as_of = parse_datetime(self.config["graph_as_of"])
        checks: dict[str, bool] = {}
        checks["unique_attribute_ids"] = len(node_ids) == len(nodes)
        checks["unique_edge_ids"] = len({row["edge_id"] for row in edges}) == len(edges)
        checks["unique_evidence_ids"] = len(evidence_ids) == len(evidence)
        checks["every_attribute_has_evidence"] = node_ids == {row["attribute_id"] for row in evidence}
        company_targets = {row["target_id"] for row in edges if row["source_id"] == COMPANY_ID and row["relation_type"] == "HAS_ATTRIBUTE"}
        checks["every_attribute_has_company_edge"] = node_ids == company_targets
        checks["all_metric_ids_defined"] = all(row["metric_id"] in self.metric_catalog for row in nodes)
        checks["no_news_formal_sources"] = all(row["source_document_type"] != "NEWS" for row in evidence)
        checks["no_future_available_time"] = all(parse_datetime(row["available_time"]) <= graph_as_of for row in evidence)
        checks["exact_evidence_offsets"] = all(
            self.units[row["source_unit_id"]]["content"][int(row["unit_char_start"]):int(row["unit_char_end"])] == row["evidence_text"]
            for row in evidence
        )
        checks["no_orphan_edge_endpoints"] = all(row["source_id"] in graph_ids and row["target_id"] in graph_ids for row in edges)
        checks["no_legacy_189_dimension_features"] = all("189" not in row["metric_id"] and "189" not in row["metric_name"] for row in nodes)
        checks["no_unexplained_unit_or_period"] = all(row["unit"] and row["period_key"] and (row["period_end"] or row["as_of_date"]) for row in nodes)
        checks["known_q3_values"] = (
            any(row["metric_id"] == "METRIC:TOTAL_NET_SALES" and row["period_key"] == "FY2025_Q3" and row["value_numeric"] == "94036" for row in nodes)
            and any(row["metric_id"] == "METRIC:NET_INCOME" and row["period_key"] == "FY2025_Q3" and row["value_numeric"] == "23434" for row in nodes)
            and any(row["metric_id"] == "METRIC:DILUTED_EPS" and row["period_key"] == "FY2025_Q3" and row["value_numeric"] == "1.57" for row in nodes)
            and any(row["metric_id"] == "METRIC:OPERATING_CASH_FLOW" and row["period_key"] == "FY2025_YTD_Q3" and row["value_numeric"] == "81754" for row in nodes)
        )
        checks["known_guidance_values"] = (
            any(row["metric_id"] == "METRIC:GROSS_MARGIN_GUIDANCE" and row["value_low"] == "46" and row["value_high"] == "47" for row in nodes)
            and any(row["metric_id"] == "METRIC:TARIFF_COST_IMPACT_GUIDANCE" and row["value_numeric"] == "1100" for row in nodes)
        )
        checks["cross_source_revenue_reconciled"] = any(
            row["metric_id"] == "METRIC:TOTAL_NET_SALES" and row["period_key"] == "FY2025_Q3" and row["verdict"] == "MATCH"
            for row in reconciliations
        )
        conflict_count = sum(row["verdict"] == "CONFLICT_REVIEW" for row in reconciliations)
        checks["no_unresolved_numeric_conflicts"] = conflict_count == 0
        return {
            "dataset_version": VERSION,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "verification_status": "VERIFIED" if all(checks.values()) else "FAILED",
            "checks": checks,
            "counts": {
                "attribute_nodes": len(nodes),
                "attribute_edges": len(edges),
                "attribute_evidence_spans": len(evidence),
                "raw_attribute_assertions": len(self.assertions),
                "metric_definitions": len(self.metric_catalog),
                "reconciliation_rows": len(reconciliations),
                "unresolved_conflicts": conflict_count,
                "news_sourced_formal_attributes": sum(row["source_document_type"] == "NEWS" for row in evidence),
            },
            "attribute_counts_by_category": dict(sorted(Counter(row["metric_category"] for row in nodes).items())),
            "attribute_counts_by_status": dict(sorted(Counter(row["status"] for row in nodes).items())),
            "attribute_counts_by_unit": dict(sorted(Counter(row["unit"] for row in nodes).items())),
            "method_notes": [
                "10-Q exact values outrank rounded earnings-call values.",
                "The earliest corroborating public time is retained as available_time_first.",
                "News numbers are excluded from formal attributes in this release.",
                "Mid-to-high-single-digit revenue guidance remains qualitative; no fabricated numeric range was introduced.",
                "Cash outflows selected as prediction features are stored as positive magnitudes with an explicit sign_convention.",
            ],
            "limitations": [
                "This is a deterministic, curated Apple-quarter baseline, not a universal XBRL parser.",
                "Rest of Asia Pacific is retained as a scope_key but has no separate Stage-2 entity node.",
                "Management guidance is forward-looking and must not be interpreted as realized performance.",
            ],
        }

    def build(self) -> dict[str, Any]:
        self.extract_sec_tables()
        self.extract_sec_dimensions_and_rates()
        self.extract_sec_narratives_and_derived()
        self.extract_ecc_actuals_and_guidance()
        nodes, evidence, reconciliations, assertions = self.canonicalize()
        nodes = sorted(nodes, key=lambda row: row["attribute_id"])
        evidence = sorted(evidence, key=lambda row: row["evidence_id"])
        reconciliations = sorted(reconciliations, key=lambda row: row["reconciliation_id"])
        assertions = sorted(assertions, key=lambda row: row["assertion_id"])
        edges = self.make_edges(nodes, evidence)
        report = self.validate(nodes, edges, evidence, reconciliations)
        if report["verification_status"] != "VERIFIED":
            failed = [name for name, passed in report["checks"].items() if not passed]
            raise RuntimeError(f"Attribute-layer quality gates failed: {failed}")

        output = self.root / self.config["output_directory"]
        node_fields = [
            "attribute_id", "layer", "node_type", "company_id", "quarter_id", "metric_id", "metric_name", "metric_category",
            "financial_concept_id", "scope_key", "scope_type", "scope_name", "linked_scope_entity_id", "value_numeric", "value_low",
            "value_high", "value_text", "unit", "currency", "sign_convention", "period_key", "period_type", "period_start", "period_end",
            "as_of_date", "fiscal_year", "fiscal_quarter", "comparison_role", "scenario", "accounting_basis", "available_time_first",
            "primary_source_document_id", "primary_source_unit_id", "source_document_count", "evidence_count", "supporting_document_ids_json",
            "calculation_expression", "status", "confidence", "dataset_version",
        ]
        edge_fields = ["edge_id", "source_id", "target_id", "relation_type", "primary_evidence_id", "supporting_evidence_ids_json", "confidence", "status", "dataset_version"]
        evidence_fields = [
            "evidence_id", "attribute_id", "evidence_role", "source_document_id", "source_document_type", "source_unit_id", "evidence_text",
            "unit_char_start", "unit_char_end", "document_char_start", "document_char_end", "available_time", "reported_value_text",
            "extraction_method", "provenance_locator", "source_content_sha256", "dataset_version",
        ]
        metric_fields = ["metric_id", "metric_name", "category", "canonical_unit", "financial_concept_id", "description", "sign_convention", "source_priority", "included_reason", "dataset_version"]
        reconciliation_fields = [
            "reconciliation_id", "attribute_id", "metric_id", "scope_key", "period_key", "primary_document_id", "primary_value",
            "secondary_document_id", "secondary_value", "unit", "absolute_difference", "allowed_tolerance", "verdict", "note", "dataset_version",
        ]
        write_csv(output / "attribute_nodes.csv", nodes, node_fields)
        write_csv(output / "attribute_edges.csv", edges, edge_fields)
        write_csv(output / "attribute_evidence_spans.csv", evidence, evidence_fields)
        write_csv(output / "metric_dictionary.csv", sorted(self.metric_catalog.values(), key=lambda row: row["metric_id"]), metric_fields)
        write_csv(output / "reconciliation_report.csv", reconciliations, reconciliation_fields)
        write_jsonl(output / "attribute_assertions.jsonl", assertions)
        write_json(output / "stage3_quality_report.json", report)

        input_paths = [self.root / value for value in self.config["inputs"].values()]
        output_paths = [
            output / "attribute_nodes.csv", output / "attribute_edges.csv", output / "attribute_evidence_spans.csv",
            output / "metric_dictionary.csv", output / "reconciliation_report.csv", output / "attribute_assertions.jsonl",
            output / "stage3_quality_report.json",
        ]
        manifest = {
            "dataset_version": VERSION,
            "generated_at": report["generated_at"],
            "builder": str(Path(__file__).resolve()),
            "builder_sha256": sha256_file(Path(__file__).resolve()),
            "config": str((self.root / "00_配置与说明" / "attribute_layer_config.json").resolve()),
            "inputs": [{"path": str(path.resolve()), "sha256": sha256_file(path)} for path in input_paths],
            "outputs": [{"path": str(path.resolve()), "sha256": sha256_file(path)} for path in output_paths],
        }
        write_json(output / "source_manifest.json", manifest)
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    report = AttributeBuilder(args.project_root.resolve(), config).build()
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
