#!/usr/bin/env python3
"""Build the evidence-grounded NVIDIA FY2025 Q2 QuadGraph attribute layer."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VERSION = "nvidia_fy2025_q2_attribute_layer_v1.0"
COMPANY_ID = "COMPANY:NVDA"
QUARTER_ID = "NVIDIA_FY2025_Q2"
SEC_ID = "DOC:NVDA:FY2025Q2:10Q"
ECC_ID = "DOC:NVDA:FY2025Q2:ECC"

PERIODS = {
    "Q_CUR": dict(key="FY2025_Q2", kind="DURATION", start="2024-04-29", end="2024-07-28", asof="", fy="2025", fq="Q2", role="CURRENT"),
    "Q_PRI": dict(key="FY2024_Q2_COMPARATIVE", kind="DURATION", start="2023-05-01", end="2023-07-30", asof="", fy="2024", fq="Q2", role="COMPARATIVE"),
    "YTD_CUR": dict(key="FY2025_YTD_Q2", kind="DURATION", start="2024-01-29", end="2024-07-28", asof="", fy="2025", fq="YTD_Q2", role="CURRENT"),
    "YTD_PRI": dict(key="FY2024_YTD_Q2_COMPARATIVE", kind="DURATION", start="2023-01-30", end="2023-07-30", asof="", fy="2024", fq="YTD_Q2", role="COMPARATIVE"),
    "BS_CUR": dict(key="2024-07-28_INSTANT", kind="INSTANT", start="", end="", asof="2024-07-28", fy="2025", fq="Q2", role="CURRENT"),
    "BS_PRI": dict(key="2024-01-28_COMPARATIVE_INSTANT", kind="INSTANT", start="", end="", asof="2024-01-28", fy="2024", fq="FY_END", role="COMPARATIVE"),
    "GUIDE": dict(key="FY2025_Q3_GUIDANCE", kind="GUIDANCE", start="2024-07-29", end="2024-10-27", asof="", fy="2025", fq="Q3", role="FORWARD_LOOKING"),
}

CONCEPTS = {
    "revenue": "FIN:REVENUE", "net_income": "FIN:NET_INCOME", "eps": "FIN:EPS",
    "gross_margin": "FIN:GROSS_MARGIN", "opex": "FIN:OPERATING_EXPENSES",
    "rd": "FIN:R_AND_D", "op_income": "FIN:OPERATING_INCOME",
    "ocf": "FIN:CASH_FLOW_OPERATIONS", "capex": "FIN:CAPEX",
    "repurchase": "FIN:SHARE_REPURCHASE", "dividend": "FIN:DIVIDEND",
    "inventory": "FIN:INVENTORY",
}

NODE_FIELDS = ["attribute_id","layer","node_type","company_id","quarter_id","metric_id","metric_name","metric_category","financial_concept_id","scope_key","scope_type","scope_name","linked_scope_entity_id","value_numeric","value_low","value_high","value_text","unit","currency","sign_convention","period_key","period_type","period_start","period_end","as_of_date","fiscal_year","fiscal_quarter","comparison_role","scenario","accounting_basis","available_time_first","primary_source_document_id","primary_source_unit_id","source_document_count","evidence_count","supporting_document_ids_json","calculation_expression","status","confidence","dataset_version"]
EDGE_FIELDS = ["edge_id","source_id","target_id","relation_type","primary_evidence_id","supporting_evidence_ids_json","confidence","status","dataset_version"]
EVID_FIELDS = ["evidence_id","attribute_id","evidence_role","source_document_id","source_document_type","source_unit_id","evidence_text","unit_char_start","unit_char_end","document_char_start","document_char_end","available_time","reported_value_text","extraction_method","provenance_locator","source_content_sha256","dataset_version"]


def sid(prefix: str, *parts: Any) -> str:
    raw = "\u241f".join(str(x) for x in parts)
    return f"{prefix}:{hashlib.sha256(raw.encode()).hexdigest()[:20]}"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows([{k: r.get(k, "") for k in fields} for r in rows])


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def num(text: str) -> float:
    s = text.strip(); neg = s.startswith("(") or s.startswith("-")
    s = re.sub(r"[$,%()\s]", "", s).replace(",", "")
    return -abs(float(s)) if neg else float(s)


def show(v: float | None) -> str:
    if v is None: return ""
    return str(int(v)) if float(v).is_integer() else (f"{v:.6f}".rstrip("0").rstrip("."))


def iso(value: str) -> str:
    raw = value.strip().replace("Z", "+00:00")
    try: dt = datetime.fromisoformat(raw)
    except ValueError: dt = datetime.strptime(raw, "%Y-%m-%d")
    if dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Builder:
    def __init__(self, root: Path, config: dict[str, Any]):
        self.root, self.cfg = root, config
        self.docs = {r["node_id"]: r for r in read_jsonl(root / config["inputs"]["document_nodes"])}
        self.units = {r["unit_id"]: r for r in read_jsonl(root / config["inputs"]["extraction_units"])}
        self.entities = {r["entity_id"]: r for r in read_csv(root / config["inputs"]["entity_nodes"])}
        self.events = {r["event_id"]: r for r in read_csv(root / config["inputs"]["event_nodes"])}
        self.assertions: list[dict[str, Any]] = []
        self.metrics: dict[str, dict[str, Any]] = {}

    def evidence(self, unit_id: str, pattern: str) -> tuple[dict[str, Any], re.Match[str]]:
        u = self.units[unit_id]
        m = re.search(pattern, u["content"], re.I | re.M | re.S)
        if not m: raise ValueError(f"Evidence not found in {unit_id}: {pattern}")
        return u, m

    def add(self, *, metric: str, name: str, category: str, unit: str, period: str,
            unit_id: str, pattern: str, value: float | None = None,
            low: float | None = None, high: float | None = None, text: str = "",
            reported: str = "", scope: str = COMPANY_ID, scope_type: str = "COMPANY",
            scope_name: str = "NVIDIA Corporation", concept: str = "",
            scenario: str = "ACTUAL", sign: str = "AS_REPORTED", priority: int = 100,
            method: str = "DETERMINISTIC_EVIDENCE_EXTRACTION") -> None:
        u, m = self.evidence(unit_id, pattern)
        doc = self.docs[u["source_document_id"]]
        assertion_id = sid("ASSERTION", metric, scope, PERIODS[period]["key"], scenario, unit_id, m.start())
        self.metrics[metric] = {
            "metric_id": metric, "metric_name": name, "category": category, "canonical_unit": unit,
            "financial_concept_id": concept, "description": name, "sign_convention": sign,
            "source_priority": "SEC_10Q > EARNINGS_CALL > NEWS_EXCLUDED",
            "included_reason": "Objective reported value or explicit management guidance", "dataset_version": VERSION,
        }
        self.assertions.append({
            "assertion_id": assertion_id, "metric_id": metric, "metric_name": name, "category": category,
            "unit": unit, "period": period, "source_unit_id": unit_id, "source_document_id": u["source_document_id"],
            "source_document_type": u["document_type"], "evidence_text": m.group(0), "start": m.start(), "end": m.end(),
            "document_start": int(u["document_char_start"]) + m.start(), "document_end": int(u["document_char_start"]) + m.end(),
            "available_time": iso(u["available_time"]), "reported": reported or m.group(0), "value": value,
            "low": low, "high": high, "text": text, "scope": scope, "scope_type": scope_type,
            "scope_name": scope_name, "concept": concept, "scenario": scenario, "sign": sign,
            "priority": priority, "method": method, "provenance": u["provenance_locator"],
            "source_sha": u["content_sha256"],
        })

    def add_table(self, unit_id: str, label: str, occurrence: int, metric: str, name: str,
                  category: str, unit: str, periods: list[str], indices: list[int], concept: str = "",
                  sign: str = "AS_REPORTED") -> None:
        u = self.units[unit_id]
        matches = list(re.finditer(rf"(?m)^{re.escape(label)}(?:\s+.*)?$", u["content"]))
        if len(matches) <= occurrence: raise ValueError(f"Missing row {label} occurrence {occurrence}")
        line = matches[occurrence].group(0)
        tokens = [m.group(0).strip() for m in re.finditer(r"(?:\(\s*)?\$?\s*-?\d[\d,]*(?:\.\d+)?\s*%?\s*\)?", line[len(label):])]
        vals = [num(x) for x in tokens]
        for p, i in zip(periods, indices):
            v = vals[i]
            if sign == "OUTFLOW_POSITIVE_MAGNITUDE": v = abs(v)
            self.add(metric=metric, name=name, category=category, unit=unit, period=p, unit_id=unit_id,
                     pattern=re.escape(line), value=v, reported=tokens[i], concept=concept, sign=sign)

    def sec_tables(self) -> None:
        p3 = "UNIT:MSFT:FY2025Q3:10Q:P003:C001"
        allp, idx = ["Q_CUR","Q_PRI","YTD_CUR","YTD_PRI"], [0,1,2,3]
        specs = [
            ("Product",0,"METRIC:PRODUCT_REVENUE","Product revenue","income_statement","USD_MILLIONS",CONCEPTS["revenue"]),
            ("Service and other",0,"METRIC:SERVICE_OTHER_REVENUE","Service and other revenue","income_statement","USD_MILLIONS",CONCEPTS["revenue"]),
            ("Total revenue",0,"METRIC:TOTAL_REVENUE","Total revenue","income_statement","USD_MILLIONS",CONCEPTS["revenue"]),
            ("Product",1,"METRIC:PRODUCT_COST_OF_REVENUE","Product cost of revenue","income_statement","USD_MILLIONS",""),
            ("Service and other",1,"METRIC:SERVICE_OTHER_COST_OF_REVENUE","Service and other cost of revenue","income_statement","USD_MILLIONS",""),
            ("Total cost of revenue",0,"METRIC:TOTAL_COST_OF_REVENUE","Total cost of revenue","income_statement","USD_MILLIONS",""),
            ("Gross margin",0,"METRIC:GROSS_MARGIN_DOLLARS","Gross margin","income_statement","USD_MILLIONS",CONCEPTS["gross_margin"]),
            ("Research and development",0,"METRIC:R_AND_D_EXPENSE","Research and development expense","income_statement","USD_MILLIONS",CONCEPTS["rd"]),
            ("Sales and marketing",0,"METRIC:SALES_MARKETING_EXPENSE","Sales and marketing expense","income_statement","USD_MILLIONS",CONCEPTS["opex"]),
            ("General and administrative",0,"METRIC:G_AND_A_EXPENSE","General and administrative expense","income_statement","USD_MILLIONS",CONCEPTS["opex"]),
            ("Operating income",0,"METRIC:OPERATING_INCOME","Operating income","income_statement","USD_MILLIONS",CONCEPTS["op_income"]),
            ("Other expense, net",0,"METRIC:OTHER_EXPENSE_NET","Other expense, net","income_statement","USD_MILLIONS",""),
            ("Income before income taxes",0,"METRIC:PRETAX_INCOME","Income before income taxes","income_statement","USD_MILLIONS",""),
            ("Provision for income taxes",0,"METRIC:INCOME_TAX_PROVISION","Provision for income taxes","income_statement","USD_MILLIONS",""),
            ("Net income",0,"METRIC:NET_INCOME","Net income","income_statement","USD_MILLIONS",CONCEPTS["net_income"]),
            ("Basic",0,"METRIC:BASIC_EPS","Basic earnings per share","income_statement","USD_PER_SHARE",CONCEPTS["eps"]),
            ("Diluted",0,"METRIC:DILUTED_EPS","Diluted earnings per share","income_statement","USD_PER_SHARE",CONCEPTS["eps"]),
            ("Basic",1,"METRIC:WEIGHTED_AVERAGE_SHARES_BASIC","Weighted average shares - basic","income_statement","SHARES_MILLIONS",""),
            ("Diluted",1,"METRIC:WEIGHTED_AVERAGE_SHARES_DILUTED","Weighted average shares - diluted","income_statement","SHARES_MILLIONS",""),
        ]
        for label,occ,metric,name,category,unit,concept in specs:
            self.add_table(p3,label,occ,metric,name,category,unit,allp,idx,concept)

        p5 = "UNIT:MSFT:FY2025Q3:10Q:P005:C001"
        bs = [
            ("Cash and cash equivalents",0,"CASH_AND_CASH_EQUIVALENTS"),("Short-term investments",0,"SHORT_TERM_INVESTMENTS"),
            ("Total cash, cash equivalents, and short-term investments",0,"CASH_AND_SHORT_TERM_INVESTMENTS"),
            ("Accounts receivable, net of allowance for doubtful accounts of $695 and $830",0,"ACCOUNTS_RECEIVABLE"),
            ("Inventories",0,"INVENTORIES"),("Other current assets",0,"OTHER_CURRENT_ASSETS"),
            ("Total current assets",0,"TOTAL_CURRENT_ASSETS"),("Property and equipment, net of accumulated depreciation of $87,074 and $76,421",0,"PROPERTY_EQUIPMENT_NET"),
            ("Operating lease right-of-use assets",0,"OPERATING_LEASE_ROU_ASSETS"),("Equity and other investments",0,"EQUITY_OTHER_INVESTMENTS"),
            ("Goodwill",0,"GOODWILL"),("Intangible assets, net",0,"INTANGIBLE_ASSETS_NET"),("Other long-term assets",0,"OTHER_LONG_TERM_ASSETS"),
            ("Total assets",0,"TOTAL_ASSETS"),("Accounts payable",0,"ACCOUNTS_PAYABLE"),("Short-term debt",0,"SHORT_TERM_DEBT"),
            ("Current portion of long-term debt",0,"CURRENT_LONG_TERM_DEBT"),("Accrued compensation",0,"ACCRUED_COMPENSATION"),
            ("Short-term income taxes",0,"SHORT_TERM_INCOME_TAXES"),("Short-term unearned revenue",0,"SHORT_TERM_UNEARNED_REVENUE"),
            ("Other current liabilities",0,"OTHER_CURRENT_LIABILITIES"),("Total current liabilities",0,"TOTAL_CURRENT_LIABILITIES"),
            ("Long-term debt",0,"LONG_TERM_DEBT"),("Long-term income taxes",0,"LONG_TERM_INCOME_TAXES"),
            ("Long-term unearned revenue",0,"LONG_TERM_UNEARNED_REVENUE"),("Deferred income taxes",0,"DEFERRED_INCOME_TAXES"),
            ("Operating lease liabilities",0,"OPERATING_LEASE_LIABILITIES"),("Other long-term liabilities",0,"OTHER_LONG_TERM_LIABILITIES"),
            ("Total liabilities",0,"TOTAL_LIABILITIES"),("Retained earnings",0,"RETAINED_EARNINGS"),
            ("Accumulated other comprehensive loss",0,"ACCUMULATED_OTHER_COMPREHENSIVE_LOSS"),
            ("Total stockholders’ equity",0,"TOTAL_STOCKHOLDERS_EQUITY"),
        ]
        for label, occ, code in bs:
            self.add_table(p5,label,occ,f"METRIC:{code}",code.replace("_"," ").title(),"balance_sheet","USD_MILLIONS",["BS_CUR","BS_PRI"],[0,1])

        p6 = "UNIT:MSFT:FY2025Q3:10Q:P006:C001"
        cash = [
            ("Net cash from operations","NET_CASH_FROM_OPERATIONS","Net cash from operations",CONCEPTS["ocf"],"AS_REPORTED"),
            ("Common stock repurchased","COMMON_STOCK_REPURCHASED","Common stock repurchased",CONCEPTS["repurchase"],"OUTFLOW_POSITIVE_MAGNITUDE"),
            ("Common stock cash dividends paid","CASH_DIVIDENDS_PAID","Cash dividends paid",CONCEPTS["dividend"],"OUTFLOW_POSITIVE_MAGNITUDE"),
            ("Net cash used in financing","NET_CASH_FINANCING","Net cash used in financing","","OUTFLOW_POSITIVE_MAGNITUDE"),
            ("Additions to property and equipment","CAPEX_CASH_PAYMENTS","Capital expenditure cash payments",CONCEPTS["capex"],"OUTFLOW_POSITIVE_MAGNITUDE"),
            ("Purchases of investments","PURCHASES_OF_INVESTMENTS","Purchases of investments","","OUTFLOW_POSITIVE_MAGNITUDE"),
            ("Maturities of investments","MATURITIES_OF_INVESTMENTS","Maturities of investments","","AS_REPORTED"),
            ("Sales of investments","SALES_OF_INVESTMENTS","Sales of investments","","AS_REPORTED"),
            ("Net cash used in investing","NET_CASH_INVESTING","Net cash used in investing","","OUTFLOW_POSITIVE_MAGNITUDE"),
            ("Net change in cash and cash equivalents","NET_CHANGE_IN_CASH","Net change in cash and cash equivalents","","AS_REPORTED"),
            ("Cash and cash equivalents, end of period","ENDING_CASH","Ending cash and cash equivalents","","AS_REPORTED"),
        ]
        for label, code, name, concept, sign in cash:
            self.add_table(p6,label,0,f"METRIC:{code}",name,"cash_flow","USD_MILLIONS",allp,idx,concept,sign)

    def ecc(self) -> None:
        q = "Q_CUR"
        actuals = [
            ("C001",r"revenue was \$70\.1 billion","TOTAL_REVENUE","Total revenue","income_statement","USD_MILLIONS",70100,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["revenue"],"$70.1 billion"),
            ("C001",r"earnings per share was \$3\.46","DILUTED_EPS","Diluted earnings per share","income_statement","USD_PER_SHARE",3.46,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["eps"],"$3.46"),
            ("C001",r"Commercial remaining performance obligation increased to \$315 billion","COMMERCIAL_RPO","Commercial remaining performance obligation","operating_metric","USD_MILLIONS",315000,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["rpo"],"$315 billion"),
            ("C001",r"Microsoft Cloud revenue was \$42\.4 billion","MICROSOFT_CLOUD_REVENUE","Microsoft Cloud revenue","segment_actual","USD_MILLIONS",42400,"SEGMENT:MICROSOFT_CLOUD","BUSINESS_SEGMENT","Microsoft Cloud",CONCEPTS["revenue"],"$42.4 billion"),
            ("C001",r"Microsoft Cloud gross margin percentage was 69%","MICROSOFT_CLOUD_GROSS_MARGIN_PERCENT","Microsoft Cloud gross margin percentage","segment_actual","PERCENT",69,"SEGMENT:MICROSOFT_CLOUD","BUSINESS_SEGMENT","Microsoft Cloud",CONCEPTS["gross_margin"],"69%"),
            ("C001",r"Company gross margin percentage was also 69%","COMPANY_GROSS_MARGIN_PERCENT","Company gross margin percentage","income_statement","PERCENT",69,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["gross_margin"],"69%"),
            ("C002",r"Revenue from Productivity and Business Processes was \$29\.9 billion","PBP_REVENUE","Productivity and Business Processes revenue","segment_actual","USD_MILLIONS",29900,"SEGMENT:PRODUCTIVITY_BUSINESS_PROCESSES","BUSINESS_SEGMENT","Productivity and Business Processes",CONCEPTS["revenue"],"$29.9 billion"),
            ("C003",r"Revenue was \$26\.8 billion and grew 21%","INTELLIGENT_CLOUD_REVENUE","Intelligent Cloud revenue","segment_actual","USD_MILLIONS",26800,"SEGMENT:INTELLIGENT_CLOUD","BUSINESS_SEGMENT","Intelligent Cloud",CONCEPTS["revenue"],"$26.8 billion"),
            ("C003",r"Revenue was \$13\.4 billion and grew 6%","MORE_PERSONAL_COMPUTING_REVENUE","More Personal Computing revenue","segment_actual","USD_MILLIONS",13400,"SEGMENT:MORE_PERSONAL_COMPUTING","BUSINESS_SEGMENT","More Personal Computing",CONCEPTS["revenue"],"$13.4 billion"),
            ("C003",r"Azure and other cloud services, revenue grew 33%","AZURE_REVENUE_GROWTH","Azure and other cloud services revenue growth","growth_rate","PERCENT",33,"PRODUCT:AZURE","PRODUCT","Microsoft Azure",CONCEPTS["revenue"],"33%"),
            ("C003",r"including 16 points from AI services","AZURE_AI_GROWTH_CONTRIBUTION","Azure growth contribution from AI services","growth_rate","PERCENT",16,"PRODUCT:AZURE","PRODUCT","Microsoft Azure",CONCEPTS["revenue"],"16 points"),
            ("C004",r"Capital expenditures, including finance leases were \$21\.4 billion","CAPEX_INCLUDING_FINANCE_LEASES","Capital expenditures including finance leases","capital_investment","USD_MILLIONS",21400,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["capex"],"$21.4 billion"),
            ("C004",r"Cash paid for PP&E was \$16\.7 billion","CAPEX_CASH_PAYMENTS","Capital expenditure cash payments","cash_flow","USD_MILLIONS",16700,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["capex"],"$16.7 billion"),
            ("C004",r"Cash flow from operations was \$37 billion","NET_CASH_FROM_OPERATIONS","Net cash from operations","cash_flow","USD_MILLIONS",37000,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["ocf"],"$37 billion"),
            ("C004",r"free cash flow was \$20\.3 billion","FREE_CASH_FLOW","Free cash flow","cash_flow","USD_MILLIONS",20300,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["fcf"],"$20.3 billion"),
            ("C004",r"returned \$9\.7 billion to shareholders","TOTAL_CAPITAL_RETURNED","Total capital returned to shareholders","capital_return","USD_MILLIONS",9700,COMPANY_ID,"COMPANY","Microsoft Corporation","","$9.7 billion"),
        ]
        for c,pat,code,name,cat,unit,val,scope,stype,sname,concept,reported in actuals:
            self.add(metric=f"METRIC:{code}",name=name,category=cat,unit=unit,period=q,unit_id=f"UNIT:MSFT:FY2025Q3:ECC:P0916:{c}",pattern=pat,value=val,reported=reported,scope=scope,scope_type=stype,scope_name=sname,concept=concept,priority=80)

        guides = [
            ("C005",r"Microsoft Cloud gross margin percentage should be roughly 67%","CLOUD_GROSS_MARGIN_GUIDANCE","Microsoft Cloud gross margin guidance","PERCENT",67,None,None,"", "SEGMENT:MICROSOFT_CLOUD","BUSINESS_SEGMENT","Microsoft Cloud",CONCEPTS["gross_margin"],"roughly 67%","APPROXIMATE"),
            ("C005",r"USD 32\.05 billion to USD 32\.35 billion","PBP_REVENUE_GUIDANCE","Productivity and Business Processes revenue guidance","USD_MILLIONS",None,32050,32350,"","SEGMENT:PRODUCTIVITY_BUSINESS_PROCESSES","BUSINESS_SEGMENT","Productivity and Business Processes",CONCEPTS["revenue"],"USD 32.05 billion to USD 32.35 billion","RANGE"),
            ("C006",r"USD 28\.75 billion to USD 29\.05 billion","INTELLIGENT_CLOUD_REVENUE_GUIDANCE","Intelligent Cloud revenue guidance","USD_MILLIONS",None,28750,29050,"","SEGMENT:INTELLIGENT_CLOUD","BUSINESS_SEGMENT","Intelligent Cloud",CONCEPTS["revenue"],"USD 28.75 billion to USD 29.05 billion","RANGE"),
            ("C006",r"Q4 revenue growth to be between 34% and 35% in constant currency","AZURE_REVENUE_GROWTH_GUIDANCE","Azure revenue growth guidance","PERCENT",None,34,35,"","PRODUCT:AZURE","PRODUCT","Microsoft Azure",CONCEPTS["revenue"],"34% to 35%","RANGE"),
            ("C006",r"USD 12\.35 billion to USD 12\.85 billion","MPC_REVENUE_GUIDANCE","More Personal Computing revenue guidance","USD_MILLIONS",None,12350,12850,"","SEGMENT:MORE_PERSONAL_COMPUTING","BUSINESS_SEGMENT","More Personal Computing",CONCEPTS["revenue"],"USD 12.35 billion to USD 12.85 billion","RANGE"),
            ("C007",r"COGS of USD 23\.6 billion to USD 23\.8 billion","COGS_GUIDANCE","Cost of revenue guidance","USD_MILLIONS",None,23600,23800,"",COMPANY_ID,"COMPANY","Microsoft Corporation","","USD 23.6 billion to USD 23.8 billion","RANGE"),
            ("C007",r"operating expense of USD 18 billion to USD 18\.1 billion","OPERATING_EXPENSE_GUIDANCE","Operating expense guidance","USD_MILLIONS",None,18000,18100,"",COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["opex"],"USD 18 billion to USD 18.1 billion","RANGE"),
            ("C007",r"Other income and expense is expected to be roughly negative \$1\.2 billion","OTHER_INCOME_EXPENSE_GUIDANCE","Other income and expense guidance","USD_MILLIONS",-1200,None,None,"",COMPANY_ID,"COMPANY","Microsoft Corporation","","roughly negative $1.2 billion","APPROXIMATE"),
            ("C007",r"Q4 effective tax rate to be approximately 19%","EFFECTIVE_TAX_RATE_GUIDANCE","Effective tax rate guidance","PERCENT",19,None,None,"",COMPANY_ID,"COMPANY","Microsoft Corporation","","approximately 19%","APPROXIMATE"),
            ("C005",r"expect Q4 capital expenditures to increase on a sequential basis","CAPEX_LEVEL_GUIDANCE","Capital expenditure level guidance","QUALITATIVE",None,None,None,"increase sequentially in FY2025 Q4",COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["capex"],"increase on a sequential basis","QUALITATIVE"),
        ]
        for c,pat,code,name,unit,val,lo,hi,text,scope,stype,sname,concept,reported,sign in guides:
            self.add(metric=f"METRIC:{code}",name=name,category="management_guidance",unit=unit,period="GUIDE",unit_id=f"UNIT:MSFT:FY2025Q3:ECC:P0916:{c}",pattern=pat,value=val,low=lo,high=hi,text=text,reported=reported,scope=scope,scope_type=stype,scope_name=sname,concept=concept,scenario="MANAGEMENT_GUIDANCE",sign=sign,priority=80)

    def sec_tables_nvidia(self) -> None:
        """Extract NVIDIA's primary financial statements and segment tables."""
        p3 = "UNIT:NVDA:FY2025Q2:10Q:P003:C001"
        allp, idx = ["Q_CUR", "Q_PRI", "YTD_CUR", "YTD_PRI"], [0, 1, 2, 3]
        income_specs = [
            ("Revenue", 0, "TOTAL_REVENUE", "Total revenue", CONCEPTS["revenue"], "USD_MILLIONS"),
            ("Cost of revenue", 0, "COST_OF_REVENUE", "Cost of revenue", "", "USD_MILLIONS"),
            ("Gross proﬁt", 0, "GROSS_PROFIT", "Gross profit", CONCEPTS["gross_margin"], "USD_MILLIONS"),
            ("Research and development", 0, "R_AND_D_EXPENSE", "Research and development expense", CONCEPTS["rd"], "USD_MILLIONS"),
            ("Sales, general and administrative", 0, "SALES_G_AND_A_EXPENSE", "Sales, general and administrative expense", CONCEPTS["opex"], "USD_MILLIONS"),
            ("Total operating expenses", 0, "TOTAL_OPERATING_EXPENSES", "Total operating expenses", CONCEPTS["opex"], "USD_MILLIONS"),
            ("Operating income", 0, "OPERATING_INCOME", "Operating income", CONCEPTS["op_income"], "USD_MILLIONS"),
            ("Interest income", 0, "INTEREST_INCOME", "Interest income", "", "USD_MILLIONS"),
            ("Interest expense", 0, "INTEREST_EXPENSE", "Interest expense", "", "USD_MILLIONS"),
            ("Other, net", 0, "OTHER_NET", "Other, net", "", "USD_MILLIONS"),
            ("Other income (expense), net", 0, "OTHER_INCOME_EXPENSE_NET", "Other income (expense), net", "", "USD_MILLIONS"),
            ("Income before income tax", 0, "PRETAX_INCOME", "Income before income tax", "", "USD_MILLIONS"),
            ("Income tax expense", 0, "INCOME_TAX_EXPENSE", "Income tax expense", "", "USD_MILLIONS"),
            ("Net income", 0, "NET_INCOME", "Net income", CONCEPTS["net_income"], "USD_MILLIONS"),
            ("Basic", 0, "BASIC_EPS", "Basic earnings per share", CONCEPTS["eps"], "USD_PER_SHARE"),
            ("Diluted", 0, "DILUTED_EPS", "Diluted earnings per share", CONCEPTS["eps"], "USD_PER_SHARE"),
            ("Basic", 1, "WEIGHTED_AVERAGE_SHARES_BASIC", "Weighted average shares - basic", "", "SHARES_MILLIONS"),
            ("Diluted", 1, "WEIGHTED_AVERAGE_SHARES_DILUTED", "Weighted average shares - diluted", "", "SHARES_MILLIONS"),
        ]
        for label, occurrence, code, name, concept, unit in income_specs:
            self.add_table(p3, label, occurrence, f"METRIC:{code}", name, "income_statement", unit, allp, idx, concept)

        p5 = "UNIT:NVDA:FY2025Q2:10Q:P005:C001"
        balance_specs = [
            ("Cash and cash equivalents", "CASH_AND_CASH_EQUIVALENTS"),
            ("Marketable securities", "MARKETABLE_SECURITIES"),
            ("Accounts receivable, net", "ACCOUNTS_RECEIVABLE_NET"),
            ("Inventories", "INVENTORIES"),
            ("Prepaid expenses and other current assets", "PREPAID_AND_OTHER_CURRENT_ASSETS"),
            ("Total current assets", "TOTAL_CURRENT_ASSETS"),
            ("Property and equipment, net", "PROPERTY_AND_EQUIPMENT_NET"),
            ("Operating lease assets", "OPERATING_LEASE_ASSETS"),
            ("Goodwill", "GOODWILL"),
            ("Intangible assets, net", "INTANGIBLE_ASSETS_NET"),
            ("Deferred income tax assets", "DEFERRED_TAX_ASSETS"),
            ("Other assets", "OTHER_ASSETS"),
            ("Total assets", "TOTAL_ASSETS"),
            ("Accounts payable", "ACCOUNTS_PAYABLE"),
            ("Accrued and other current liabilities", "ACCRUED_AND_OTHER_CURRENT_LIABILITIES"),
            ("Total current liabilities", "TOTAL_CURRENT_LIABILITIES"),
            ("Long-term debt", "LONG_TERM_DEBT"),
            ("Long-term operating lease liabilities", "LONG_TERM_OPERATING_LEASE_LIABILITIES"),
            ("Other long-term liabilities", "OTHER_LONG_TERM_LIABILITIES"),
            ("Total liabilities", "TOTAL_LIABILITIES"),
            ("Additional paid-in capital", "ADDITIONAL_PAID_IN_CAPITAL"),
            ("Retained earnings", "RETAINED_EARNINGS"),
            ("Total shareholders' equity", "TOTAL_SHAREHOLDERS_EQUITY"),
        ]
        for label, code in balance_specs:
            concept = CONCEPTS["inventory"] if code == "INVENTORIES" else ""
            self.add_table(p5, label, 0, f"METRIC:{code}", code.replace("_", " ").title(), "balance_sheet", "USD_MILLIONS", ["BS_CUR", "BS_PRI"], [0, 1], concept)

        p8 = "UNIT:NVDA:FY2025Q2:10Q:P008:C001"
        cash_specs = [
            ("Net cash provided by operating activities", "NET_CASH_FROM_OPERATIONS", "Net cash provided by operating activities", CONCEPTS["ocf"], "AS_REPORTED"),
            ("Proceeds from maturities of marketable securities", "MARKETABLE_SECURITIES_MATURITIES", "Proceeds from maturities of marketable securities", "", "AS_REPORTED"),
            ("Purchases of marketable securities", "MARKETABLE_SECURITIES_PURCHASES", "Purchases of marketable securities", "", "OUTFLOW_POSITIVE_MAGNITUDE"),
            ("Purchases related to property and equipment and intangible assets", "CAPEX_CASH_PAYMENTS", "Purchases of property, equipment and intangibles", CONCEPTS["capex"], "OUTFLOW_POSITIVE_MAGNITUDE"),
            ("Acquisitions, net of cash acquired", "ACQUISITIONS_NET_OF_CASH", "Acquisitions, net of cash acquired", "", "OUTFLOW_POSITIVE_MAGNITUDE"),
            ("Purchases of investments in non-aﬃliated entities", "NONAFFILIATED_INVESTMENT_PURCHASES", "Purchases of investments in non-affiliated entities", "", "OUTFLOW_POSITIVE_MAGNITUDE"),
            ("Net cash used in investing activities", "NET_CASH_INVESTING", "Net cash used in investing activities", "", "OUTFLOW_POSITIVE_MAGNITUDE"),
            ("Payments related to repurchases of common stock", "COMMON_STOCK_REPURCHASED", "Payments for common-stock repurchases", CONCEPTS["repurchase"], "OUTFLOW_POSITIVE_MAGNITUDE"),
            ("Dividends paid", "CASH_DIVIDENDS_PAID", "Cash dividends paid", CONCEPTS["dividend"], "OUTFLOW_POSITIVE_MAGNITUDE"),
            ("Net cash used in ﬁnancing activities", "NET_CASH_FINANCING", "Net cash used in financing activities", "", "OUTFLOW_POSITIVE_MAGNITUDE"),
            ("Change in cash, cash equivalents, and restricted cash", "NET_CHANGE_IN_CASH", "Change in cash, cash equivalents and restricted cash", "", "AS_REPORTED"),
            ("Cash, cash equivalents, and restricted cash at end of period", "ENDING_CASH_RESTRICTED", "Ending cash, cash equivalents and restricted cash", "", "AS_REPORTED"),
        ]
        for label, code, name, concept, sign in cash_specs:
            self.add_table(p8, label, 0, f"METRIC:{code}", name, "cash_flow", "USD_MILLIONS", ["YTD_CUR", "YTD_PRI"], [0, 1], concept, sign)

        def scoped_row(unit_id: str, label: str, occurrence: int, code: str, name: str,
                       category: str, period: str, index: int, scope: str, scope_name: str,
                       concept: str, unit: str = "USD_MILLIONS") -> None:
            u = self.units[unit_id]
            matches = list(re.finditer(rf"(?m)^{re.escape(label)}(?:\s+.*)?$", u["content"]))
            line = matches[occurrence].group(0)
            tokens = [m.group(0).strip() for m in re.finditer(r"(?:\(\s*)?\$?\s*-?\d[\d,]*(?:\.\d+)?\s*%?\s*\)?", line[len(label):])]
            value = num(tokens[index])
            self.add(metric=f"METRIC:{code}", name=name, category=category, unit=unit,
                     period=period, unit_id=unit_id, pattern=re.escape(line), value=value,
                     reported=tokens[index], scope=scope, scope_type="BUSINESS_SEGMENT",
                     scope_name=scope_name, concept=concept)

        p28 = "UNIT:NVDA:FY2025Q2:10Q:P028:C002"
        segment_periods = [(0, "Q_CUR"), (1, "Q_PRI"), (2, "YTD_CUR"), (3, "YTD_PRI")]
        segment_scopes = [(0, "SEGMENT:COMPUTE_NETWORKING", "Compute & Networking"), (1, "SEGMENT:GRAPHICS", "Graphics")]
        for occurrence, period in segment_periods:
            for token_index, scope, scope_name in segment_scopes:
                scoped_row(p28, "Revenue", occurrence, "REPORTABLE_SEGMENT_REVENUE", "Reportable-segment revenue", "segment_actual", period, token_index, scope, scope_name, CONCEPTS["revenue"])
                scoped_row(p28, "Operating income (loss)", occurrence, "REPORTABLE_SEGMENT_OPERATING_INCOME", "Reportable-segment operating income", "segment_actual", period, token_index, scope, scope_name, CONCEPTS["op_income"])

        p30 = "UNIT:NVDA:FY2025Q2:10Q:P030:C001"
        market_specs = [
            ("Data Center", "SEGMENT:DATA_CENTER", "Data Center"),
            ("Compute", "SEGMENT:COMPUTE_NETWORKING", "Compute & Networking"),
            ("Networking", "SEGMENT:COMPUTE_NETWORKING", "Compute & Networking"),
            ("Gaming", "SEGMENT:GAMING", "Gaming"),
            ("Professional Visualization", "SEGMENT:PRO_VIS", "Professional Visualization"),
            ("Automotive", "SEGMENT:AUTOMOTIVE", "Automotive"),
            ("OEM and Other", "SEGMENT:OEM_OTHER", "OEM & Other"),
        ]
        for label, scope, scope_name in market_specs:
            code = re.sub(r"[^A-Z0-9]+", "_", label.upper()).strip("_") + "_REVENUE"
            for period, token_index in zip(allp, idx):
                scoped_row(p30, label, 0, code, f"{scope_name} revenue", "market_platform_revenue", period, token_index, scope, scope_name, CONCEPTS["revenue"])

    def ecc_nvidia(self) -> None:
        q = "Q_CUR"
        actuals = [
            ("P0822:C001", r"Revenue of \$30 billion", "TOTAL_REVENUE", "Total revenue", "income_statement", "USD_MILLIONS", 30000, COMPANY_ID, "COMPANY", "NVIDIA Corporation", CONCEPTS["revenue"], "$30 billion"),
            ("P0822:C001", r"Data Center revenue of \$26\.3 billion", "DATA_CENTER_REVENUE", "Data Center revenue", "market_platform_revenue", "USD_MILLIONS", 26300, "SEGMENT:DATA_CENTER", "BUSINESS_SEGMENT", "Data Center", CONCEPTS["revenue"], "$26.3 billion"),
            ("P0822:C005", r"Gaming revenue of \$2\.88 billion", "GAMING_REVENUE", "Gaming revenue", "market_platform_revenue", "USD_MILLIONS", 2880, "SEGMENT:GAMING", "BUSINESS_SEGMENT", "Gaming", CONCEPTS["revenue"], "$2.88 billion"),
            ("P0822:C005", r"Revenue of \$454 million", "PROFESSIONAL_VISUALIZATION_REVENUE", "Professional Visualization revenue", "market_platform_revenue", "USD_MILLIONS", 454, "SEGMENT:PRO_VIS", "BUSINESS_SEGMENT", "Professional Visualization", CONCEPTS["revenue"], "$454 million"),
            ("P0822:C006", r"Revenue was \$346 million", "AUTOMOTIVE_REVENUE", "Automotive revenue", "market_platform_revenue", "USD_MILLIONS", 346, "SEGMENT:AUTOMOTIVE", "BUSINESS_SEGMENT", "Automotive", CONCEPTS["revenue"], "$346 million"),
            ("P0822:C006", r"GAAP gross margins were 75\.1%", "GAAP_GROSS_MARGIN_PERCENT", "GAAP gross margin", "income_statement", "PERCENT", 75.1, COMPANY_ID, "COMPANY", "NVIDIA Corporation", CONCEPTS["gross_margin"], "75.1%"),
            ("P0822:C006", r"Cash flow from operations was \$14\.5 billion", "QUARTERLY_OPERATING_CASH_FLOW", "Quarterly operating cash flow", "cash_flow", "USD_MILLIONS", 14500, COMPANY_ID, "COMPANY", "NVIDIA Corporation", CONCEPTS["ocf"], "$14.5 billion"),
            ("P0822:C006", r"cash of \$7\.4 billion toward shareholder returns", "TOTAL_CAPITAL_RETURNED", "Cash used for shareholder returns", "capital_return", "USD_MILLIONS", 7400, COMPANY_ID, "COMPANY", "NVIDIA Corporation", CONCEPTS["repurchase"], "$7.4 billion"),
        ]
        for suffix, pat, code, name, category, unit, value, scope, scope_type, scope_name, concept, reported in actuals:
            self.add(metric=f"METRIC:{code}", name=name, category=category, unit=unit, period=q,
                     unit_id=f"UNIT:NVDA:FY2025Q2:ECC:{suffix}", pattern=pat, value=value,
                     reported=reported, scope=scope, scope_type=scope_type, scope_name=scope_name,
                     concept=concept, priority=80)

        guides = [
            ("P0822:C006", r"Total revenue is expected to be \$32\.5 billion, plus or minus 2%", "TOTAL_REVENUE_GUIDANCE", "Q3 total revenue guidance", "USD_MILLIONS", 32500, 31850, 33150, "", COMPANY_ID, "COMPANY", "NVIDIA Corporation", CONCEPTS["revenue"], "$32.5 billion, plus or minus 2%", "RANGE"),
            ("P0822:C006", r"GAAP and non-GAAP gross margins are expected to be 74\.4% and 75%, respectively, plus or minus 50 basis points", "GAAP_GROSS_MARGIN_GUIDANCE", "Q3 GAAP gross-margin guidance", "PERCENT", 74.4, 73.9, 74.9, "", COMPANY_ID, "COMPANY", "NVIDIA Corporation", CONCEPTS["gross_margin"], "74.4%, plus or minus 50 basis points", "RANGE"),
            ("P0822:C006", r"GAAP and non-GAAP gross margins are expected to be 74\.4% and 75%, respectively, plus or minus 50 basis points", "NON_GAAP_GROSS_MARGIN_GUIDANCE", "Q3 non-GAAP gross-margin guidance", "PERCENT", 75.0, 74.5, 75.5, "", COMPANY_ID, "COMPANY", "NVIDIA Corporation", CONCEPTS["gross_margin"], "75%, plus or minus 50 basis points", "RANGE"),
            ("P0822:C007", r"GAAP and non-GAAP operating expenses are expected to be approximately \$4\.3 billion and \$3\.0 billion, respectively", "GAAP_OPERATING_EXPENSE_GUIDANCE", "Q3 GAAP operating-expense guidance", "USD_MILLIONS", 4300, None, None, "", COMPANY_ID, "COMPANY", "NVIDIA Corporation", CONCEPTS["opex"], "$4.3 billion", "APPROXIMATE"),
            ("P0822:C007", r"GAAP and non-GAAP operating expenses are expected to be approximately \$4\.3 billion and \$3\.0 billion, respectively", "NON_GAAP_OPERATING_EXPENSE_GUIDANCE", "Q3 non-GAAP operating-expense guidance", "USD_MILLIONS", 3000, None, None, "", COMPANY_ID, "COMPANY", "NVIDIA Corporation", CONCEPTS["opex"], "$3.0 billion", "APPROXIMATE"),
            ("P0822:C007", r"GAAP and non-GAAP other income and expenses are expected to be about \$350 million", "OTHER_INCOME_EXPENSE_GUIDANCE", "Q3 other income and expense guidance", "USD_MILLIONS", 350, None, None, "", COMPANY_ID, "COMPANY", "NVIDIA Corporation", "", "$350 million", "APPROXIMATE"),
            ("P0822:C007", r"GAAP and non-GAAP tax rates are expected to be 17%, plus or minus 1%", "EFFECTIVE_TAX_RATE_GUIDANCE", "Q3 effective tax-rate guidance", "PERCENT", 17, 16, 18, "", COMPANY_ID, "COMPANY", "NVIDIA Corporation", "", "17%, plus or minus 1%", "RANGE"),
            ("P0822:C007", r"Full year operating expenses are expected to grow in the mid- to upper 40% range", "FULL_YEAR_OPERATING_EXPENSE_GROWTH_GUIDANCE", "Full-year operating-expense growth guidance", "QUALITATIVE", None, None, None, "mid- to upper 40% range", COMPANY_ID, "COMPANY", "NVIDIA Corporation", CONCEPTS["opex"], "mid- to upper 40% range", "QUALITATIVE"),
        ]
        for suffix, pat, code, name, unit, value, low, high, text, scope, scope_type, scope_name, concept, reported, sign in guides:
            self.add(metric=f"METRIC:{code}", name=name, category="management_guidance", unit=unit,
                     period="GUIDE", unit_id=f"UNIT:NVDA:FY2025Q2:ECC:{suffix}", pattern=pat,
                     value=value, low=low, high=high, text=text, reported=reported, scope=scope,
                     scope_type=scope_type, scope_name=scope_name, concept=concept,
                     scenario="MANAGEMENT_GUIDANCE", sign=sign, priority=80)

    def canonicalize(self):
        grouped: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
        for a in self.assertions: grouped[(a["metric_id"],a["scope"],PERIODS[a["period"]]["key"],a["scenario"])].append(a)
        nodes=[]; evidence=[]; reconciliations=[]
        for key, items in sorted(grouped.items()):
            items.sort(key=lambda x:(-x["priority"],x["available_time"],x["assertion_id"]))
            primary=items[0]; p=PERIODS[primary["period"]]
            aid=sid("ATTR",*key); ev_ids=[]
            for j,a in enumerate(items):
                eid=sid("ATTR_EVIDENCE",aid,a["assertion_id"]); ev_ids.append(eid)
                evidence.append({"evidence_id":eid,"attribute_id":aid,"evidence_role":"PRIMARY" if j==0 else "CORROBORATING","source_document_id":a["source_document_id"],"source_document_type":a["source_document_type"],"source_unit_id":a["source_unit_id"],"evidence_text":a["evidence_text"],"unit_char_start":a["start"],"unit_char_end":a["end"],"document_char_start":a["document_start"],"document_char_end":a["document_end"],"available_time":a["available_time"],"reported_value_text":a["reported"],"extraction_method":a["method"],"provenance_locator":a["provenance"],"source_content_sha256":a["source_sha"],"dataset_version":VERSION})
            if len(items)>1:
                for other in items[1:]:
                    if primary["value"] is not None and other["value"] is not None:
                        tol = self.cfg["reconciliation"]["per_share_absolute_tolerance"] if primary["unit"]=="USD_PER_SHARE" else self.cfg["reconciliation"]["percentage_absolute_tolerance"] if primary["unit"]=="PERCENT" else self.cfg["reconciliation"]["monetary_absolute_tolerance_usd_millions"]
                        diff=abs(primary["value"]-other["value"])
                        reconciliations.append({"reconciliation_id":sid("RECON",aid,other["assertion_id"]),"attribute_id":aid,"metric_id":primary["metric_id"],"scope_key":primary["scope"],"period_key":p["key"],"primary_document_id":primary["source_document_id"],"primary_value":show(primary["value"]),"secondary_document_id":other["source_document_id"],"secondary_value":show(other["value"]),"unit":primary["unit"],"absolute_difference":show(diff),"allowed_tolerance":show(tol),"verdict":"MATCH" if diff<=tol else "MISMATCH","note":"10-Q precise value retained; earnings-call rounded value is corroborating evidence.","dataset_version":VERSION})
            docs=sorted({x["source_document_id"] for x in items})
            nodes.append({"attribute_id":aid,"layer":"ATTRIBUTE","node_type":"AttributeObservation","company_id":COMPANY_ID,"quarter_id":QUARTER_ID,"metric_id":primary["metric_id"],"metric_name":primary["metric_name"],"metric_category":primary["category"],"financial_concept_id":primary["concept"],"scope_key":primary["scope"],"scope_type":primary["scope_type"],"scope_name":primary["scope_name"],"linked_scope_entity_id":primary["scope"],"value_numeric":show(primary["value"]),"value_low":show(primary["low"]),"value_high":show(primary["high"]),"value_text":primary["text"],"unit":primary["unit"],"currency":"USD" if primary["unit"].startswith("USD") else "","sign_convention":primary["sign"],"period_key":p["key"],"period_type":p["kind"],"period_start":p["start"],"period_end":p["end"],"as_of_date":p["asof"],"fiscal_year":p["fy"],"fiscal_quarter":p["fq"],"comparison_role":p["role"],"scenario":primary["scenario"],"accounting_basis":"US_GAAP" if primary["source_document_type"]=="SEC_10Q" else "MANAGEMENT_REPORTED","available_time_first":min(x["available_time"] for x in items),"primary_source_document_id":primary["source_document_id"],"primary_source_unit_id":primary["source_unit_id"],"source_document_count":len(docs),"evidence_count":len(items),"supporting_document_ids_json":json.dumps(docs),"calculation_expression":"","status":"AUTO_VERIFIED_CROSS_SOURCE" if len(docs)>1 else "SOURCE_VERIFIED","confidence":"0.99" if primary["source_document_type"]=="SEC_10Q" else "0.94","dataset_version":VERSION})
        return nodes,evidence,reconciliations

    def edges(self,nodes,evidence):
        by_attr=defaultdict(list)
        for e in evidence: by_attr[e["attribute_id"]].append(e)
        result=[]
        valid=set(self.docs)|set(self.entities)|set(self.events)|{n["attribute_id"] for n in nodes}
        for n in nodes:
            evs=by_attr[n["attribute_id"]]; pe=next(e["evidence_id"] for e in evs if e["evidence_role"]=="PRIMARY")
            rels=[(COMPANY_ID,n["attribute_id"],"HAS_ATTRIBUTE"),(n["primary_source_document_id"],n["attribute_id"],"EVIDENCES_ATTRIBUTE")]
            if n["scope_key"]!=COMPANY_ID and n["scope_key"] in valid: rels.append((n["scope_key"],n["attribute_id"],"HAS_ATTRIBUTE"))
            if n["financial_concept_id"] and n["financial_concept_id"] in valid: rels.append((n["attribute_id"],n["financial_concept_id"],"OBSERVES_FINANCIAL_CONCEPT"))
            for s,t,r in rels:
                result.append({"edge_id":sid("ATTR_EDGE",s,t,r),"source_id":s,"target_id":t,"relation_type":r,"primary_evidence_id":pe,"supporting_evidence_ids_json":json.dumps([e["evidence_id"] for e in evs]),"confidence":n["confidence"],"status":"VERIFIED","dataset_version":VERSION})
        return sorted({e["edge_id"]:e for e in result}.values(),key=lambda x:x["edge_id"])

    def build(self):
        self.sec_tables_nvidia(); self.ecc_nvidia()
        nodes,evidence,recons=self.canonicalize(); edges=self.edges(nodes,evidence)
        out=self.root/self.cfg["output_directory"]; out.mkdir(parents=True,exist_ok=True)
        metric_fields=["metric_id","metric_name","category","canonical_unit","financial_concept_id","description","sign_convention","source_priority","included_reason","dataset_version"]
        recon_fields=["reconciliation_id","attribute_id","metric_id","scope_key","period_key","primary_document_id","primary_value","secondary_document_id","secondary_value","unit","absolute_difference","allowed_tolerance","verdict","note","dataset_version"]
        write_csv(out/"attribute_nodes.csv",nodes,NODE_FIELDS); write_csv(out/"attribute_edges.csv",edges,EDGE_FIELDS)
        write_csv(out/"attribute_evidence_spans.csv",evidence,EVID_FIELDS); write_csv(out/"metric_dictionary.csv",sorted(self.metrics.values(),key=lambda x:x["metric_id"]),metric_fields)
        write_csv(out/"reconciliation_report.csv",recons,recon_fields); write_jsonl(out/"attribute_assertions.jsonl",sorted(self.assertions,key=lambda x:x["assertion_id"]))
        all_ids=set(self.docs)|set(self.entities)|set(self.events)|{n["attribute_id"] for n in nodes}
        checks={
            "all_attributes_have_evidence":{e["attribute_id"] for e in evidence}=={n["attribute_id"] for n in nodes},
            "all_evidence_offsets_exact":all(self.units[e["source_unit_id"]]["content"][int(e["unit_char_start"]):int(e["unit_char_end"])]==e["evidence_text"] for e in evidence),
            "all_attributes_have_company_edge":{e["target_id"] for e in edges if e["source_id"]==COMPANY_ID and e["relation_type"]=="HAS_ATTRIBUTE"}=={n["attribute_id"] for n in nodes},
            "no_news_formal_attributes":not any(e["source_document_type"]=="NEWS" for e in evidence),
            "no_orphan_edges":all(e["source_id"] in all_ids and e["target_id"] in all_ids for e in edges),
            "all_available_by_graph_as_of":all(iso(e["available_time"])<=self.cfg["graph_as_of"] for e in evidence),
            "known_values_verified":any(n["metric_id"]=="METRIC:TOTAL_REVENUE" and n["period_key"]=="FY2025_Q2" and n["value_numeric"]=="30040" for n in nodes) and any(n["metric_id"]=="METRIC:DILUTED_EPS" and n["value_numeric"]=="0.67" and n["period_key"]=="FY2025_Q2" for n in nodes),
            "guidance_ranges_verified":any(n["metric_id"]=="METRIC:TOTAL_REVENUE_GUIDANCE" and n["value_low"]=="31850" and n["value_high"]=="33150" for n in nodes),
            "cross_source_reconciliation_passes":bool(recons) and all(r["verdict"]=="MATCH" for r in recons),
        }
        report={"dataset_version":VERSION,"verification_status":"VERIFIED" if all(checks.values()) else "FAILED","checks":checks,"counts":{"attribute_nodes":len(nodes),"attribute_edges":len(edges),"evidence_spans":len(evidence),"metric_definitions":len(self.metrics),"reconciliations":len(recons),"news_sourced_formal_attributes":0,"by_category":dict(Counter(n["metric_category"] for n in nodes)),"by_scenario":dict(Counter(n["scenario"] for n in nodes))},"notes":["SEC 10-Q is canonical for precise historical values.","Earnings-call values corroborate SEC values and provide management guidance.","News does not create formal numeric attributes.","Extraction units are processing artifacts, not graph nodes."]}
        write_json(out/"stage3_quality_report.json",report)
        manifest={"dataset_version":VERSION,"generated_files":sorted(p.name for p in out.iterdir() if p.is_file()),"input_documents":[SEC_ID,ECC_ID],"source_policy":"SEC_10Q > EARNINGS_CALL > NEWS_EXCLUDED"}
        write_json(out/"source_manifest.json",manifest)
        (out/"README.md").write_text("# NVIDIA FY2025 Q2 属性层\n\n本层保存带期间、单位、具体数值和精确证据偏移的客观属性。SEC 10-Q 为历史数值主来源，电话会用于交叉核验与管理层指引；新闻不生成正式数值属性。\n",encoding="utf-8")
        if report["verification_status"]!="VERIFIED": raise RuntimeError(json.dumps(checks,ensure_ascii=False))
        return report


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--project-root",type=Path,required=True); ap.add_argument("--config",type=Path,required=True); a=ap.parse_args()
    cfg=json.loads(a.config.read_text(encoding="utf-8")); print(json.dumps(Builder(a.project_root.resolve(),cfg).build(),ensure_ascii=False,indent=2))


if __name__=="__main__": main()
