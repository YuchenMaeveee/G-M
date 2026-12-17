#!/usr/bin/env python3
"""Build the evidence-grounded Microsoft FY2025 Q2 QuadGraph attribute layer."""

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

VERSION = "microsoft_fy2025_q2_attribute_layer_v1.0"
COMPANY_ID = "COMPANY:MSFT"
QUARTER_ID = "MICROSOFT_FY2025_Q2"
SEC_ID = "DOC:MSFT:FY2025Q2:10Q"
ECC_ID = "DOC:MSFT:FY2025Q2:ECC"

PERIODS = {
    "Q_CUR": dict(key="FY2025_Q2", kind="DURATION", start="2024-10-01", end="2024-12-31", asof="", fy="2025", fq="Q2", role="CURRENT"),
    "Q_PRI": dict(key="FY2024_Q2_COMPARATIVE", kind="DURATION", start="2023-10-01", end="2023-12-31", asof="", fy="2024", fq="Q2", role="COMPARATIVE"),
    "YTD_CUR": dict(key="FY2025_YTD_Q2", kind="DURATION", start="2024-07-01", end="2024-12-31", asof="", fy="2025", fq="YTD_Q2", role="CURRENT"),
    "YTD_PRI": dict(key="FY2024_YTD_Q2_COMPARATIVE", kind="DURATION", start="2023-07-01", end="2023-12-31", asof="", fy="2024", fq="YTD_Q2", role="COMPARATIVE"),
    "BS_CUR": dict(key="2024-12-31_INSTANT", kind="INSTANT", start="", end="", asof="2024-12-31", fy="2025", fq="Q2", role="CURRENT"),
    "BS_PRI": dict(key="2024-06-30_COMPARATIVE_INSTANT", kind="INSTANT", start="", end="", asof="2024-06-30", fy="2024", fq="FY_END", role="COMPARATIVE"),
    "GUIDE": dict(key="FY2025_Q3_GUIDANCE", kind="GUIDANCE", start="2025-01-01", end="2025-03-31", asof="", fy="2025", fq="Q3", role="FORWARD_LOOKING"),
}

CONCEPTS = {
    "revenue": "FIN:REVENUE", "net_income": "FIN:NET_INCOME", "eps": "FIN:EPS",
    "gross_margin": "FIN:GROSS_MARGIN", "opex": "FIN:OPERATING_EXPENSES",
    "rd": "FIN:R_AND_D", "op_income": "FIN:OPERATING_INCOME",
    "ocf": "FIN:CASH_FLOW_OPERATIONS", "capex": "FIN:CAPEX",
    "repurchase": "FIN:SHARE_REPURCHASE", "dividend": "FIN:DIVIDEND",
    "fcf": "FIN:FREE_CASH_FLOW", "rpo": "FIN:RPO",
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
            scope_name: str = "Microsoft Corporation", concept: str = "",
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
        p3 = "UNIT:MSFT:FY2025Q2:10Q:P003:C001"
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

        p5 = "UNIT:MSFT:FY2025Q2:10Q:P005:C001"
        bs = [
            ("Cash and cash equivalents",0,"CASH_AND_CASH_EQUIVALENTS"),("Short-term investments",0,"SHORT_TERM_INVESTMENTS"),
            ("Total cash, cash equivalents, and short-term investments",0,"CASH_AND_SHORT_TERM_INVESTMENTS"),
            ("Accounts receivable, net of allowance for doubtful accounts of $662 and $830",0,"ACCOUNTS_RECEIVABLE"),
            ("Inventories",0,"INVENTORIES"),("Other current assets",0,"OTHER_CURRENT_ASSETS"),
            ("Total current assets",0,"TOTAL_CURRENT_ASSETS"),("Property and equipment, net of accumulated depreciation of $82,820 and $76,421",0,"PROPERTY_EQUIPMENT_NET"),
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

        p6 = "UNIT:MSFT:FY2025Q2:10Q:P006:C001"
        cash = [
            ("Net cash from operations","NET_CASH_FROM_OPERATIONS","Net cash from operations",CONCEPTS["ocf"],"AS_REPORTED"),
            ("Common stock repurchased","COMMON_STOCK_REPURCHASED","Common stock repurchased",CONCEPTS["repurchase"],"OUTFLOW_POSITIVE_MAGNITUDE"),
            ("Common stock cash dividends paid","CASH_DIVIDENDS_PAID","Cash dividends paid",CONCEPTS["dividend"],"OUTFLOW_POSITIVE_MAGNITUDE"),
            ("Net cash from (used in) financing","NET_CASH_FINANCING","Net cash from financing","","AS_REPORTED"),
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
            ("C001",r"revenue was \$69\.6 billion","TOTAL_REVENUE","Total revenue","income_statement","USD_MILLIONS",69600,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["revenue"],"$69.6 billion"),
            ("C001",r"Earnings per share was \$3\.23","DILUTED_EPS","Diluted earnings per share","income_statement","USD_PER_SHARE",3.23,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["eps"],"$3.23"),
            ("C001",r"AI business annual revenue run rate surpassed \$13 billion","AI_ANNUAL_REVENUE_RUN_RATE","AI annual revenue run rate","operating_metric","USD_MILLIONS",13000,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["revenue"],"surpassed $13 billion"),
            ("C001",r"Commercial remaining performance obligation increased to \$298 billion","COMMERCIAL_RPO","Commercial remaining performance obligation","operating_metric","USD_MILLIONS",298000,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["rpo"],"$298 billion"),
            ("C001",r"Microsoft Cloud revenue was \$40\.9 billion","MICROSOFT_CLOUD_REVENUE","Microsoft Cloud revenue","segment_actual","USD_MILLIONS",40900,"SEGMENT:MICROSOFT_CLOUD","BUSINESS_SEGMENT","Microsoft Cloud",CONCEPTS["revenue"],"$40.9 billion"),
            ("C001",r"Microsoft Cloud gross margin percentage was 70%","MICROSOFT_CLOUD_GROSS_MARGIN_PERCENT","Microsoft Cloud gross margin percentage","segment_actual","PERCENT",70,"SEGMENT:MICROSOFT_CLOUD","BUSINESS_SEGMENT","Microsoft Cloud",CONCEPTS["gross_margin"],"70%"),
            ("C001",r"Company gross margin percentage increased slightly year-over-year to 69%","COMPANY_GROSS_MARGIN_PERCENT","Company gross margin percentage","income_statement","PERCENT",69,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["gross_margin"],"69%"),
            ("C002",r"Revenue from Productivity and Business Processes was \$29\.4 billion","PBP_REVENUE","Productivity and Business Processes revenue","segment_actual","USD_MILLIONS",29400,"SEGMENT:PRODUCTIVITY_BUSINESS_PROCESSES","BUSINESS_SEGMENT","Productivity and Business Processes",CONCEPTS["revenue"],"$29.4 billion"),
            ("C003",r"Revenue was \$25\.5 billion and grew 19%","INTELLIGENT_CLOUD_REVENUE","Intelligent Cloud revenue","segment_actual","USD_MILLIONS",25500,"SEGMENT:INTELLIGENT_CLOUD","BUSINESS_SEGMENT","Intelligent Cloud",CONCEPTS["revenue"],"$25.5 billion"),
            ("C003",r"Revenue was \$14\.7 billion, relatively unchanged","MORE_PERSONAL_COMPUTING_REVENUE","More Personal Computing revenue","segment_actual","USD_MILLIONS",14700,"SEGMENT:MORE_PERSONAL_COMPUTING","BUSINESS_SEGMENT","More Personal Computing",CONCEPTS["revenue"],"$14.7 billion"),
            ("C003",r"Azure other cloud services revenue grew 31%","AZURE_REVENUE_GROWTH","Azure and other cloud services revenue growth","growth_rate","PERCENT",31,"PRODUCT:AZURE","PRODUCT","Microsoft Azure",CONCEPTS["revenue"],"31%"),
            ("C003",r"Azure growth included 13 points from AI services","AZURE_AI_GROWTH_CONTRIBUTION","Azure growth contribution from AI services","growth_rate","PERCENT",13,"PRODUCT:AZURE","PRODUCT","Microsoft Azure",CONCEPTS["revenue"],"13 points"),
            ("C004",r"Capital expenditures, including finance leases, were \$22\.6 billion","CAPEX_INCLUDING_FINANCE_LEASES","Capital expenditures including finance leases","capital_investment","USD_MILLIONS",22600,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["capex"],"$22.6 billion"),
            ("C004",r"cash paid for PP&E was \$15\.8 billion","CAPEX_CASH_PAYMENTS","Capital expenditure cash payments","cash_flow","USD_MILLIONS",15800,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["capex"],"$15.8 billion"),
            ("C004",r"Cash flow from operations was \$22\.3 billion","NET_CASH_FROM_OPERATIONS","Net cash from operations","cash_flow","USD_MILLIONS",22300,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["ocf"],"$22.3 billion"),
            ("C004",r"Free cash flow was \$6\.5 billion","FREE_CASH_FLOW","Free cash flow","cash_flow","USD_MILLIONS",6500,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["fcf"],"$6.5 billion"),
            ("C004",r"returned \$9\.7 billion to shareholders","TOTAL_CAPITAL_RETURNED","Total capital returned to shareholders","capital_return","USD_MILLIONS",9700,COMPANY_ID,"COMPANY","Microsoft Corporation","","$9.7 billion"),
        ]
        for c,pat,code,name,cat,unit,val,scope,stype,sname,concept,reported in actuals:
            self.add(metric=f"METRIC:{code}",name=name,category=cat,unit=unit,period=q,unit_id=f"UNIT:MSFT:FY2025Q2:ECC:P0876:{c}",pattern=pat,value=val,reported=reported,scope=scope,scope_type=stype,scope_name=sname,concept=concept,priority=80)

        guides = [
            ("C005",r"Microsoft Cloud gross margin percentage should be roughly 69%","CLOUD_GROSS_MARGIN_GUIDANCE","Microsoft Cloud gross margin guidance","PERCENT",69,None,None,"", "SEGMENT:MICROSOFT_CLOUD","BUSINESS_SEGMENT","Microsoft Cloud",CONCEPTS["gross_margin"],"roughly 69%","APPROXIMATE"),
            ("C005",r"USD 29\.4 billion to USD 29\.7 billion","PBP_REVENUE_GUIDANCE","Productivity and Business Processes revenue guidance","USD_MILLIONS",None,29400,29700,"","SEGMENT:PRODUCTIVITY_BUSINESS_PROCESSES","BUSINESS_SEGMENT","Productivity and Business Processes",CONCEPTS["revenue"],"USD 29.4 billion to USD 29.7 billion","RANGE"),
            ("C006",r"USD 25\.9 billion to USD 26\.2 billion","INTELLIGENT_CLOUD_REVENUE_GUIDANCE","Intelligent Cloud revenue guidance","USD_MILLIONS",None,25900,26200,"","SEGMENT:INTELLIGENT_CLOUD","BUSINESS_SEGMENT","Intelligent Cloud",CONCEPTS["revenue"],"USD 25.9 billion to USD 26.2 billion","RANGE"),
            ("C006",r"Q3 revenue growth to be between 31% and 32% in constant currency","AZURE_REVENUE_GROWTH_GUIDANCE","Azure revenue growth guidance","PERCENT",None,31,32,"","PRODUCT:AZURE","PRODUCT","Microsoft Azure",CONCEPTS["revenue"],"31% to 32%","RANGE"),
            ("C006",r"USD 12\.4 billion to USD 12\.8 billion","MPC_REVENUE_GUIDANCE","More Personal Computing revenue guidance","USD_MILLIONS",None,12400,12800,"","SEGMENT:MORE_PERSONAL_COMPUTING","BUSINESS_SEGMENT","More Personal Computing",CONCEPTS["revenue"],"USD 12.4 billion to USD 12.8 billion","RANGE"),
            ("C007",r"USD 21\.65 billion to USD 21\.85 billion","COGS_GUIDANCE","Cost of revenue guidance","USD_MILLIONS",None,21650,21850,"",COMPANY_ID,"COMPANY","Microsoft Corporation","","USD 21.65 billion to USD 21.85 billion","RANGE"),
            ("C007",r"USD 16\.4 billion and USD 16\.5 billion","OPERATING_EXPENSE_GUIDANCE","Operating expense guidance","USD_MILLIONS",None,16400,16500,"",COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["opex"],"USD 16.4 billion to USD 16.5 billion","RANGE"),
            ("C007",r"Other income and expense is expected to be roughly negative \$1 billion","OTHER_INCOME_EXPENSE_GUIDANCE","Other income and expense guidance","USD_MILLIONS",-1000,None,None,"",COMPANY_ID,"COMPANY","Microsoft Corporation","","roughly negative $1 billion","APPROXIMATE"),
            ("C007",r"Q3 effective tax rate to be approximately 18%","EFFECTIVE_TAX_RATE_GUIDANCE","Effective tax rate guidance","PERCENT",18,None,None,"",COMPANY_ID,"COMPANY","Microsoft Corporation","","approximately 18%","APPROXIMATE"),
            ("C007",r"quarterly spend in Q3 and Q4 to remain at similar levels as our Q2 spend","CAPEX_LEVEL_GUIDANCE","Capital expenditure level guidance","QUALITATIVE",None,None,None,"similar to FY2025 Q2",COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["capex"],"similar levels as Q2","QUALITATIVE"),
        ]
        for c,pat,code,name,unit,val,lo,hi,text,scope,stype,sname,concept,reported,sign in guides:
            self.add(metric=f"METRIC:{code}",name=name,category="management_guidance",unit=unit,period="GUIDE",unit_id=f"UNIT:MSFT:FY2025Q2:ECC:P0876:{c}",pattern=pat,value=val,low=lo,high=hi,text=text,reported=reported,scope=scope,scope_type=stype,scope_name=sname,concept=concept,scenario="MANAGEMENT_GUIDANCE",sign=sign,priority=80)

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
        self.sec_tables(); self.ecc()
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
            "known_values_verified":any(n["metric_id"]=="METRIC:TOTAL_REVENUE" and n["period_key"]=="FY2025_Q2" and n["value_numeric"]=="69632" for n in nodes) and any(n["metric_id"]=="METRIC:DILUTED_EPS" and n["value_numeric"]=="3.23" and n["period_key"]=="FY2025_Q2" for n in nodes),
            "guidance_ranges_verified":any(n["metric_id"]=="METRIC:AZURE_REVENUE_GROWTH_GUIDANCE" and n["value_low"]=="31" and n["value_high"]=="32" for n in nodes),
            "cross_source_reconciliation_passes":bool(recons) and all(r["verdict"]=="MATCH" for r in recons),
        }
        report={"dataset_version":VERSION,"verification_status":"VERIFIED" if all(checks.values()) else "FAILED","checks":checks,"counts":{"attribute_nodes":len(nodes),"attribute_edges":len(edges),"evidence_spans":len(evidence),"metric_definitions":len(self.metrics),"reconciliations":len(recons),"news_sourced_formal_attributes":0,"by_category":dict(Counter(n["metric_category"] for n in nodes)),"by_scenario":dict(Counter(n["scenario"] for n in nodes))},"notes":["SEC 10-Q is canonical for precise historical values.","Earnings-call values corroborate SEC values and provide management guidance.","News does not create formal numeric attributes.","Extraction units are processing artifacts, not graph nodes."]}
        write_json(out/"stage3_quality_report.json",report)
        manifest={"dataset_version":VERSION,"generated_files":sorted(p.name for p in out.iterdir() if p.is_file()),"input_documents":[SEC_ID,ECC_ID],"source_policy":"SEC_10Q > EARNINGS_CALL > NEWS_EXCLUDED"}
        write_json(out/"source_manifest.json",manifest)
        (out/"README.md").write_text("# Microsoft FY2025 Q2 属性层\n\n本层保存带期间、单位、具体数值和精确证据偏移的客观属性。SEC 10-Q 为历史数值主来源，电话会用于交叉核验与管理层指引；新闻不生成正式数值属性。\n",encoding="utf-8")
        if report["verification_status"]!="VERIFIED": raise RuntimeError(json.dumps(checks,ensure_ascii=False))
        return report


def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--project-root",type=Path,required=True); ap.add_argument("--config",type=Path,required=True); a=ap.parse_args()
    cfg=json.loads(a.config.read_text(encoding="utf-8")); print(json.dumps(Builder(a.project_root.resolve(),cfg).build(),ensure_ascii=False,indent=2))


if __name__=="__main__": main()
