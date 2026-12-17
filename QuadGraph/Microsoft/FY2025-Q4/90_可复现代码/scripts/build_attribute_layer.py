#!/usr/bin/env python3
"""Build evidence-grounded Microsoft FY2025 Q1/Q4 attribute layers.

The script intentionally keeps numeric observations as graph nodes while SEC/ECC
text chunks remain non-node processing artifacts. Every observation has an exact
source span, a period, a unit and an availability timestamp.
"""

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


COMPANY_ID = "COMPANY:MSFT"
CONCEPTS = {
    "revenue": "FIN:REVENUE", "net_income": "FIN:NET_INCOME", "eps": "FIN:EPS",
    "gross_margin": "FIN:GROSS_MARGIN", "opex": "FIN:OPERATING_EXPENSES",
    "op_income": "FIN:OPERATING_INCOME", "ocf": "FIN:CASH_FLOW_OPERATIONS",
    "capex": "FIN:CAPEX", "repurchase": "FIN:SHARE_REPURCHASE",
    "dividend": "FIN:DIVIDEND", "fcf": "FIN:FREE_CASH_FLOW", "rpo": "FIN:RPO",
}

NODE_FIELDS = ["attribute_id","layer","node_type","company_id","quarter_id","metric_id","metric_name","metric_category","financial_concept_id","scope_key","scope_type","scope_name","linked_scope_entity_id","value_numeric","value_low","value_high","value_text","unit","currency","sign_convention","period_key","period_type","period_start","period_end","as_of_date","fiscal_year","fiscal_quarter","comparison_role","scenario","accounting_basis","available_time_first","primary_source_document_id","primary_source_unit_id","source_document_count","evidence_count","supporting_document_ids_json","calculation_expression","status","confidence","dataset_version"]
EDGE_FIELDS = ["edge_id","source_id","target_id","relation_type","primary_evidence_id","supporting_evidence_ids_json","confidence","status","dataset_version"]
EVID_FIELDS = ["evidence_id","attribute_id","evidence_role","source_document_id","source_document_type","source_unit_id","evidence_text","unit_char_start","unit_char_end","document_char_start","document_char_end","available_time","reported_value_text","extraction_method","provenance_locator","source_content_sha256","dataset_version"]


def period(key: str, kind: str, start: str = "", end: str = "", asof: str = "", fy: str = "", fq: str = "", role: str = "CURRENT") -> dict[str, str]:
    return {"key": key, "kind": kind, "start": start, "end": end, "asof": asof, "fy": fy, "fq": fq, "role": role}


SPECS: dict[str, dict[str, Any]] = {
    "Q1": {
        "version": "microsoft_fy2025_q1_attribute_layer_v1.0", "quarter_id": "MICROSOFT_FY2025_Q1",
        "sec_id": "DOC:MSFT:FY2025Q1:10Q", "ecc_id": "DOC:MSFT:FY2025Q1:ECC", "sec_form": "SEC_10Q",
        "periods": {
            "CUR": period("FY2025_Q1", "DURATION", "2024-07-01", "2024-09-30", fy="2025", fq="Q1"),
            "PRI": period("FY2024_Q1_COMPARATIVE", "DURATION", "2023-07-01", "2023-09-30", fy="2024", fq="Q1", role="COMPARATIVE"),
            "BS_CUR": period("2024-09-30_INSTANT", "INSTANT", asof="2024-09-30", fy="2025", fq="Q1"),
            "BS_PRI": period("2024-06-30_COMPARATIVE_INSTANT", "INSTANT", asof="2024-06-30", fy="2024", fq="FY_END", role="COMPARATIVE"),
            "GUIDE": period("FY2025_Q2_GUIDANCE", "GUIDANCE", "2024-10-01", "2024-12-31", fy="2025", fq="Q2", role="FORWARD_LOOKING"),
        },
    },
    "Q4": {
        "version": "microsoft_fy2025_q4_attribute_layer_v1.0", "quarter_id": "MICROSOFT_FY2025_Q4",
        "sec_id": "DOC:MSFT:FY2025Q4:10K", "ecc_id": "DOC:MSFT:FY2025Q4:ECC", "sec_form": "SEC_10K",
        "periods": {
            "Q_CUR": period("FY2025_Q4", "DURATION", "2025-04-01", "2025-06-30", fy="2025", fq="Q4"),
            "FY_CUR": period("FY2025", "DURATION", "2024-07-01", "2025-06-30", fy="2025", fq="FY"),
            "FY_PRI": period("FY2024_COMPARATIVE", "DURATION", "2023-07-01", "2024-06-30", fy="2024", fq="FY", role="COMPARATIVE"),
            "BS_CUR": period("2025-06-30_INSTANT", "INSTANT", asof="2025-06-30", fy="2025", fq="FY_END"),
            "BS_PRI": period("2024-06-30_COMPARATIVE_INSTANT", "INSTANT", asof="2024-06-30", fy="2024", fq="FY_END", role="COMPARATIVE"),
            "GUIDE": period("FY2026_Q1_GUIDANCE", "GUIDANCE", "2025-07-01", "2025-09-30", fy="2026", fq="Q1", role="FORWARD_LOOKING"),
        },
    },
}


def claim(unit: str, pattern: str, metric: str, name: str, category: str, measure_unit: str, period_name: str,
          value: float | None = None, low: float | None = None, high: float | None = None, text: str = "",
          reported: str = "", scope: str = COMPANY_ID, scope_type: str = "COMPANY", scope_name: str = "Microsoft Corporation",
          concept: str = "", scenario: str = "ACTUAL", sign: str = "AS_REPORTED", priority: int = 100) -> dict[str, Any]:
    return locals()


def q1_claims() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    p3 = "UNIT:MSFT:FY2025Q1:10Q:P003:C001"
    for metric, name, pattern, cur, pri, unit, concept in [
        ("TOTAL_REVENUE","Total revenue",r"Total revenue 65,585 56,517",65585,56517,"USD_MILLIONS",CONCEPTS["revenue"]),
        ("GROSS_MARGIN_DOLLARS","Gross margin",r"Gross margin 45,486 40,215",45486,40215,"USD_MILLIONS",CONCEPTS["gross_margin"]),
        ("OPERATING_INCOME","Operating income",r"Operating income 30,552 26,895",30552,26895,"USD_MILLIONS",CONCEPTS["op_income"]),
        ("NET_INCOME","Net income",r"Net income \$ 24,667 \$ 22,291",24667,22291,"USD_MILLIONS",CONCEPTS["net_income"]),
        ("DILUTED_EPS","Diluted earnings per share",r"Diluted \$ 3\.30 \$ 2\.99",3.30,2.99,"USD_PER_SHARE",CONCEPTS["eps"]),
    ]:
        rows += [claim(p3,pattern,metric,name,"income_statement",unit,"CUR",cur,reported=str(cur),concept=concept), claim(p3,pattern,metric,name,"income_statement",unit,"PRI",pri,reported=str(pri),concept=concept)]
    p5 = "UNIT:MSFT:FY2025Q1:10Q:P005:C001"
    for metric, name, pattern, cur, pri in [
        ("CASH_AND_CASH_EQUIVALENTS","Cash and cash equivalents",r"Cash and cash equivalents \$ 20,840 \$ 18,315",20840,18315),
        ("TOTAL_ASSETS","Total assets",r"Total assets \$ 523,013 \$ 512,163",523013,512163),
        ("TOTAL_LIABILITIES","Total liabilities",r"Total liabilities 235,290 243,686",235290,243686),
        ("TOTAL_STOCKHOLDERS_EQUITY","Total stockholders' equity",r"Total stockholders. equity 287,723 268,477",287723,268477),
    ]:
        rows += [claim(p5,pattern,metric,name,"balance_sheet","USD_MILLIONS","BS_CUR",cur,reported=str(cur)), claim(p5,pattern,metric,name,"balance_sheet","USD_MILLIONS","BS_PRI",pri,reported=str(pri))]
    p7 = "UNIT:MSFT:FY2025Q1:10Q:P007:C001"
    for metric, name, pattern, cur, pri, concept, sign in [
        ("NET_CASH_FROM_OPERATIONS","Net cash from operations",r"Net cash from operations 34,180 30,583",34180,30583,CONCEPTS["ocf"],"AS_REPORTED"),
        ("COMMON_STOCK_REPURCHASED","Common stock repurchased",r"Common stock repurchased \(4,107 \) \(4,831 \)",4107,4831,CONCEPTS["repurchase"],"OUTFLOW_POSITIVE_MAGNITUDE"),
        ("CASH_DIVIDENDS_PAID","Cash dividends paid",r"Common stock cash dividends paid \(5,574 \) \(5,051 \)",5574,5051,CONCEPTS["dividend"],"OUTFLOW_POSITIVE_MAGNITUDE"),
        ("CAPEX_CASH_PAYMENTS","Capital expenditure cash payments",r"Additions to property and equipment \(14,923 \) \(9,917 \)",14923,9917,CONCEPTS["capex"],"OUTFLOW_POSITIVE_MAGNITUDE"),
    ]:
        rows += [claim(p7,pattern,metric,name,"cash_flow","USD_MILLIONS","CUR",cur,reported=str(cur),concept=concept,sign=sign), claim(p7,pattern,metric,name,"cash_flow","USD_MILLIONS","PRI",pri,reported=str(pri),concept=concept,sign=sign)]
    base = "UNIT:MSFT:FY2025Q1:ECC:P0835:"
    actuals = [
        ("C001",r"revenue was \$65\.6 billion","TOTAL_REVENUE","Total revenue","income_statement","USD_MILLIONS",65600,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["revenue"],"$65.6 billion"),
        ("C001",r"earnings per share was \$3\.30","DILUTED_EPS","Diluted earnings per share","income_statement","USD_PER_SHARE",3.30,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["eps"],"$3.30"),
        ("C001",r"Microsoft Cloud revenue was \$38\.9 billion","MICROSOFT_CLOUD_REVENUE","Microsoft Cloud revenue","segment_actual","USD_MILLIONS",38900,"SEGMENT:MICROSOFT_CLOUD","BUSINESS_SEGMENT","Microsoft Cloud",CONCEPTS["revenue"],"$38.9 billion"),
        ("C002",r"Revenue from Productivity and Business Processes was \$28\.3 billion","PBP_REVENUE","Productivity and Business Processes revenue","segment_actual","USD_MILLIONS",28300,"SEGMENT:PRODUCTIVITY_BUSINESS_PROCESSES","BUSINESS_SEGMENT","Productivity and Business Processes",CONCEPTS["revenue"],"$28.3 billion"),
        ("C003",r"Revenue was \$24\.1 billion","INTELLIGENT_CLOUD_REVENUE","Intelligent Cloud revenue","segment_actual","USD_MILLIONS",24100,"SEGMENT:INTELLIGENT_CLOUD","BUSINESS_SEGMENT","Intelligent Cloud",CONCEPTS["revenue"],"$24.1 billion"),
        ("C004",r"Revenue was \$13\.2 billion","MPC_REVENUE","More Personal Computing revenue","segment_actual","USD_MILLIONS",13200,"SEGMENT:MORE_PERSONAL_COMPUTING","BUSINESS_SEGMENT","More Personal Computing",CONCEPTS["revenue"],"$13.2 billion"),
        ("C004",r"Capital expenditures including finance leases were \$20 billion","CAPEX_INCLUDING_FINANCE_LEASES","Capital expenditures including finance leases","capital_investment","USD_MILLIONS",20000,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["capex"],"$20 billion"),
        ("C004",r"cash paid for PP&E was \$14\.9 billion","CAPEX_CASH_PAYMENTS","Capital expenditure cash payments","cash_flow","USD_MILLIONS",14900,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["capex"],"$14.9 billion"),
        ("C005",r"free cash flow was \$19\.3 billion","FREE_CASH_FLOW","Free cash flow","cash_flow","USD_MILLIONS",19300,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["fcf"],"$19.3 billion"),
        ("C005",r"returned \$9 billion to shareholders","TOTAL_CAPITAL_RETURNED","Total capital returned to shareholders","capital_return","USD_MILLIONS",9000,COMPANY_ID,"COMPANY","Microsoft Corporation","","$9 billion"),
    ]
    for c,pat,metric,name,cat,unit,val,scope,stype,sname,concept,reported in actuals:
        rows.append(claim(base+c,pat,metric,name,cat,unit,"CUR",val,reported=reported,scope=scope,scope_type=stype,scope_name=sname,concept=concept,priority=80))
    guides = [
        ("C006",r"USD 28\.7 billion to USD 29 billion","PBP_REVENUE_GUIDANCE","Productivity and Business Processes revenue guidance","USD_MILLIONS",None,28700,29000,"SEGMENT:PRODUCTIVITY_BUSINESS_PROCESSES","BUSINESS_SEGMENT","Productivity and Business Processes",CONCEPTS["revenue"],"USD 28.7 billion to USD 29 billion","RANGE"),
        ("C006",r"USD 25\.55 billion to USD 25\.85 billion","INTELLIGENT_CLOUD_REVENUE_GUIDANCE","Intelligent Cloud revenue guidance","USD_MILLIONS",None,25550,25850,"SEGMENT:INTELLIGENT_CLOUD","BUSINESS_SEGMENT","Intelligent Cloud",CONCEPTS["revenue"],"USD 25.55 billion to USD 25.85 billion","RANGE"),
        ("C006",r"Q2 revenue growth to be 31% to 32%","AZURE_REVENUE_GROWTH_GUIDANCE","Azure revenue growth guidance","PERCENT",None,31,32,"PRODUCT:AZURE","PRODUCT","Microsoft Azure",CONCEPTS["revenue"],"31% to 32%","RANGE"),
        ("C007",r"USD 13\.85 billion to USD 14\.25 billion","MPC_REVENUE_GUIDANCE","More Personal Computing revenue guidance","USD_MILLIONS",None,13850,14250,"SEGMENT:MORE_PERSONAL_COMPUTING","BUSINESS_SEGMENT","More Personal Computing",CONCEPTS["revenue"],"USD 13.85 billion to USD 14.25 billion","RANGE"),
        ("C008",r"COGS to grow between 11% and 13% in constant currency or to be between USD 21\.9 billion to USD 22\.1 billion","COGS_GUIDANCE","Cost of revenue guidance","USD_MILLIONS",None,21900,22100,COMPANY_ID,"COMPANY","Microsoft Corporation","","USD 21.9 billion to USD 22.1 billion","RANGE"),
        ("C008",r"operating expense to grow approximately 7% in constant currency or to be between USD 16\.4 billion and USD 16\.5 billion","OPERATING_EXPENSE_GUIDANCE","Operating expense guidance","USD_MILLIONS",None,16400,16500,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["opex"],"USD 16.4 billion to USD 16.5 billion","RANGE"),
        ("C008",r"Q2 effective tax rate to be approximately 19%","EFFECTIVE_TAX_RATE_GUIDANCE","Effective tax rate guidance","PERCENT",19,None,None,COMPANY_ID,"COMPANY","Microsoft Corporation","","approximately 19%","APPROXIMATE"),
    ]
    for c,pat,metric,name,unit,val,lo,hi,scope,stype,sname,concept,reported,sign in guides:
        rows.append(claim(base+c,pat,metric,name,"management_guidance",unit,"GUIDE",val,lo,hi,reported=reported,scope=scope,scope_type=stype,scope_name=sname,concept=concept,scenario="MANAGEMENT_GUIDANCE",sign=sign,priority=80))
    return rows


def q4_claims() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    p53 = "UNIT:MSFT:FY2025Q4:10K:P053:C001"
    for metric,name,pattern,cur,pri,unit,concept in [
        ("TOTAL_REVENUE","Total revenue",r"Total revenue 281,724 245,122 211,915",281724,245122,"USD_MILLIONS",CONCEPTS["revenue"]),
        ("GROSS_MARGIN_DOLLARS","Gross margin",r"Gross margin 193,893 171,008 146,052",193893,171008,"USD_MILLIONS",CONCEPTS["gross_margin"]),
        ("OPERATING_INCOME","Operating income",r"Operating income 128,528 109,433 88,523",128528,109433,"USD_MILLIONS",CONCEPTS["op_income"]),
        ("NET_INCOME","Net income",r"Net income \$ 101,832 \$ 88,136 \$ 72,361",101832,88136,"USD_MILLIONS",CONCEPTS["net_income"]),
        ("DILUTED_EPS","Diluted earnings per share",r"Diluted \$ 13\.64 \$ 11\.80 \$ 9\.68",13.64,11.80,"USD_PER_SHARE",CONCEPTS["eps"]),
    ]:
        rows += [claim(p53,pattern,metric,name,"income_statement",unit,"FY_CUR",cur,reported=str(cur),concept=concept), claim(p53,pattern,metric,name,"income_statement",unit,"FY_PRI",pri,reported=str(pri),concept=concept)]
    p40 = "UNIT:MSFT:FY2025Q4:10K:P040:C001"
    for metric,name,pattern,cur,pri,scope,sname in [
        ("PBP_REVENUE","Productivity and Business Processes revenue",r"Productivity and Business Processes\s+Revenue \$ 120,810 \$ 106,820",120810,106820,"SEGMENT:PRODUCTIVITY_BUSINESS_PROCESSES","Productivity and Business Processes"),
        ("INTELLIGENT_CLOUD_REVENUE","Intelligent Cloud revenue",r"Intelligent Cloud\s+Revenue \$ 106,265 \$ 87,464",106265,87464,"SEGMENT:INTELLIGENT_CLOUD","Intelligent Cloud"),
        ("MPC_REVENUE","More Personal Computing revenue",r"More Personal Computing\s+Revenue \$ 54,649 \$ 50,838",54649,50838,"SEGMENT:MORE_PERSONAL_COMPUTING","More Personal Computing"),
    ]:
        rows += [claim(p40,pattern,metric,name,"segment_annual","USD_MILLIONS","FY_CUR",cur,reported=str(cur),scope=scope,scope_type="BUSINESS_SEGMENT",scope_name=sname,concept=CONCEPTS["revenue"]), claim(p40,pattern,metric,name,"segment_annual","USD_MILLIONS","FY_PRI",pri,reported=str(pri),scope=scope,scope_type="BUSINESS_SEGMENT",scope_name=sname,concept=CONCEPTS["revenue"])]
    p55 = "UNIT:MSFT:FY2025Q4:10K:P055:C001"
    for metric,name,pattern,cur,pri in [
        ("CASH_AND_CASH_EQUIVALENTS","Cash and cash equivalents",r"Cash and cash equivalents \$ 30,242 \$ 18,315",30242,18315),
        ("TOTAL_ASSETS","Total assets",r"Total assets \$ 619,003 \$ 512,163",619003,512163),
        ("TOTAL_LIABILITIES","Total liabilities",r"Total liabilities 275,524 243,686",275524,243686),
        ("TOTAL_STOCKHOLDERS_EQUITY","Total stockholders' equity",r"Total stockholders. equity 343,479 268,477",343479,268477),
    ]:
        rows += [claim(p55,pattern,metric,name,"balance_sheet","USD_MILLIONS","BS_CUR",cur,reported=str(cur)), claim(p55,pattern,metric,name,"balance_sheet","USD_MILLIONS","BS_PRI",pri,reported=str(pri))]
    p56 = "UNIT:MSFT:FY2025Q4:10K:P056:C001"
    for metric,name,pattern,cur,pri,concept,sign in [
        ("NET_CASH_FROM_OPERATIONS","Net cash from operations",r"Net cash from operations 136,162 118,548 87,582",136162,118548,CONCEPTS["ocf"],"AS_REPORTED"),
        ("COMMON_STOCK_REPURCHASED","Common stock repurchased",r"Common stock repurchased \(18,420\) \(17,254\) \(22,245\)",18420,17254,CONCEPTS["repurchase"],"OUTFLOW_POSITIVE_MAGNITUDE"),
        ("CASH_DIVIDENDS_PAID","Cash dividends paid",r"Common stock cash dividends paid \(24,082\) \(21,771\) \(19,800\)",24082,21771,CONCEPTS["dividend"],"OUTFLOW_POSITIVE_MAGNITUDE"),
        ("CAPEX_CASH_PAYMENTS","Capital expenditure cash payments",r"Additions to property and equipment \(64,551\) \(44,477\) \(28,107\)",64551,44477,CONCEPTS["capex"],"OUTFLOW_POSITIVE_MAGNITUDE"),
    ]:
        rows += [claim(p56,pattern,metric,name,"cash_flow","USD_MILLIONS","FY_CUR",cur,reported=str(cur),concept=concept,sign=sign), claim(p56,pattern,metric,name,"cash_flow","USD_MILLIONS","FY_PRI",pri,reported=str(pri),concept=concept,sign=sign)]
    base = "UNIT:MSFT:FY2025Q4:ECC:P0958:"
    actuals = [
        ("C001",r"revenue was \$76\.4 billion","TOTAL_REVENUE","Total revenue","income_statement","USD_MILLIONS",76400,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["revenue"],"$76.4 billion"),
        ("C001",r"earnings per share was \$3\.65","DILUTED_EPS","Diluted earnings per share","income_statement","USD_PER_SHARE",3.65,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["eps"],"$3.65"),
        ("C001",r"Microsoft Cloud revenue was \$46\.7 billion","MICROSOFT_CLOUD_REVENUE","Microsoft Cloud revenue","segment_actual","USD_MILLIONS",46700,"SEGMENT:MICROSOFT_CLOUD","BUSINESS_SEGMENT","Microsoft Cloud",CONCEPTS["revenue"],"$46.7 billion"),
        ("C002",r"Revenue from Productivity and Business Processes was \$33\.1 billion","PBP_REVENUE","Productivity and Business Processes revenue","segment_actual","USD_MILLIONS",33100,"SEGMENT:PRODUCTIVITY_BUSINESS_PROCESSES","BUSINESS_SEGMENT","Productivity and Business Processes",CONCEPTS["revenue"],"$33.1 billion"),
        ("C003",r"Revenue was \$29\.9 billion","INTELLIGENT_CLOUD_REVENUE","Intelligent Cloud revenue","segment_actual","USD_MILLIONS",29900,"SEGMENT:INTELLIGENT_CLOUD","BUSINESS_SEGMENT","Intelligent Cloud",CONCEPTS["revenue"],"$29.9 billion"),
        ("C003",r"Revenue was \$13\.5 billion","MPC_REVENUE","More Personal Computing revenue","segment_actual","USD_MILLIONS",13500,"SEGMENT:MORE_PERSONAL_COMPUTING","BUSINESS_SEGMENT","More Personal Computing",CONCEPTS["revenue"],"$13.5 billion"),
        ("C004",r"Capital expenditures were \$24\.2 billion","CAPEX_INCLUDING_FINANCE_LEASES","Capital expenditures including finance leases","capital_investment","USD_MILLIONS",24200,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["capex"],"$24.2 billion"),
        ("C004",r"Cash paid for PP&E was \$17\.1 billion","CAPEX_CASH_PAYMENTS","Capital expenditure cash payments","cash_flow","USD_MILLIONS",17100,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["capex"],"$17.1 billion"),
        ("C004",r"Cash flow from operations was \$42\.6 billion","NET_CASH_FROM_OPERATIONS","Net cash from operations","cash_flow","USD_MILLIONS",42600,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["ocf"],"$42.6 billion"),
        ("C004",r"free cash flow was \$25\.6 billion","FREE_CASH_FLOW","Free cash flow","cash_flow","USD_MILLIONS",25600,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["fcf"],"$25.6 billion"),
        ("C004",r"returned \$9\.4 billion to shareholders","TOTAL_CAPITAL_RETURNED","Total capital returned to shareholders","capital_return","USD_MILLIONS",9400,COMPANY_ID,"COMPANY","Microsoft Corporation","","$9.4 billion"),
    ]
    for c,pat,metric,name,cat,unit,val,scope,stype,sname,concept,reported in actuals:
        rows.append(claim(base+c,pat,metric,name,cat,unit,"Q_CUR",val,reported=reported,scope=scope,scope_type=stype,scope_name=sname,concept=concept,priority=80))
    guides = [
        ("C005",r"Microsoft Cloud gross margin percentage should be roughly 67%","CLOUD_GROSS_MARGIN_GUIDANCE","Microsoft Cloud gross margin guidance","PERCENT",67,None,None,"SEGMENT:MICROSOFT_CLOUD","BUSINESS_SEGMENT","Microsoft Cloud",CONCEPTS["gross_margin"],"roughly 67%","APPROXIMATE"),
        ("C005",r"Q1 capital expenditures to be over \$30 billion","CAPEX_GUIDANCE","Capital expenditure guidance","USD_MILLIONS",30000,None,None,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["capex"],"over $30 billion","LOWER_BOUND"),
        ("C005",r"USD 32\.2 billion to USD 32\.5 billion","PBP_REVENUE_GUIDANCE","Productivity and Business Processes revenue guidance","USD_MILLIONS",None,32200,32500,"SEGMENT:PRODUCTIVITY_BUSINESS_PROCESSES","BUSINESS_SEGMENT","Productivity and Business Processes",CONCEPTS["revenue"],"USD 32.2 billion to USD 32.5 billion","RANGE"),
        ("C006",r"USD 30\.1 billion to USD 30\.4 billion","INTELLIGENT_CLOUD_REVENUE_GUIDANCE","Intelligent Cloud revenue guidance","USD_MILLIONS",None,30100,30400,"SEGMENT:INTELLIGENT_CLOUD","BUSINESS_SEGMENT","Intelligent Cloud",CONCEPTS["revenue"],"USD 30.1 billion to USD 30.4 billion","RANGE"),
        ("C006",r"Q1 revenue growth of approximately 37%","AZURE_REVENUE_GROWTH_GUIDANCE","Azure revenue growth guidance","PERCENT",37,None,None,"PRODUCT:AZURE","PRODUCT","Microsoft Azure",CONCEPTS["revenue"],"approximately 37%","APPROXIMATE"),
        ("C006",r"USD 12\.4 billion to USD 12\.9 billion","MPC_REVENUE_GUIDANCE","More Personal Computing revenue guidance","USD_MILLIONS",None,12400,12900,"SEGMENT:MORE_PERSONAL_COMPUTING","BUSINESS_SEGMENT","More Personal Computing",CONCEPTS["revenue"],"USD 12.4 billion to USD 12.9 billion","RANGE"),
        ("C007",r"COGS of USD 24\.3 billion to USD 24\.5 billion","COGS_GUIDANCE","Cost of revenue guidance","USD_MILLIONS",None,24300,24500,COMPANY_ID,"COMPANY","Microsoft Corporation","","USD 24.3 billion to USD 24.5 billion","RANGE"),
        ("C007",r"operating expense of USD 15\.7 billion to USD 15\.8 billion","OPERATING_EXPENSE_GUIDANCE","Operating expense guidance","USD_MILLIONS",None,15700,15800,COMPANY_ID,"COMPANY","Microsoft Corporation",CONCEPTS["opex"],"USD 15.7 billion to USD 15.8 billion","RANGE"),
        ("C007",r"Q1 effective tax rate to be between 19% and 20%","EFFECTIVE_TAX_RATE_GUIDANCE","Effective tax rate guidance","PERCENT",None,19,20,COMPANY_ID,"COMPANY","Microsoft Corporation","","19% to 20%","RANGE"),
    ]
    for c,pat,metric,name,unit,val,lo,hi,scope,stype,sname,concept,reported,sign in guides:
        rows.append(claim(base+c,pat,metric,name,"management_guidance",unit,"GUIDE",val,lo,hi,reported=reported,scope=scope,scope_type=stype,scope_name=sname,concept=concept,scenario="MANAGEMENT_GUIDANCE",sign=sign,priority=80))
    return rows


def sid(prefix: str, *parts: Any) -> str:
    return f"{prefix}:{hashlib.sha256('␟'.join(str(x) for x in parts).encode()).hexdigest()[:20]}"


def iso(value: str) -> str:
    raw = value.strip().replace("Z", "+00:00")
    try: dt = datetime.fromisoformat(raw)
    except ValueError: dt = datetime.strptime(raw, "%Y-%m-%d")
    if dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def show(value: float | None) -> str:
    if value is None: return ""
    return str(int(value)) if float(value).is_integer() else f"{value:.6f}".rstrip("0").rstrip(".")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream: return [json.loads(x) for x in stream if x.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream: return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore"); writer.writeheader()
        writer.writerows([{key: row.get(key, "") for key in fields} for row in rows])


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class Builder:
    def __init__(self, root: Path, config: dict[str, Any], quarter: str):
        self.root, self.cfg, self.spec, self.quarter = root, config, SPECS[quarter], quarter
        inp = config["inputs"]
        self.docs = {row["node_id"]: row for row in read_jsonl(root / inp["document_nodes"])}
        self.units = {row["unit_id"]: row for row in read_jsonl(root / inp["extraction_units"])}
        self.entities = {row["entity_id"]: row for row in read_csv(root / inp["entity_nodes"])}
        self.events = {row["event_id"]: row for row in read_csv(root / inp["event_nodes"])}
        self.assertions: list[dict[str, Any]] = []
        self.metrics: dict[str, dict[str, Any]] = {}

    def extract(self, row: dict[str, Any]) -> None:
        unit = self.units[row["unit"]]
        match = re.search(row["pattern"], unit["content"], re.I | re.M | re.S)
        if not match: raise ValueError(f"Evidence not found in {row['unit']}: {row['pattern']}")
        doc = self.docs[unit["source_document_id"]]
        metric_id = "METRIC:" + row["metric"]
        version = self.spec["version"]
        self.metrics[metric_id] = {
            "metric_id": metric_id, "metric_name": row["name"], "category": row["category"],
            "canonical_unit": row["measure_unit"], "financial_concept_id": row["concept"],
            "description": row["name"], "sign_convention": row["sign"],
            "source_priority": f"{self.spec['sec_form']} > EARNINGS_CALL > NEWS_EXCLUDED",
            "included_reason": "Objective reported value or explicit management guidance", "dataset_version": version,
        }
        period_info = self.spec["periods"][row["period_name"]]
        assertion_id = sid("ASSERTION", metric_id, row["scope"], period_info["key"], row["scenario"], row["unit"], match.start())
        self.assertions.append({
            **row, "assertion_id": assertion_id, "metric_id": metric_id,
            "source_unit_id": row["unit"], "source_document_id": unit["source_document_id"],
            "source_document_type": unit["document_type"], "evidence_text": match.group(0),
            "start": match.start(), "end": match.end(),
            "document_start": int(unit["document_char_start"]) + match.start(),
            "document_end": int(unit["document_char_start"]) + match.end(),
            "available_time": iso(unit["available_time"]), "provenance": unit["provenance_locator"],
            "source_sha": unit["content_sha256"], "accounting_basis": "US_GAAP" if unit["document_type"].startswith("SEC_") else "MANAGEMENT_REPORTED",
        })

    def canonicalize(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        periods, version = self.spec["periods"], self.spec["version"]
        grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for item in self.assertions:
            grouped[(item["metric_id"], item["scope"], periods[item["period_name"]]["key"], item["scenario"])].append(item)
        nodes, evidence, reconciliations = [], [], []
        for key, items in sorted(grouped.items()):
            items.sort(key=lambda x: (-x["priority"], x["available_time"], x["assertion_id"]))
            primary, p = items[0], periods[items[0]["period_name"]]
            attr_id, evidence_ids = sid("ATTR", *key), []
            for index, item in enumerate(items):
                evidence_id = sid("ATTR_EVIDENCE", attr_id, item["assertion_id"]); evidence_ids.append(evidence_id)
                evidence.append({
                    "evidence_id": evidence_id, "attribute_id": attr_id, "evidence_role": "PRIMARY" if index == 0 else "CORROBORATING",
                    "source_document_id": item["source_document_id"], "source_document_type": item["source_document_type"],
                    "source_unit_id": item["source_unit_id"], "evidence_text": item["evidence_text"],
                    "unit_char_start": item["start"], "unit_char_end": item["end"],
                    "document_char_start": item["document_start"], "document_char_end": item["document_end"],
                    "available_time": item["available_time"], "reported_value_text": item["reported"],
                    "extraction_method": "DETERMINISTIC_EVIDENCE_EXTRACTION", "provenance_locator": item["provenance"],
                    "source_content_sha256": item["source_sha"], "dataset_version": version,
                })
            docs = sorted({item["source_document_id"] for item in items})
            nodes.append({
                "attribute_id": attr_id, "layer": "ATTRIBUTE", "node_type": "AttributeObservation",
                "company_id": COMPANY_ID, "quarter_id": self.spec["quarter_id"], "metric_id": primary["metric_id"],
                "metric_name": primary["name"], "metric_category": primary["category"], "financial_concept_id": primary["concept"],
                "scope_key": primary["scope"], "scope_type": primary["scope_type"], "scope_name": primary["scope_name"],
                "linked_scope_entity_id": primary["scope"], "value_numeric": show(primary["value"]),
                "value_low": show(primary["low"]), "value_high": show(primary["high"]), "value_text": primary["text"],
                "unit": primary["measure_unit"], "currency": "USD" if primary["measure_unit"].startswith("USD") else "",
                "sign_convention": primary["sign"], "period_key": p["key"], "period_type": p["kind"],
                "period_start": p["start"], "period_end": p["end"], "as_of_date": p["asof"],
                "fiscal_year": p["fy"], "fiscal_quarter": p["fq"], "comparison_role": p["role"],
                "scenario": primary["scenario"], "accounting_basis": primary["accounting_basis"],
                "available_time_first": min(item["available_time"] for item in items),
                "primary_source_document_id": primary["source_document_id"], "primary_source_unit_id": primary["source_unit_id"],
                "source_document_count": len(docs), "evidence_count": len(items),
                "supporting_document_ids_json": json.dumps(docs), "calculation_expression": "",
                "status": "AUTO_VERIFIED_CROSS_SOURCE" if len(docs) > 1 else "SOURCE_VERIFIED",
                "confidence": "0.99" if primary["source_document_type"].startswith("SEC_") else "0.94",
                "dataset_version": version,
            })
            if len(items) > 1 and primary["value"] is not None:
                for other in items[1:]:
                    if other["value"] is None: continue
                    tolerance = 0.011 if primary["measure_unit"] == "USD_PER_SHARE" else 0.2 if primary["measure_unit"] == "PERCENT" else 600.0
                    diff = abs(float(primary["value"]) - float(other["value"]))
                    reconciliations.append({
                        "reconciliation_id": sid("RECON", attr_id, other["assertion_id"]), "attribute_id": attr_id,
                        "metric_id": primary["metric_id"], "scope_key": primary["scope"], "period_key": p["key"],
                        "primary_document_id": primary["source_document_id"], "primary_value": show(primary["value"]),
                        "secondary_document_id": other["source_document_id"], "secondary_value": show(other["value"]),
                        "unit": primary["measure_unit"], "absolute_difference": show(diff), "allowed_tolerance": show(tolerance),
                        "verdict": "MATCH" if diff <= tolerance else "MISMATCH",
                        "note": "SEC precise value is canonical; rounded earnings-call value is corroborating evidence.", "dataset_version": version,
                    })
        return nodes, evidence, reconciliations

    def build_edges(self, nodes: list[dict[str, Any]], evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_attr: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in evidence: by_attr[item["attribute_id"]].append(item)
        all_ids = set(self.docs) | set(self.entities) | set(self.events) | {row["attribute_id"] for row in nodes}
        result = []
        for node in nodes:
            evs = by_attr[node["attribute_id"]]; primary = next(row["evidence_id"] for row in evs if row["evidence_role"] == "PRIMARY")
            relations = [(COMPANY_ID,node["attribute_id"],"HAS_ATTRIBUTE"),(node["primary_source_document_id"],node["attribute_id"],"EVIDENCES_ATTRIBUTE")]
            if node["scope_key"] != COMPANY_ID and node["scope_key"] in all_ids: relations.append((node["scope_key"],node["attribute_id"],"HAS_ATTRIBUTE"))
            if node["financial_concept_id"] and node["financial_concept_id"] in all_ids: relations.append((node["attribute_id"],node["financial_concept_id"],"OBSERVES_FINANCIAL_CONCEPT"))
            for source, target, relation in relations:
                result.append({"edge_id":sid("ATTR_EDGE",source,target,relation),"source_id":source,"target_id":target,"relation_type":relation,"primary_evidence_id":primary,"supporting_evidence_ids_json":json.dumps([row["evidence_id"] for row in evs]),"confidence":node["confidence"],"status":"VERIFIED","dataset_version":self.spec["version"]})
        return sorted({row["edge_id"]: row for row in result}.values(), key=lambda row: row["edge_id"])

    def run(self) -> dict[str, Any]:
        for row in q1_claims() if self.quarter == "Q1" else q4_claims(): self.extract(row)
        nodes, evidence, reconciliations = self.canonicalize(); edges = self.build_edges(nodes, evidence)
        output = self.root / self.cfg["output_directory"]; output.mkdir(parents=True, exist_ok=True)
        metric_fields = ["metric_id","metric_name","category","canonical_unit","financial_concept_id","description","sign_convention","source_priority","included_reason","dataset_version"]
        recon_fields = ["reconciliation_id","attribute_id","metric_id","scope_key","period_key","primary_document_id","primary_value","secondary_document_id","secondary_value","unit","absolute_difference","allowed_tolerance","verdict","note","dataset_version"]
        write_csv(output/"attribute_nodes.csv",nodes,NODE_FIELDS); write_csv(output/"attribute_edges.csv",edges,EDGE_FIELDS)
        write_csv(output/"attribute_evidence_spans.csv",evidence,EVID_FIELDS)
        write_csv(output/"metric_dictionary.csv",sorted(self.metrics.values(),key=lambda row:row["metric_id"]),metric_fields)
        write_csv(output/"reconciliation_report.csv",reconciliations,recon_fields)
        (output/"attribute_assertions.jsonl").write_text("".join(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n" for row in self.assertions),encoding="utf-8")
        all_ids = set(self.docs)|set(self.entities)|set(self.events)|{row["attribute_id"] for row in nodes}
        checks = {
            "all_attributes_have_evidence": {row["attribute_id"] for row in evidence} == {row["attribute_id"] for row in nodes},
            "all_evidence_offsets_exact": all(self.units[row["source_unit_id"]]["content"][int(row["unit_char_start"]):int(row["unit_char_end"])] == row["evidence_text"] for row in evidence),
            "all_attributes_have_company_edge": {row["target_id"] for row in edges if row["source_id"]==COMPANY_ID and row["relation_type"]=="HAS_ATTRIBUTE"} == {row["attribute_id"] for row in nodes},
            "no_news_formal_attributes": not any(row["source_document_type"]=="NEWS" for row in evidence),
            "no_orphan_edges": all(row["source_id"] in all_ids and row["target_id"] in all_ids for row in edges),
            "all_available_by_graph_as_of": all(iso(row["available_time"]) <= self.cfg["graph_as_of"] for row in evidence),
            "key_revenue_value_present": any(row["metric_id"]=="METRIC:TOTAL_REVENUE" and row["comparison_role"]=="CURRENT" for row in nodes),
            "guidance_present": any(row["scenario"]=="MANAGEMENT_GUIDANCE" for row in nodes),
            "reconciliations_pass": all(row["verdict"]=="MATCH" for row in reconciliations),
        }
        report = {"dataset_version":self.spec["version"],"verification_status":"VERIFIED" if all(checks.values()) else "FAILED","checks":checks,"counts":{"attribute_nodes":len(nodes),"attribute_edges":len(edges),"evidence_spans":len(evidence),"metric_definitions":len(self.metrics),"reconciliations":len(reconciliations),"news_sourced_formal_attributes":0,"by_category":dict(Counter(row["metric_category"] for row in nodes)),"by_scenario":dict(Counter(row["scenario"] for row in nodes))},"notes":[f"{self.spec['sec_form']} is canonical for historical values.","Earnings-call values provide quarterly actuals, corroboration and management guidance.","News does not create formal numeric attributes.","Extraction units are processing artifacts, not graph nodes."]}
        write_json(output/"stage3_quality_report.json",report)
        write_json(output/"source_manifest.json",{"dataset_version":self.spec["version"],"input_documents":[self.spec["sec_id"],self.spec["ecc_id"]],"source_policy":f"{self.spec['sec_form']} > EARNINGS_CALL > NEWS_EXCLUDED","generated_files":sorted(path.name for path in output.iterdir() if path.is_file())})
        (output/"README.md").write_text(f"# Microsoft FY2025 {self.quarter} 属性层\n\n本层保存带期间、单位、具体数值和精确证据偏移的客观属性。{self.spec['sec_form']} 是历史数值主来源，电话会用于季度实际值、交叉核验与管理层指引；新闻不生成正式数值属性。\n",encoding="utf-8")
        if report["verification_status"] != "VERIFIED": raise RuntimeError(json.dumps(checks,ensure_ascii=False))
        return report


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--project-root",type=Path,required=True); parser.add_argument("--config",type=Path,required=True); parser.add_argument("--quarter",choices=["Q1","Q4"],required=True)
    args=parser.parse_args(); cfg=json.loads(args.config.read_text(encoding="utf-8")); print(json.dumps(Builder(args.project_root.resolve(),cfg,args.quarter).run(),ensure_ascii=False,indent=2))


if __name__ == "__main__": main()
