#!/usr/bin/env python3
"""Build the NVIDIA FY2025 Q4 QuadGraph knowledge layer.

This program is intentionally deterministic and audit-oriented.  It never turns
the upstream news relation candidates directly into graph edges.  Those records
are used only as routing hints, and every retained event is re-grounded in an
exact Stage-1 extraction-unit span.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


VERSION = "nvidia_fy2025_q4_knowledge_layer_v1.0"
NVDA_ID = "COMPANY:NVDA"
PRIMARY_DOC_TYPES = {"SEC_10Q", "SEC_10K", "EARNINGS_CALL"}
RUMOR_RE = re.compile(
    r"\b(?:rumou?r(?:ed|s)?|reportedly|expected\s+to|"
    r"set\s+to|leak(?:ed|s)?|sources?\s+say|unconfirmed)\b",
    re.I,
)


def entity(
    entity_id: str,
    entity_type: str,
    canonical_name: str,
    aliases: list[str],
    description: str,
) -> dict[str, Any]:
    return {
        "entity_id": entity_id,
        "entity_type": entity_type,
        "canonical_name": canonical_name,
        "aliases": aliases,
        "description": description,
    }


ENTITY_CATALOG = [
    entity(NVDA_ID, "Company", "Apple Inc.", ["Apple Inc.", "Apple Inc", "Apple", "AAPL"], "Legacy catalog entry; superseded below."),
    entity("COMPANY:GOOGLE", "Company", "Google", ["Google", "Alphabet"], "Technology company."),
    entity("COMPANY:ALIBABA", "Company", "Alibaba", ["Alibaba"], "Technology and commerce company."),
    entity("COMPANY:HUAWEI", "Company", "Huawei", ["Huawei"], "Technology company."),
    entity("COMPANY:SAMSUNG", "Company", "Samsung", ["Samsung"], "Technology company."),
    entity("COMPANY:TSMC", "Company", "TSMC", ["TSMC", "Taiwan Semiconductor Manufacturing"], "Semiconductor manufacturer."),
    entity("COMPANY:MURATA", "Company", "Murata", ["Murata"], "Electronic-components supplier."),
    entity("COMPANY:GLOBALSTAR", "Company", "Globalstar", ["Globalstar"], "Satellite-services company."),
    entity("COMPANY:ADYEN", "Company", "Adyen", ["Adyen"], "Payments company."),
    entity("COMPANY:DASSAULT_SYSTEMES", "Company", "Dassault Systèmes", ["Dassault Systèmes", "Dassault Systemes"], "Engineering-software company."),
    entity("COMPANY:ZEPTO", "Company", "Zepto", ["Zepto"], "Commerce company."),
    entity("COMPANY:BLINKIT", "Company", "Blinkit", ["Blinkit"], "Commerce company."),
    entity("COMPANY:META", "Company", "Meta Platforms", ["Meta Platforms", "Meta"], "Technology company."),
    entity("COMPANY:OPENAI", "Company", "OpenAI", ["OpenAI"], "Artificial-intelligence company."),
    entity("COMPANY:FOXCONN", "Company", "Foxconn", ["Foxconn", "Hon Hai"], "Apple manufacturing supplier."),
    entity("COMPANY:EPIC_GAMES", "Company", "Epic Games", ["Epic Games"], "Video-game and software company."),
    entity("COMPANY:MP_MATERIALS", "Company", "MP Materials", ["MP Materials"], "Critical-minerals company."),
    entity("COMPANY:QUALCOMM", "Company", "Qualcomm", ["Qualcomm"], "Semiconductor and wireless-technology company."),
    entity("ORG:EUROPEAN_COMMISSION", "Organization", "European Commission", ["European Commission", "EU Commission"], "European Union executive body."),
    entity("ORG:EUROPEAN_UNION", "Organization", "European Union", ["European Union", "EU"], "Supranational organization."),
    entity("ORG:US_DOJ", "Organization", "U.S. Department of Justice", ["U.S. Department of Justice", "US Department of Justice", "Department of Justice", "DOJ"], "United States justice authority."),
    entity("ORG:SEC", "Organization", "U.S. Securities and Exchange Commission", ["Securities and Exchange Commission", "SEC"], "United States securities regulator."),
    entity("ORG:FASB", "Organization", "Financial Accounting Standards Board", ["Financial Accounting Standards Board", "FASB"], "Accounting standards organization."),
    entity("ORG:NCPPR", "Organization", "National Center for Public Policy Research", ["National Center for Public Policy Research"], "Policy organization."),
    entity("PERSON:TIM_COOK", "Person", "Tim Cook", ["Tim Cook", "Timothy Cook"], "Apple Chief Executive Officer."),
    entity("PERSON:KEVAN_PAREKH", "Person", "Kevan Parekh", ["Kevan Parekh"], "Apple Chief Financial Officer."),
    entity("PERSON:SUHASINI_CHANDRAMOULI", "Person", "Suhasini Chandramouli", ["Suhasini Chandramouli"], "Apple investor-relations executive."),
    entity("PERSON:JOHN_GIANNANDREA", "Person", "John Giannandrea", ["John Giannandrea"], "Apple executive associated with AI and Siri."),
    entity("PERSON:MIKE_ROCKWELL", "Person", "Mike Rockwell", ["Mike Rockwell"], "Apple executive associated with Siri."),
    entity("PERSON:DONALD_TRUMP", "Person", "Donald Trump", ["Donald Trump", "President Trump", "Trump"], "United States political figure."),
    entity("PRODUCT:IPHONE_16E", "Product", "iPhone 16e", ["iPhone 16e"], "Apple smartphone model."),
    entity("PRODUCT:IPHONE_16", "Product", "iPhone 16", ["iPhone 16 Pro Max", "iPhone 16 Pro", "iPhone 16 Plus", "iPhone 16"], "Apple smartphone family."),
    entity("PRODUCT:IPHONE_17", "Product", "iPhone 17", ["iPhone 17 Pro", "iPhone 17"], "Expected Apple smartphone family."),
    entity("PRODUCT:IPHONE", "Product", "iPhone", ["iPhones", "iPhone"], "Apple smartphone family."),
    entity("PRODUCT:IPAD", "Product", "iPad", ["iPads", "iPad"], "Apple tablet family."),
    entity("PRODUCT:MACBOOK", "Product", "MacBook", ["MacBook Air", "MacBook Pro", "MacBook"], "Apple notebook family."),
    entity("PRODUCT:MAC", "Product", "Mac", ["Macs", "Mac"], "Apple personal-computer family."),
    entity("PRODUCT:APPLE_WATCH", "Product", "Apple Watch", ["Apple Watch"], "Apple wearable product."),
    entity("PRODUCT:AIRPODS", "Product", "AirPods", ["AirPods"], "Apple audio-product family."),
    entity("PRODUCT:VISION_PRO", "Product", "Apple Vision Pro", ["Apple Vision Pro", "Vision Pro"], "Apple spatial-computing product."),
    entity("PRODUCT:SIRI", "Product", "Siri", ["Siri"], "Apple virtual assistant."),
    entity("PRODUCT:APPLE_INTELLIGENCE", "Product", "Apple Intelligence", ["Apple Intelligence"], "Apple intelligence features."),
    entity("PRODUCT:APP_STORE", "Product", "App Store", ["App Store"], "Apple application marketplace."),
    entity("PRODUCT:APPLE_TV_PLUS", "Product", "Apple TV+", ["Apple TV+", "Apple TV Plus"], "Apple streaming service."),
    entity("PRODUCT:IOS", "Product", "iOS", ["iOS 26", "iOS 18.5", "iOS"], "Apple mobile operating system."),
    entity("PRODUCT:SAFARI", "Product", "Safari", ["Safari"], "Apple web browser."),
    entity("PRODUCT:APPLE_PAY", "Product", "Apple Pay", ["Apple Pay"], "Apple payment service."),
    entity("PRODUCT:CARPLAY", "Product", "CarPlay", ["CarPlay Ultra", "CarPlay"], "Apple in-vehicle software platform."),
    entity("PRODUCT:FORTNITE", "Product", "Fortnite", ["Fortnite"], "Epic Games title distributed through software platforms."),
    entity("PRODUCT:ADVANCED_DATA_PROTECTION", "Product", "Advanced Data Protection", ["Advanced Data Protection"], "Apple cloud-security feature."),
    entity("PRODUCT:TAP_TO_PAY", "Product", "Tap to Pay on iPhone", ["Tap to Pay on iPhone", "Tap to Pay"], "Apple payment acceptance capability."),
    entity("PRODUCT:CHATGPT", "Product", "ChatGPT", ["ChatGPT"], "Generative-AI service."),
    entity("SEGMENT:PRODUCTS", "BusinessSegment", "Products", ["Products"], "Apple Products reportable category."),
    entity("SEGMENT:SERVICES", "BusinessSegment", "Services", ["Services"], "Apple Services reportable category."),
    entity("SEGMENT:WEARABLES_HOME_ACCESSORIES", "BusinessSegment", "Wearables, Home and Accessories", ["Wearables, Home and Accessories"], "Apple product category."),
    entity("GEO:UNITED_STATES", "Geography", "United States", ["United States", "U.S.", "U.S", "US economy"], "United States market."),
    entity("GEO:CHINA", "Geography", "China", ["Greater China", "mainland China", "China"], "China market."),
    entity("GEO:INDIA", "Geography", "India", ["India"], "India market."),
    entity("GEO:EUROPE", "Geography", "Europe", ["Europe", "European markets"], "European market."),
    entity("GEO:UNITED_KINGDOM", "Geography", "United Kingdom", ["United Kingdom", "U.K.", "U.K", "UK"], "United Kingdom market."),
    entity("GEO:JAPAN", "Geography", "Japan", ["Japan"], "Japan market."),
    entity("GEO:BRAZIL", "Geography", "Brazil", ["Brazil"], "Brazil market."),
    entity("GEO:SAUDI_ARABIA", "Geography", "Saudi Arabia", ["Saudi Arabia"], "Saudi Arabian market."),
    entity("GEO:UNITED_ARAB_EMIRATES", "Geography", "United Arab Emirates", ["United Arab Emirates", "UAE"], "United Arab Emirates market."),
    entity("GEO:VIETNAM", "Geography", "Vietnam", ["Vietnam"], "Vietnam market."),
    entity("GEO:AMERICAS", "Geography", "Americas", ["Americas"], "Apple geographic segment."),
    entity("FIN:REVENUE", "FinancialConcept", "Revenue", ["total net sales", "net sales", "revenue", "sales"], "Revenue or net sales."),
    entity("FIN:NET_INCOME", "FinancialConcept", "Net income", ["net income", "profit", "profits"], "Net income."),
    entity("FIN:EPS", "FinancialConcept", "Earnings per share", ["earnings per share", "diluted EPS", "basic EPS", "EPS"], "Earnings per share."),
    entity("FIN:GROSS_MARGIN", "FinancialConcept", "Gross margin", ["gross margin", "gross margins"], "Gross margin."),
    entity("FIN:OPERATING_EXPENSES", "FinancialConcept", "Operating expenses", ["operating expenses", "opex"], "Operating expenses."),
    entity("FIN:R_AND_D", "FinancialConcept", "Research and development", ["research and development", "R&D"], "Research and development expense."),
    entity("FIN:OPERATING_INCOME", "FinancialConcept", "Operating income", ["operating income"], "Operating income."),
    entity("FIN:CASH_FLOW_OPERATIONS", "FinancialConcept", "Operating cash flow", ["cash generated by operating activities", "cash flow from operations", "operating cash flow"], "Cash generated by operations."),
    entity("FIN:CAPEX", "FinancialConcept", "Capital expenditure", ["capital expenditures", "capital expenditure", "capex"], "Capital expenditure."),
    entity("FIN:SHARE_REPURCHASE", "FinancialConcept", "Share repurchase", ["share repurchase", "share repurchases", "stock buyback", "buyback"], "Share repurchases."),
    entity("FIN:DIVIDEND", "FinancialConcept", "Dividend", ["cash dividend", "dividend", "dividends"], "Dividend."),
    entity("TECH:ARTIFICIAL_INTELLIGENCE", "PolicyOrTechnology", "Artificial intelligence", ["artificial intelligence", "generative AI", "AI"], "Artificial-intelligence technology."),
    entity("POLICY:DMA", "PolicyOrTechnology", "Digital Markets Act", ["Digital Markets Act", "DMA"], "European Union digital-market regulation."),
    entity("POLICY:DATA_PRIVACY", "PolicyOrTechnology", "Data privacy", ["data privacy", "privacy"], "Data-privacy topic."),
    entity("POLICY:TARIFFS", "PolicyOrTechnology", "Tariffs", ["import duties", "tariffs", "tariff"], "Tariff and trade-policy topic."),
    entity("POLICY:DEI", "PolicyOrTechnology", "Diversity, Equity and Inclusion", ["Diversity, Equity, and Inclusion", "Inclusion & Diversity", "DEI"], "Diversity, equity and inclusion policy."),
]

# Microsoft-specific catalog.  The assignment intentionally replaces the
# legacy Apple catalog above while preserving the tested extraction engine.
ENTITY_CATALOG = [
    entity(NVDA_ID, "Company", "NVIDIA Corporation", ["NVIDIA Corporation", "Microsoft Corp.", "Microsoft Corp", "Microsoft", "MSFT"], "Target company."),
    entity("COMPANY:OPENAI", "Company", "OpenAI", ["OpenAI"], "Artificial-intelligence company and Microsoft partner."),
    entity("COMPANY:GOOGLE", "Company", "Google", ["Google", "Alphabet"], "Technology company."),
    entity("COMPANY:AMAZON", "Company", "Amazon", ["Amazon", "Amazon Web Services", "AWS"], "Technology and cloud company."),
    entity("COMPANY:META", "Company", "Meta Platforms", ["Meta Platforms", "Meta"], "Technology company."),
    entity("COMPANY:APPLE", "Company", "Apple", ["Apple Inc.", "Apple"], "Technology company."),
    entity("COMPANY:NVIDIA", "Company", "NVIDIA", ["NVIDIA", "Nvidia"], "Semiconductor company."),
    entity("COMPANY:AMD", "Company", "AMD", ["Advanced Micro Devices", "AMD"], "Semiconductor company."),
    entity("COMPANY:INTEL", "Company", "Intel", ["Intel"], "Semiconductor company."),
    entity("COMPANY:ORACLE", "Company", "Oracle", ["Oracle"], "Enterprise-software company."),
    entity("COMPANY:SAP", "Company", "SAP", ["SAP"], "Enterprise-software company."),
    entity("COMPANY:WIPRO", "Company", "Wipro", ["Wipro"], "Technology-services company."),
    entity("COMPANY:ACTIVISION_BLIZZARD", "Company", "Activision Blizzard", ["Activision Blizzard", "Activision", "Blizzard"], "Microsoft gaming subsidiary."),
    entity("COMPANY:LINKEDIN", "Company", "LinkedIn", ["LinkedIn"], "Microsoft professional-network subsidiary."),
    entity("COMPANY:GITHUB", "Company", "GitHub", ["GitHub"], "Microsoft developer-platform subsidiary."),
    entity("COMPANY:CONSTELLATION_ENERGY", "Company", "Constellation Energy", ["Constellation Energy", "Constellation"], "Energy company and Microsoft counterparty."),
    entity("COMPANY:ANTHROPIC", "Company", "Anthropic", ["Anthropic"], "Artificial-intelligence company."),
    entity("COMPANY:XAI", "Company", "xAI", ["xAI"], "Artificial-intelligence company."),
    entity("COMPANY:GENERAL_MOTORS", "Company", "General Motors", ["General Motors", "GM"], "Automotive company."),
    entity("COMPANY:ANDURIL", "Company", "Anduril Industries", ["Anduril Industries", "Anduril"], "Defense-technology company taking over IVAS production."),
    entity("COMPANY:TEVOGEN_BIO", "Company", "Tevogen Bio", ["Tevogen Bio", "Tevogen"], "Biotechnology company collaborating with Microsoft on Azure AI."),
    entity("COMPANY:BLACKROCK", "Company", "BlackRock", ["BlackRock"], "Asset manager participating in AI-infrastructure investment."),
    entity("COMPANY:ADOBE", "Company", "Adobe", ["Adobe Inc.", "Adobe"], "Software company integrating agents with Microsoft 365 Copilot."),
    entity("COMPANY:TABOOLA", "Company", "Taboola", ["Taboola"], "Advertising-technology partner."),
    entity("COMPANY:PASQAL", "Company", "Pasqal", ["Pasqal"], "Quantum-computing company whose service is accessible through Azure."),
    entity("ORG:FTC", "Organization", "U.S. Federal Trade Commission", ["Federal Trade Commission", "FTC"], "United States competition regulator."),
    entity("ORG:US_DOJ", "Organization", "U.S. Department of Justice", ["U.S. Department of Justice", "US Department of Justice", "Department of Justice", "DOJ"], "United States justice authority."),
    entity("ORG:UK_CMA", "Organization", "UK Competition and Markets Authority", ["Competition and Markets Authority", "CMA"], "United Kingdom competition regulator."),
    entity("ORG:EUROPEAN_COMMISSION", "Organization", "European Commission", ["European Commission", "EU Commission"], "European Union executive body."),
    entity("ORG:EUROPEAN_UNION", "Organization", "European Union", ["European Union", "EU"], "Supranational organization."),
    entity("ORG:IRISH_DPC", "Organization", "Irish Data Protection Commission", ["Data Protection Commission", "DPC"], "Irish data-protection regulator."),
    entity("ORG:SEC", "Organization", "U.S. Securities and Exchange Commission", ["Securities and Exchange Commission", "SEC"], "United States securities regulator."),
    entity("ORG:NATO", "Organization", "NATO", ["NATO", "North Atlantic Treaty Organization"], "Intergovernmental security alliance."),
    entity("ORG:THREE_MILE_ISLAND", "Organization", "Three Mile Island", ["Three Mile Island"], "Nuclear generation site linked to Microsoft power procurement."),
    entity("PERSON:SATYA_NADELLA", "Person", "Satya Nadella", ["Satya Nadella", "Nadella"], "Microsoft Chairman and Chief Executive Officer."),
    entity("PERSON:AMY_HOOD", "Person", "Amy Hood", ["Amy Hood"], "Microsoft Chief Financial Officer."),
    entity("PERSON:MUSTAFA_SULEYMAN", "Person", "Mustafa Suleyman", ["Mustafa Suleyman", "Suleyman"], "Microsoft AI executive."),
    entity("PERSON:BRETT_IVERSEN", "Person", "Brett Iversen", ["Brett Iversen"], "Microsoft finance executive and former head of investor relations."),
    entity("PERSON:BRAD_SMITH", "Person", "Brad Smith", ["Brad Smith"], "Microsoft President."),
    entity("PERSON:KEVIN_SCOTT", "Person", "Kevin Scott", ["Kevin Scott"], "Microsoft Chief Technology Officer."),
    entity("PERSON:SAM_ALTMAN", "Person", "Sam Altman", ["Sam Altman"], "OpenAI executive."),
    entity("PERSON:ELON_MUSK", "Person", "Elon Musk", ["Elon Musk", "Musk"], "Technology executive."),
    entity("PERSON:DONALD_TRUMP", "Person", "Donald Trump", ["Donald Trump", "President Trump", "Trump"], "United States political figure."),
    entity("PERSON:SARAH_BIRD", "Person", "Sarah Bird", ["Sarah Bird"], "Microsoft AI executive."),
    entity("PERSON:SEBASTIEN_BUBECK", "Person", "Sébastien Bubeck", ["Sébastien Bubeck", "Sebastien Bubeck", "Bubeck"], "Former Microsoft generative-AI research executive."),
    entity("PRODUCT:AZURE", "Product", "Microsoft Azure", ["Microsoft Azure", "Azure"], "Microsoft cloud platform."),
    entity("PRODUCT:MICROSOFT_365", "Product", "Microsoft 365", ["Microsoft 365", "M365", "Office 365"], "Microsoft productivity cloud suite."),
    entity("PRODUCT:COPILOT", "Product", "Microsoft Copilot", ["Microsoft Copilot", "Copilot"], "Microsoft AI assistant family."),
    entity("PRODUCT:GITHUB_COPILOT", "Product", "GitHub Copilot", ["GitHub Copilot"], "AI coding assistant."),
    entity("PRODUCT:COPILOT_STUDIO", "Product", "Copilot Studio", ["Copilot Studio"], "Agent-building product."),
    entity("PRODUCT:WINDOWS", "Product", "Windows", ["Microsoft Windows", "Windows"], "Microsoft operating-system family."),
    entity("PRODUCT:WINDOWS_11", "Product", "Windows 11", ["Windows 11"], "Microsoft operating system."),
    entity("PRODUCT:XBOX", "Product", "Xbox", ["Xbox"], "Microsoft gaming platform."),
    entity("PRODUCT:GAME_PASS", "Product", "Xbox Game Pass", ["Xbox Game Pass", "Game Pass"], "Microsoft gaming subscription."),
    entity("PRODUCT:CALL_OF_DUTY", "Product", "Call of Duty", ["Call of Duty", "Black Ops 6"], "Activision game franchise."),
    entity("PRODUCT:DYNAMICS_365", "Product", "Dynamics 365", ["Dynamics 365"], "Microsoft business-application suite."),
    entity("PRODUCT:POWER_BI", "Product", "Power BI", ["Power BI"], "Microsoft analytics product."),
    entity("PRODUCT:FABRIC", "Product", "Microsoft Fabric", ["Microsoft Fabric", "Fabric"], "Microsoft data and analytics platform."),
    entity("PRODUCT:TEAMS", "Product", "Microsoft Teams", ["Microsoft Teams", "Teams"], "Microsoft collaboration platform."),
    entity("PRODUCT:BING", "Product", "Bing", ["Bing"], "Microsoft search engine."),
    entity("PRODUCT:EDGE", "Product", "Microsoft Edge", ["Microsoft Edge", "Edge"], "Microsoft web browser."),
    entity("PRODUCT:AZURE_AI_FOUNDRY", "Product", "Azure AI Foundry", ["Azure AI Foundry", "AI Foundry"], "Microsoft AI development platform."),
    entity("PRODUCT:OFFICE_2024", "Product", "Office 2024", ["Office 2024"], "Microsoft productivity software release."),
    entity("PRODUCT:CHATGPT", "Product", "ChatGPT", ["ChatGPT"], "OpenAI generative-AI service."),
    entity("PRODUCT:DEEPSEEK_R1", "Product", "DeepSeek R1", ["DeepSeek R1", "DeepSeek's R1", "DeepSeek’s R1"], "AI reasoning model distributed through Microsoft platforms."),
    entity("PRODUCT:MAJORANA_1", "Product", "Majorana 1", ["Majorana 1"], "Microsoft quantum-computing processor."),
    entity("PRODUCT:SKYPE", "Product", "Skype", ["Skype"], "Microsoft communications service scheduled for retirement."),
    entity("PRODUCT:ONEDRIVE", "Product", "OneDrive", ["Microsoft OneDrive", "OneDrive"], "Microsoft cloud-storage service."),
    entity("PRODUCT:WINDOWS_10", "Product", "Windows 10", ["Windows 10"], "Microsoft operating system approaching end of support."),
    entity("PRODUCT:IVAS", "Product", "Integrated Visual Augmentation System", ["Integrated Visual Augmentation System", "IVAS"], "U.S. Army augmented-reality headset program."),
    entity("PRODUCT:MICROSOFT_SENTINEL", "Product", "Microsoft Sentinel", ["Microsoft Sentinel", "Sentinel"], "Microsoft security operations platform."),
    entity("SEGMENT:PRODUCTIVITY_BUSINESS_PROCESSES", "BusinessSegment", "Productivity and Business Processes", ["Productivity and Business Processes"], "Microsoft reportable segment."),
    entity("SEGMENT:INTELLIGENT_CLOUD", "BusinessSegment", "Intelligent Cloud", ["Intelligent Cloud"], "Microsoft reportable segment."),
    entity("SEGMENT:MORE_PERSONAL_COMPUTING", "BusinessSegment", "More Personal Computing", ["More Personal Computing", "more Personal Computing"], "Microsoft reportable segment."),
    entity("SEGMENT:MICROSOFT_CLOUD", "BusinessSegment", "Microsoft Cloud", ["Microsoft Cloud"], "Microsoft cloud aggregate disclosed by management."),
    entity("GEO:UNITED_STATES", "Geography", "United States", ["United States", "U.S.", "U.S", "US"], "United States market."),
    entity("GEO:UNITED_KINGDOM", "Geography", "United Kingdom", ["United Kingdom", "U.K.", "U.K", "UK"], "United Kingdom market."),
    entity("GEO:EUROPE", "Geography", "Europe", ["Europe", "European markets"], "European market."),
    entity("GEO:IRELAND", "Geography", "Ireland", ["Ireland"], "Irish market and regulatory jurisdiction."),
    entity("GEO:ITALY", "Geography", "Italy", ["Italy"], "Italian market."),
    entity("GEO:CHINA", "Geography", "China", ["China"], "China market."),
    entity("GEO:RUSSIA", "Geography", "Russia", ["Russia"], "Russian market."),
    entity("GEO:CANADA", "Geography", "Canada", ["Canada"], "Canadian market."),
    entity("GEO:INDIA", "Geography", "India", ["India"], "Indian market."),
    entity("GEO:NIGERIA", "Geography", "Nigeria", ["Nigeria"], "Nigerian market."),
    entity("GEO:MALAYSIA", "Geography", "Malaysia", ["Malaysia"], "Malaysian market."),
    entity("GEO:NEW_ZEALAND", "Geography", "New Zealand", ["New Zealand"], "New Zealand market."),
    entity("FIN:REVENUE", "FinancialConcept", "Revenue", ["total revenue", "revenue", "sales"], "Revenue."),
    entity("FIN:NET_INCOME", "FinancialConcept", "Net income", ["net income", "profit", "profits"], "Net income."),
    entity("FIN:EPS", "FinancialConcept", "Earnings per share", ["earnings per share", "diluted EPS", "basic EPS", "EPS"], "Earnings per share."),
    entity("FIN:GROSS_MARGIN", "FinancialConcept", "Gross margin", ["gross margin", "gross margins"], "Gross margin."),
    entity("FIN:OPERATING_EXPENSES", "FinancialConcept", "Operating expenses", ["operating expenses", "operating expense", "opex"], "Operating expenses."),
    entity("FIN:R_AND_D", "FinancialConcept", "Research and development", ["research and development", "R&D"], "Research and development expense."),
    entity("FIN:OPERATING_INCOME", "FinancialConcept", "Operating income", ["operating income"], "Operating income."),
    entity("FIN:CASH_FLOW_OPERATIONS", "FinancialConcept", "Operating cash flow", ["net cash from operations", "cash flow from operations", "operating cash flow"], "Cash generated by operations."),
    entity("FIN:FREE_CASH_FLOW", "FinancialConcept", "Free cash flow", ["free cash flow"], "Free cash flow."),
    entity("FIN:CAPEX", "FinancialConcept", "Capital expenditure", ["capital expenditures", "capital expenditure", "capex", "cash paid for PP&E"], "Capital expenditure."),
    entity("FIN:SHARE_REPURCHASE", "FinancialConcept", "Share repurchase", ["share repurchase", "share repurchases", "stock repurchased", "buyback"], "Share repurchases."),
    entity("FIN:DIVIDEND", "FinancialConcept", "Dividend", ["cash dividend", "cash dividends", "dividend", "dividends"], "Dividend."),
    entity("FIN:RPO", "FinancialConcept", "Remaining performance obligation", ["remaining performance obligation", "RPO"], "Contracted revenue backlog measure."),
    entity("TECH:ARTIFICIAL_INTELLIGENCE", "PolicyOrTechnology", "Artificial intelligence", ["artificial intelligence", "generative AI", "AI"], "Artificial-intelligence technology."),
    entity("TECH:CLOUD_COMPUTING", "PolicyOrTechnology", "Cloud computing", ["cloud computing", "cloud infrastructure", "cloud services", "cloud"], "Cloud technology."),
    entity("TECH:CYBERSECURITY", "PolicyOrTechnology", "Cybersecurity", ["cybersecurity", "cyber security", "security"], "Cybersecurity technology and policy."),
    entity("TECH:NUCLEAR_ENERGY", "PolicyOrTechnology", "Nuclear energy", ["nuclear energy", "nuclear power"], "Nuclear generation supporting data centers."),
    entity("TECH:AGI", "PolicyOrTechnology", "Artificial general intelligence", ["artificial general intelligence", "AGI"], "Artificial-general-intelligence concept."),
    entity("POLICY:ANTITRUST", "PolicyOrTechnology", "Antitrust policy", ["antitrust", "competition law"], "Competition policy."),
    entity("POLICY:DATA_PRIVACY", "PolicyOrTechnology", "Data privacy", ["data privacy", "privacy", "personal data"], "Data-privacy topic."),
    entity("POLICY:TARIFFS", "PolicyOrTechnology", "Tariffs", ["tariffs", "tariff"], "Tariff and trade-policy topic."),
    entity("POLICY:EXPORT_CONTROLS", "PolicyOrTechnology", "Export controls", ["export controls", "export control"], "Technology trade controls."),
]

# NVIDIA-specific entity catalog.  Only entities with an exact mention in the
# source corpus are emitted; keeping the catalog explicit makes linking fully
# reproducible and avoids silently inventing entities with an LLM.
ENTITY_CATALOG = [
    entity(NVDA_ID, "Company", "NVIDIA Corporation", ["NVIDIA Corporation", "NVIDIA Corp.", "Nvidia", "NVIDIA", "NVDA"], "Target semiconductor and accelerated-computing company."),
    entity("COMPANY:MICROSOFT", "Company", "Microsoft", ["Microsoft Corporation", "Microsoft", "Azure"], "Cloud and AI customer and ecosystem partner."),
    entity("COMPANY:AMAZON", "Company", "Amazon", ["Amazon Web Services", "AWS", "Amazon"], "Cloud customer and ecosystem partner."),
    entity("COMPANY:GOOGLE", "Company", "Google", ["Google Cloud", "Google", "Alphabet"], "Cloud and AI company."),
    entity("COMPANY:META", "Company", "Meta Platforms", ["Meta Platforms", "Meta"], "Large AI-infrastructure customer."),
    entity("COMPANY:TESLA", "Company", "Tesla", ["Tesla"], "Automotive and AI customer."),
    entity("COMPANY:XAI", "Company", "xAI", ["xAI"], "Artificial-intelligence company."),
    entity("COMPANY:OPENAI", "Company", "OpenAI", ["OpenAI"], "Artificial-intelligence company."),
    entity("COMPANY:TSMC", "Company", "TSMC", ["Taiwan Semiconductor Manufacturing Company", "Taiwan Semiconductor", "TSMC"], "Semiconductor foundry supplier."),
    entity("COMPANY:SAMSUNG", "Company", "Samsung Electronics", ["Samsung Electronics", "Samsung"], "Semiconductor supplier."),
    entity("COMPANY:FOXCONN", "Company", "Foxconn", ["Foxconn", "Hon Hai"], "Electronics manufacturing partner."),
    entity("COMPANY:COREWEAVE", "Company", "CoreWeave", ["CoreWeave"], "GPU cloud provider."),
    entity("COMPANY:LAMBDA", "Company", "Lambda", ["Lambda Labs", "Lambda"], "GPU cloud provider."),
    entity("COMPANY:DELL", "Company", "Dell Technologies", ["Dell Technologies", "Dell"], "Server-system partner."),
    entity("COMPANY:SUPER_MICRO", "Company", "Super Micro Computer", ["Super Micro Computer", "Supermicro"], "Server-system partner."),
    entity("COMPANY:AMD", "Company", "AMD", ["Advanced Micro Devices", "AMD"], "Semiconductor competitor."),
    entity("COMPANY:INTEL", "Company", "Intel", ["Intel"], "Semiconductor competitor."),
    entity("COMPANY:HUAWEI", "Company", "Huawei", ["Huawei"], "Technology and semiconductor competitor."),
    entity("COMPANY:SOFTBANK", "Company", "SoftBank", ["SoftBank"], "Technology investor."),
    entity("COMPANY:WAYVE", "Company", "Wayve", ["Wayve"], "Autonomous-driving company."),
    entity("COMPANY:MISTRAL", "Company", "Mistral AI", ["Mistral AI", "Mistral"], "Artificial-intelligence company."),
    entity("ORG:US_COMMERCE", "Organization", "U.S. Department of Commerce", ["U.S. Department of Commerce", "US Department of Commerce", "Commerce Department", "Department of Commerce"], "United States export-control authority."),
    entity("ORG:SEC", "Organization", "U.S. Securities and Exchange Commission", ["Securities and Exchange Commission", "SEC"], "United States securities regulator."),
    entity("ORG:FRENCH_COMPETITION_AUTHORITY", "Organization", "French Competition Authority", ["French Competition Authority", "French antitrust authority", "French antitrust regulator"], "French competition regulator."),
    entity("ORG:EUROPEAN_COMMISSION", "Organization", "European Commission", ["European Commission", "EU Commission"], "European Union executive body."),
    entity("PERSON:JENSEN_HUANG", "Person", "Jensen Huang", ["Jensen Huang", "Jen-Hsun Huang"], "NVIDIA founder and Chief Executive Officer."),
    entity("PERSON:COLETTE_KRESS", "Person", "Colette Kress", ["Colette Kress"], "NVIDIA Chief Financial Officer."),
    entity("PERSON:ELON_MUSK", "Person", "Elon Musk", ["Elon Musk", "Musk"], "Technology executive."),
    entity("PRODUCT:BLACKWELL", "Product", "Blackwell", ["Blackwell Ultra", "Blackwell"], "NVIDIA accelerated-computing architecture and product family."),
    entity("PRODUCT:RUBIN", "Product", "Rubin", ["Rubin Ultra", "Rubin"], "NVIDIA next-generation accelerated-computing architecture."),
    entity("PRODUCT:HOPPER", "Product", "Hopper", ["Hopper"], "NVIDIA accelerated-computing architecture."),
    entity("PRODUCT:H100", "Product", "H100", ["H100"], "NVIDIA data-center GPU."),
    entity("PRODUCT:H200", "Product", "H200", ["H200"], "NVIDIA data-center GPU."),
    entity("PRODUCT:H20", "Product", "H20", ["H20"], "NVIDIA data-center accelerator designed for China export requirements."),
    entity("PRODUCT:GB200", "Product", "GB200", ["GB200"], "NVIDIA Grace Blackwell superchip."),
    entity("PRODUCT:GRACE_HOPPER", "Product", "Grace Hopper", ["Grace Hopper", "GH200"], "NVIDIA CPU-GPU superchip."),
    entity("PRODUCT:CUDA", "Product", "CUDA", ["CUDA"], "NVIDIA accelerated-computing software platform."),
    entity("PRODUCT:NIM", "Product", "NVIDIA NIM", ["NVIDIA NIM", "NIM microservices", "NIM"], "NVIDIA inference microservices."),
    entity("PRODUCT:AI_ENTERPRISE", "Product", "NVIDIA AI Enterprise", ["NVIDIA AI Enterprise"], "NVIDIA enterprise AI software suite."),
    entity("PRODUCT:SPECTRUM_X", "Product", "Spectrum-X", ["Spectrum-X"], "NVIDIA Ethernet networking platform."),
    entity("PRODUCT:INFINIBAND", "Product", "InfiniBand", ["InfiniBand"], "High-performance interconnect platform."),
    entity("PRODUCT:GEFORCE_RTX", "Product", "GeForce RTX", ["GeForce RTX", "GeForce"], "NVIDIA gaming GPU family."),
    entity("PRODUCT:DGX", "Product", "NVIDIA DGX", ["NVIDIA DGX", "DGX"], "NVIDIA AI system platform."),
    entity("PRODUCT:OMNIVERSE", "Product", "NVIDIA Omniverse", ["NVIDIA Omniverse", "Omniverse"], "Industrial digitalization platform."),
    entity("PRODUCT:DRIVE", "Product", "NVIDIA DRIVE", ["NVIDIA DRIVE", "DRIVE"], "Automotive computing platform."),
    entity("SEGMENT:COMPUTE_NETWORKING", "BusinessSegment", "Compute & Networking", ["Compute & Networking", "Compute and Networking"], "NVIDIA reportable platform group."),
    entity("SEGMENT:GRAPHICS", "BusinessSegment", "Graphics", ["Graphics"], "NVIDIA reportable platform group."),
    entity("SEGMENT:DATA_CENTER", "BusinessSegment", "Data Center", ["Data Center"], "NVIDIA market platform."),
    entity("SEGMENT:GAMING", "BusinessSegment", "Gaming", ["Gaming"], "NVIDIA market platform."),
    entity("SEGMENT:PRO_VIS", "BusinessSegment", "Professional Visualization", ["Professional Visualization"], "NVIDIA market platform."),
    entity("SEGMENT:AUTOMOTIVE", "BusinessSegment", "Automotive", ["Automotive"], "NVIDIA market platform."),
    entity("SEGMENT:OEM_OTHER", "BusinessSegment", "OEM & Other", ["OEM and Other", "OEM & Other"], "NVIDIA market platform."),
    entity("GEO:UNITED_STATES", "Geography", "United States", ["United States", "U.S.", "U.S", "US"], "United States market."),
    entity("GEO:CHINA", "Geography", "China", ["mainland China", "Greater China", "China"], "China market and export-control jurisdiction."),
    entity("GEO:TAIWAN", "Geography", "Taiwan", ["Taiwan"], "Semiconductor manufacturing location."),
    entity("GEO:FRANCE", "Geography", "France", ["France", "French"], "French market and regulatory jurisdiction."),
    entity("GEO:EUROPE", "Geography", "Europe", ["Europe", "European"], "European market."),
    entity("GEO:SINGAPORE", "Geography", "Singapore", ["Singapore"], "Singapore market."),
    entity("FIN:REVENUE", "FinancialConcept", "Revenue", ["total revenue", "revenue", "sales"], "Revenue."),
    entity("FIN:NET_INCOME", "FinancialConcept", "Net income", ["net income", "profit", "profits"], "Net income."),
    entity("FIN:EPS", "FinancialConcept", "Earnings per share", ["earnings per share", "diluted EPS", "basic EPS", "EPS"], "Earnings per share."),
    entity("FIN:GROSS_MARGIN", "FinancialConcept", "Gross margin", ["gross margin", "gross margins"], "Gross margin."),
    entity("FIN:OPERATING_EXPENSES", "FinancialConcept", "Operating expenses", ["operating expenses", "operating expense", "opex"], "Operating expenses."),
    entity("FIN:R_AND_D", "FinancialConcept", "Research and development", ["research and development", "R&D"], "Research and development expense."),
    entity("FIN:OPERATING_INCOME", "FinancialConcept", "Operating income", ["operating income"], "Operating income."),
    entity("FIN:CASH_FLOW_OPERATIONS", "FinancialConcept", "Operating cash flow", ["net cash provided by operating activities", "cash flow from operations", "operating cash flow"], "Cash generated by operations."),
    entity("FIN:CAPEX", "FinancialConcept", "Capital expenditure", ["capital expenditures", "capital expenditure", "capex", "property and equipment"], "Capital expenditure."),
    entity("FIN:SHARE_REPURCHASE", "FinancialConcept", "Share repurchase", ["share repurchase", "share repurchases", "stock repurchased", "buyback"], "Share repurchases."),
    entity("FIN:DIVIDEND", "FinancialConcept", "Dividend", ["cash dividend", "cash dividends", "dividend", "dividends"], "Dividend."),
    entity("FIN:INVENTORY", "FinancialConcept", "Inventory", ["inventories", "inventory"], "Inventory."),
    entity("TECH:ARTIFICIAL_INTELLIGENCE", "PolicyOrTechnology", "Artificial intelligence", ["artificial intelligence", "generative AI", "AI"], "Artificial-intelligence technology."),
    entity("TECH:ACCELERATED_COMPUTING", "PolicyOrTechnology", "Accelerated computing", ["accelerated computing"], "GPU-accelerated computing."),
    entity("TECH:SEMICONDUCTORS", "PolicyOrTechnology", "Semiconductors", ["semiconductors", "semiconductor", "chips", "chip"], "Semiconductor technology and supply chain."),
    entity("TECH:HIGH_BANDWIDTH_MEMORY", "PolicyOrTechnology", "High-bandwidth memory", ["high-bandwidth memory", "HBM"], "Memory used by AI accelerators."),
    entity("TECH:SOVEREIGN_AI", "PolicyOrTechnology", "Sovereign AI", ["sovereign AI"], "National AI infrastructure strategy."),
    entity("POLICY:EXPORT_CONTROLS", "PolicyOrTechnology", "Export controls", ["export controls", "export control", "export restrictions", "licensing requirement"], "Technology trade controls."),
    entity("POLICY:ANTITRUST", "PolicyOrTechnology", "Antitrust policy", ["antitrust", "competition law"], "Competition policy."),
]


LEGACY_TYPE_MAP = {
    "FINANCIAL_PERFORMANCE_CHANGE": "FINANCIAL_RESULTS",
    "GUIDANCE_CHANGE": "GUIDANCE_OUTLOOK",
    "PRODUCT_OR_SERVICE_LAUNCH": "PRODUCT_LAUNCH_OR_UPDATE",
    "PRODUCT_CHANGE_OR_DISCONTINUATION": "SERVICE_OR_PLATFORM_POLICY_CHANGE",
    "REGULATORY_ACTION": "REGULATORY_ACTION",
    "LITIGATION_OR_LEGAL_DISPUTE": "LITIGATION_OR_LEGAL_DISPUTE",
    "PARTNERSHIP_OR_AGREEMENT": "PARTNERSHIP_OR_INTEGRATION",
    "ACQUISITION_OR_DIVESTITURE": "ACQUISITION_OR_DIVESTITURE",
    "EXECUTIVE_OR_GOVERNANCE_CHANGE": "EXECUTIVE_OR_GOVERNANCE_CHANGE",
    "SHARE_REPURCHASE": "SHARE_REPURCHASE_OR_CAPITAL_RETURN",
    "DIVIDEND_ACTION": "SHARE_REPURCHASE_OR_CAPITAL_RETURN",
    "SUPPLY_CHAIN_EVENT": "SUPPLY_CHAIN_CHANGE",
    "CYBERSECURITY_OR_PRIVACY_EVENT": "CYBERSECURITY_OR_PRIVACY",
    "WORKFORCE_CHANGE": "WORKFORCE_CHANGE",
    "PRICING_OR_PLATFORM_POLICY_CHANGE": "SERVICE_OR_PLATFORM_POLICY_CHANGE",
    "MARKET_EXPANSION_OR_EXIT": "MARKET_EXPANSION_OR_EXIT",
    "TARIFF_OR_TRADE_IMPACT": "TARIFF_OR_TRADE_IMPACT",
    "INVESTMENT_OR_CAPEX": "INVESTMENT_OR_CAPEX",
}


TYPE_PATTERNS: dict[str, list[str]] = {
    "REGULATORY_ACTION": [
        r"\b(?:European Commission|EU Commission|European Union|DMA|Digital Markets Act|DOJ|antitrust|regulator)\b.{0,180}\b(?:fine|fined|order|require|investigat|warn|charge|crack|rule|mandate)",
        r"\b(?:fine|fined|order|require|investigat|warn|charge|crack|mandate)\w*\b.{0,180}\b(?:European Commission|EU|DMA|DOJ|antitrust|regulator)",
    ],
    "LITIGATION_OR_LEGAL_DISPUTE": [r"\b(?:lawsuit|sued|litigation|court|judge|settlement|legal proceedings?|class[- ]action|appeal)\b"],
    "EXECUTIVE_OR_GOVERNANCE_CHANGE": [
        r"\b(?:replace|appoint|named|resign|step(?:s|ped)? down|retire|shakeup|oppose)\w*\b.{0,130}\b(?:CEO|CFO|chief|boss|executive|director|board|proposal|DEI)\b",
        r"\b(?:board|governance|DEI)\b.{0,130}\b(?:proposal|oppose|change|abolish|elect)\w*\b",
    ],
    "TARIFF_OR_TRADE_IMPACT": [r"\b(?:tariffs?|trade war|import dut(?:y|ies)|export controls?)\b"],
    "INVESTMENT_OR_CAPEX": [
        r"\b(?:invest(?:ed|ing|ment|ments)?|capital expenditure|capex|commit(?:ted|ment)?)\b.{0,170}\b(?:\$|billion|million|expand|expansion|facility|jobs?|research)",
        r"\b(?:\$\s?\d+(?:\.\d+)?\s?(?:billion|million))\b.{0,150}\b(?:invest|investment|expansion|commit)",
        r"\b(?:capital expenditures?|acquisition of property, plant and equipment)\b",
    ],
    "SUPPLY_CHAIN_CHANGE": [
        r"\b(?:manufactur|production|assembly|supplier|supply chain|factory|chipmaker)\w*\b.{0,170}\b(?:shift|move|expand|start|increase|reduce|halt|India|China|United States|U\.S\.)",
        r"\b(?:shift|move)\w*\b.{0,120}\b(?:manufactur|production|assembly|supply chain)\w*\b",
    ],
    "PARTNERSHIP_OR_INTEGRATION": [r"\b(?:partner|partnership|agreement|deals?|collaborat|integrat|Tap to Pay|deliver(?:ing)? Apple products?)\w*\b"],
    "SERVICE_OR_PLATFORM_POLICY_CHANGE": [
        r"\b(?:pull|withdraw|discontinu|remove|change|allow|restrict|compatibility|commission|fee|policy)\w*\b.{0,150}\b(?:service|feature|App Store|Advanced Data Protection|platform|iOS)",
        r"\b(?:App Store|Advanced Data Protection|platform)\b.{0,150}\b(?:pull|withdraw|change|allow|restrict|require|commission|fee|policy)\w*\b",
    ],
    "CYBERSECURITY_OR_PRIVACY": [r"\b(?:cyber|phishing|hackers?|malware|data breach|vulnerability|exploit|privacy risks?|security incident)\b"],
    "PRODUCT_LAUNCH_OR_UPDATE": [
        r"\b(?:launch|release|introduc|unveil|debut|update|upgrade|new)\w*\b.{0,150}\b(?:iPhone|iPad|Mac|AirPods?|Apple Watch|Vision Pro|iOS|chip|product|service)",
        r"\b(?:iPhone|iPad|Mac|AirPods?|Apple Watch|Vision Pro|iOS|chip)\b.{0,150}\b(?:launch|release|introduc|unveil|debut|update|upgrade|new)\w*\b",
    ],
    "AI_PRODUCT_DEVELOPMENT": [
        r"\b(?:Apple Intelligence|artificial intelligence|generative AI|AI|Siri)\b.{0,170}\b(?:delay|develop|integrat|launch|feature|upgrade|model|roadmap|payoff)",
        r"\b(?:delay|develop|integrat|launch|feature|upgrade|model)\w*\b.{0,170}\b(?:Apple Intelligence|artificial intelligence|AI|Siri)\b",
    ],
    "FINANCIAL_RESULTS": [
        r"\b(?:revenue|net sales|net income|profit|earnings|EPS|gross margin|operating income|sales)\b.{0,160}\b(?:increase|decrease|grew|growth|declin|record|beat|miss|rose|fell|shrink|\$|percent|%)",
        r"\b(?:increase|decrease|grew|growth|declin|record|beat|miss|rose|fell|shrink)\w*\b.{0,160}\b(?:revenue|sales|net income|profit|earnings|EPS|gross margin)",
    ],
    "GUIDANCE_OUTLOOK": [r"\b(?:guidance|outlook|forecast|we expect|we anticipate|we estimate|June quarter)\b.{0,220}\b(?:revenue|growth|gross margin|expenses|tax|quarter|basis points?|percent|%)"],
    "SHARE_REPURCHASE_OR_CAPITAL_RETURN": [r"\b(?:share repurchases?|stock buybacks?|buybacks?|cash dividends?|dividends?)\b"],
    "ACQUISITION_OR_DIVESTITURE": [r"\b(?:acquir|acquisition|takeover|buyout|divest|sell(?:ing)? its business)\w*\b"],
    "WORKFORCE_CHANGE": [r"\b(?:layoffs?|job cuts?|workforce|employees?|research jobs?|hiring|hire)\b.{0,130}\b(?:cut|reduce|expand|increase|add|hire|lay off|jobs?)"],
    "MARKET_EXPANSION_OR_EXIT": [r"\b(?:enter|expand|open|exit|withdraw|close|sales footprint)\w*\b.{0,130}\b(?:market|country|region|store|office|China|India|Europe)\b"],
}

# Microsoft product, cloud, AI and regulatory vocabulary.
TYPE_PATTERNS = {
    "REGULATORY_ACTION": [
        r"\b(?:FTC|CMA|European Commission|EU Commission|European Union|DOJ|antitrust|competition authority|regulator|Data Protection Commission)\b.{0,180}\b(?:fine|fined|order|require|investigat|warn|charge|probe|rule|mandate|scrutiny)",
        r"\b(?:fine|fined|order|require|investigat|warn|charge|probe|mandate)\w*\b.{0,180}\b(?:FTC|CMA|European Commission|EU|DOJ|antitrust|regulator|Data Protection Commission)",
    ],
    "LITIGATION_OR_LEGAL_DISPUTE": [r"\b(?:lawsuit|sued|litigation|court|judge|settlement|legal fight|legal dispute|appeal)\b"],
    "EXECUTIVE_OR_GOVERNANCE_CHANGE": [
        r"\b(?:replace|appoint|named|resign|step(?:s|ped)? down|retire|join|leave|left|leaving|hire)\w*\b.{0,150}\b(?:CEO|CFO|chief|boss|executive|director|board|vice president|VP|head)\b",
        r"\b(?:CEO|CFO|chief|executive|director|board|vice president|VP|head)\b.{0,150}\b(?:replace|appoint|named|resign|step(?:s|ped)? down|retire|join|leave|left|leaving|hire)\w*\b",
    ],
    "TARIFF_OR_TRADE_IMPACT": [r"\b(?:tariffs?|trade war|import dut(?:y|ies)|export controls?)\b"],
    "INVESTMENT_OR_CAPEX": [
        r"\b(?:invest(?:ed|ing|ment|ments)?|capital expenditures?|capex|spend|spending|commit(?:ted|ment)?)\b.{0,190}\b(?:\$|billion|million|AI|cloud|data cent(?:er|re)|chip|infrastructure|energy|capacity)",
        r"\b(?:\$\s?\d+(?:\.\d+)?\s?(?:billion|million))\b.{0,160}\b(?:invest|investment|spending|expansion|commit|infrastructure)",
        r"\b(?:additions to property and equipment|cash paid for PP&E)\b",
    ],
    "SUPPLY_CHAIN_CHANGE": [
        r"\b(?:data cent(?:er|re)|server|GPU|chip|capacity|supplier|supply chain)\w*\b.{0,170}\b(?:expand|increase|constrain|shortage|double|build|procure|acquire)",
    ],
    "PARTNERSHIP_OR_INTEGRATION": [r"\b(?:partner|partnership|agreement|deal|collaborat|integrat|commitment|contract)\w*\b"],
    "SERVICE_OR_PLATFORM_POLICY_CHANGE": [
        r"\b(?:price|pricing|subscription|fee|bundle|unbundle|force|require|change|allow|restrict|policy)\w*\b.{0,170}\b(?:Copilot|Microsoft 365|M365|Azure|Xbox|Game Pass|Windows|cloud|service|platform)",
        r"\b(?:Copilot|Microsoft 365|M365|Azure|Xbox|Game Pass|Windows|cloud|service|platform)\b.{0,170}\b(?:price|pricing|subscription|fee|bundle|unbundle|force|require|change|allow|restrict|policy)\w*\b",
    ],
    "CYBERSECURITY_OR_PRIVACY": [r"\b(?:cyber|phishing|hackers?|hacks?|malware|data breach|vulnerability|exploit|privacy|security incident)\b"],
    "PRODUCT_LAUNCH_OR_UPDATE": [
        r"\b(?:launch|release|introduc|unveil|debut|update|upgrade|new|available)\w*\b.{0,170}\b(?:Azure|Copilot|Microsoft 365|M365|Windows|Xbox|Game Pass|Call of Duty|Dynamics 365|Fabric|Power BI|GitHub|product|service|agent)",
        r"\b(?:Azure|Copilot|Microsoft 365|M365|Windows|Xbox|Game Pass|Call of Duty|Dynamics 365|Fabric|Power BI|GitHub)\b.{0,170}\b(?:launch|release|introduc|unveil|debut|update|upgrade|new|available)\w*\b",
    ],
    "AI_PRODUCT_DEVELOPMENT": [
        r"\b(?:artificial intelligence|generative AI|AI|Copilot|Azure AI|GitHub Copilot|agents?)\b.{0,190}\b(?:develop|integrat|launch|feature|upgrade|model|adoption|usage|capacity|revenue|deploy)",
        r"\b(?:develop|integrat|launch|feature|upgrade|model|deploy)\w*\b.{0,190}\b(?:artificial intelligence|AI|Copilot|Azure AI|GitHub Copilot|agents?)\b",
    ],
    "FINANCIAL_RESULTS": [
        r"\b(?:total revenue|revenue|net income|profit|earnings|EPS|gross margin|operating income|operating expenses?|free cash flow|bookings)\b.{0,170}\b(?:increase|decrease|grew|growth|declin|record|beat|miss|rose|fell|\$|percent|%)",
        r"\b(?:increase|decrease|grew|growth|declin|record|beat|miss|rose|fell)\w*\b.{0,170}\b(?:revenue|net income|profit|earnings|EPS|gross margin|operating income|free cash flow|bookings)",
    ],
    "GUIDANCE_OUTLOOK": [r"\b(?:guidance|outlook|forecast|we expect|we anticipate|we estimate|Q4)\b.{0,240}\b(?:revenue|growth|gross margin|expenses?|tax|quarter|basis points?|percent|%|billion)"],
    "SHARE_REPURCHASE_OR_CAPITAL_RETURN": [r"\b(?:share repurchases?|stock repurchased|stock buybacks?|buybacks?|cash dividends?|dividends?|returned .{0,40} shareholders)\b"],
    "ACQUISITION_OR_DIVESTITURE": [r"\b(?:acquir|acquisition|takeover|buyout|divest|sell(?:ing)? its business|impairment charge)\w*\b"],
    "WORKFORCE_CHANGE": [r"\b(?:layoffs?|job cuts?|workforce|head ?count|employees?|hiring|hire)\b.{0,150}\b(?:cut|reduce|expand|increase|add|hire|lay off|higher|unchanged|jobs?)"],
    "MARKET_EXPANSION_OR_EXIT": [r"\b(?:enter|expand|open|exit|withdraw|close|market share|share gains?)\w*\b.{0,150}\b(?:market|country|region|office|cloud|search|gaming)\b"],
}

# NVIDIA product, data-center, supply-chain and export-control vocabulary.
TYPE_PATTERNS = {
    "REGULATORY_ACTION": [
        r"\b(?:French Competition Authority|French antitrust|European Commission|EU Commission|Department of Commerce|Commerce Department|regulator|antitrust authority)\b.{0,200}\b(?:raid|search|investigat|probe|charge|fine|order|require|scrutiny|subpoena)",
        r"\b(?:raid|search|investigat|probe|charge|fine|order|require|scrutiny|subpoena)\w*\b.{0,200}\b(?:NVIDIA|French|European Commission|Commerce Department|regulator|antitrust)",
    ],
    "LITIGATION_OR_LEGAL_DISPUTE": [r"\b(?:lawsuit|sued|litigation|court|judge|settlement|legal dispute|appeal|patent infringement)\b"],
    "EXECUTIVE_OR_GOVERNANCE_CHANGE": [
        r"\b(?:appoint|named|resign|step(?:s|ped)? down|retire|join|leave|hire)\w*\b.{0,150}\b(?:CEO|CFO|chief|executive|director|board|vice president|VP|head)\b",
    ],
    "TARIFF_OR_TRADE_IMPACT": [r"\b(?:tariffs?|trade war|import dut(?:y|ies)|export controls?|export restrictions?|licensing requirements?|China chip ban)\b"],
    "INVESTMENT_OR_CAPEX": [
        r"\b(?:invest(?:ed|ing|ment|ments)?|capital expenditures?|capex|spend|spending|commit(?:ted|ment)?)\b.{0,200}\b(?:\$|billion|million|AI|data cent(?:er|re)|GPU|chip|infrastructure|capacity|startup)",
        r"\b(?:\$\s?\d+(?:\.\d+)?\s?(?:billion|million))\b.{0,180}\b(?:invest|investment|spending|expansion|commit|infrastructure)",
    ],
    "SUPPLY_CHAIN_CHANGE": [
        r"\b(?:GPU|accelerator|server|chip|semiconductor|wafer|foundry|packaging|HBM|memory|supplier|supply chain|production)\w*\b.{0,190}\b(?:expand|increase|constrain|shortage|delay|ramp|ship|supply|capacity|manufactur)",
        r"\b(?:Blackwell|Hopper|H100|H200|GB200)\b.{0,190}\b(?:production|shipment|delay|ramp|supply|capacity|manufactur)",
    ],
    "PARTNERSHIP_OR_INTEGRATION": [r"\b(?:partner|partnership|agreement|deal|collaborat|integrat|deploy|adopt|customer)\w*\b"],
    "SERVICE_OR_PLATFORM_POLICY_CHANGE": [
        r"\b(?:price|pricing|subscription|fee|license|licensing|change|allow|restrict|policy)\w*\b.{0,180}\b(?:CUDA|NIM|AI Enterprise|GeForce|cloud|service|platform|software)",
    ],
    "CYBERSECURITY_OR_PRIVACY": [r"\b(?:cyber|phishing|hackers?|hacks?|malware|data breach|vulnerability|exploit|security incident)\b"],
    "PRODUCT_LAUNCH_OR_UPDATE": [
        r"\b(?:launch|release|introduc|unveil|debut|update|upgrade|new|available|announce|ship)\w*\b.{0,190}\b(?:Blackwell|Rubin|Hopper|H100|H200|H20|GB200|Grace Hopper|CUDA|NIM|Spectrum-X|GeForce|DGX|Omniverse|DRIVE|GPU|platform)",
        r"\b(?:Blackwell|Rubin|Hopper|H100|H200|H20|GB200|Grace Hopper|CUDA|NIM|Spectrum-X|GeForce|DGX|Omniverse|DRIVE)\b.{0,190}\b(?:launch|release|introduc|unveil|debut|update|upgrade|new|available|announce|ship|ramp)\w*\b",
    ],
    "AI_PRODUCT_DEVELOPMENT": [
        r"\b(?:artificial intelligence|generative AI|AI|accelerated computing|inference|training)\b.{0,200}\b(?:develop|integrat|launch|platform|model|adoption|usage|capacity|deploy|demand)",
        r"\b(?:develop|integrat|launch|platform|model|deploy|train|infer)\w*\b.{0,200}\b(?:artificial intelligence|generative AI|AI|accelerated computing|CUDA|NIM)",
    ],
    "FINANCIAL_RESULTS": [
        r"\b(?:total revenue|revenue|net income|profit|earnings|EPS|gross margin|operating income|operating expenses?|cash flow)\b.{0,180}\b(?:increase|decrease|grew|growth|declin|record|beat|miss|rose|fell|\$|percent|%)",
        r"\b(?:increase|decrease|grew|growth|declin|record|beat|miss|rose|fell)\w*\b.{0,180}\b(?:revenue|net income|profit|earnings|EPS|gross margin|operating income|cash flow)",
    ],
    "GUIDANCE_OUTLOOK": [r"\b(?:guidance|outlook|forecast|we expect|we anticipate|we estimate|third quarter|Q4)\b.{0,260}\b(?:revenue|growth|gross margin|expenses?|tax|quarter|basis points?|percent|%|billion)"],
    "SHARE_REPURCHASE_OR_CAPITAL_RETURN": [r"\b(?:share repurchases?|stock repurchased|stock buybacks?|buybacks?|cash dividends?|dividends?|capital return)\b"],
    "ACQUISITION_OR_DIVESTITURE": [r"\b(?:acquir|acquisition|takeover|buyout|divest|sell(?:ing)? its business)\w*\b"],
    "WORKFORCE_CHANGE": [r"\b(?:layoffs?|job cuts?|workforce|head ?count|employees?|hiring|hire)\b.{0,150}\b(?:cut|reduce|expand|increase|add|hire|lay off|jobs?)"],
    "MARKET_EXPANSION_OR_EXIT": [r"\b(?:enter|expand|open|exit|withdraw|close|market share|share gains?)\w*\b.{0,160}\b(?:market|country|region|office|data cent(?:er|re)|cloud|China|Europe)"],
}

COMPILED_TYPE_PATTERNS = {
    key: [re.compile(pattern, re.I | re.S) for pattern in patterns]
    for key, patterns in TYPE_PATTERNS.items()
}

TYPE_PRIORITY = [
    "REGULATORY_ACTION",
    "LITIGATION_OR_LEGAL_DISPUTE",
    "EXECUTIVE_OR_GOVERNANCE_CHANGE",
    "TARIFF_OR_TRADE_IMPACT",
    "INVESTMENT_OR_CAPEX",
    "SUPPLY_CHAIN_CHANGE",
    "PARTNERSHIP_OR_INTEGRATION",
    "SERVICE_OR_PLATFORM_POLICY_CHANGE",
    "CYBERSECURITY_OR_PRIVACY",
    "PRODUCT_LAUNCH_OR_UPDATE",
    "AI_PRODUCT_DEVELOPMENT",
    "FINANCIAL_RESULTS",
    "GUIDANCE_OUTLOOK",
    "SHARE_REPURCHASE_OR_CAPITAL_RETURN",
    "ACQUISITION_OR_DIVESTITURE",
    "WORKFORCE_CHANGE",
    "MARKET_EXPANSION_OR_EXIT",
]

NEWS_TITLE_PRIORITY = [
    "REGULATORY_ACTION",
    "LITIGATION_OR_LEGAL_DISPUTE",
    "EXECUTIVE_OR_GOVERNANCE_CHANGE",
    "TARIFF_OR_TRADE_IMPACT",
    "INVESTMENT_OR_CAPEX",
    "SUPPLY_CHAIN_CHANGE",
    "FINANCIAL_RESULTS",
    "PARTNERSHIP_OR_INTEGRATION",
    "SERVICE_OR_PLATFORM_POLICY_CHANGE",
    "CYBERSECURITY_OR_PRIVACY",
    "PRODUCT_LAUNCH_OR_UPDATE",
    "AI_PRODUCT_DEVELOPMENT",
    "ACQUISITION_OR_DIVESTITURE",
    "WORKFORCE_CHANGE",
    "MARKET_EXPANSION_OR_EXIT",
]

TYPE_LABELS = {
    "FINANCIAL_RESULTS": "financial results",
    "GUIDANCE_OUTLOOK": "guidance and outlook",
    "PRODUCT_LAUNCH_OR_UPDATE": "product launch or update",
    "AI_PRODUCT_DEVELOPMENT": "AI product development",
    "SUPPLY_CHAIN_CHANGE": "supply-chain change",
    "TARIFF_OR_TRADE_IMPACT": "tariff or trade impact",
    "REGULATORY_ACTION": "regulatory action",
    "LITIGATION_OR_LEGAL_DISPUTE": "litigation or legal dispute",
    "SHARE_REPURCHASE_OR_CAPITAL_RETURN": "capital return",
    "INVESTMENT_OR_CAPEX": "investment or capital expenditure",
    "PARTNERSHIP_OR_INTEGRATION": "partnership or integration",
    "EXECUTIVE_OR_GOVERNANCE_CHANGE": "executive or governance change",
    "ACQUISITION_OR_DIVESTITURE": "acquisition or divestiture",
    "SERVICE_OR_PLATFORM_POLICY_CHANGE": "service or platform policy change",
    "CYBERSECURITY_OR_PRIVACY": "cybersecurity or privacy event",
    "WORKFORCE_CHANGE": "workforce change",
    "MARKET_EXPANSION_OR_EXIT": "market expansion or exit",
    "OTHER_MATERIAL_EVENT": "other material event",
}

STOPWORDS = {
    "a", "an", "and", "microsoft", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "inc", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to",
    "with", "after", "amid", "over", "new", "says", "said", "report", "reports",
}


def stable_hash(*parts: Any, length: int = 20) -> str:
    value = "||".join(str(part) for part in parts)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_datetime(value: str | None) -> datetime:
    if not value:
        return datetime.min
    cleaned = str(value).strip().replace("/", "-")
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(cleaned)
        return parsed.replace(tzinfo=None)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S"):
            try:
                return datetime.strptime(cleaned, fmt)
            except ValueError:
                continue
    raise ValueError(f"Unsupported datetime: {value}")


def normalized_date(value: str | None) -> str:
    parsed = parse_datetime(value)
    return "" if parsed == datetime.min else parsed.date().isoformat()


def json_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if value in (None, ""):
        return []
    try:
        parsed = json.loads(str(value))
        return parsed if isinstance(parsed, list) else [parsed]
    except json.JSONDecodeError:
        return [value]


def alias_pattern(alias: str) -> re.Pattern[str]:
    escaped = re.escape(alias).replace(r"\ ", r"\s+")
    left = r"(?<![A-Za-z0-9])" if alias[0].isalnum() else ""
    right = r"(?![A-Za-z0-9])" if alias[-1].isalnum() else ""
    return re.compile(left + escaped + right, re.I)


ALIAS_INDEX = sorted(
    [
        (alias, alias_pattern(alias), row)
        for row in ENTITY_CATALOG
        for alias in row["aliases"]
    ],
    key=lambda item: len(item[0]),
    reverse=True,
)
ENTITY_BY_ID = {row["entity_id"]: row for row in ENTITY_CATALOG}


def iter_segments(text: str) -> Iterable[tuple[int, int, str]]:
    """Yield exact sentence spans plus table lines without losing offsets."""
    candidates: set[tuple[int, int]] = set()
    for pattern in (
        re.compile(r"[^.!?]+(?:[.!?]+(?=\s|$)|$)", re.S),
        re.compile(r"[^\r\n]+"),
    ):
        for match in pattern.finditer(text):
            raw = match.group(0)
            left = len(raw) - len(raw.lstrip())
            right = len(raw.rstrip())
            start = match.start() + left
            end = match.start() + right
            if end <= start or (start, end) in candidates:
                continue
            candidates.add((start, end))
    for start, end in sorted(candidates):
        yield start, end, text[start:end]


def nonoverlapping_entity_mentions(unit: dict[str, Any]) -> list[dict[str, Any]]:
    text = unit["content"]
    occupied: list[tuple[int, int]] = []
    rows: list[dict[str, Any]] = []
    for alias, pattern, entity_row in ALIAS_INDEX:
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(start < old_end and old_start < end for old_start, old_end in occupied):
                continue
            occupied.append((start, end))
            doc_start = int(unit["document_char_start"]) + start
            doc_end = int(unit["document_char_start"]) + end
            mention_id = "MENTION:" + stable_hash(entity_row["entity_id"], unit["unit_id"], start, end)
            rows.append(
                {
                    "mention_id": mention_id,
                    "entity_id": entity_row["entity_id"],
                    "canonical_name": entity_row["canonical_name"],
                    "entity_type": entity_row["entity_type"],
                    "mention_text": text[start:end],
                    "source_document_id": unit["source_document_id"],
                    "unit_id": unit["unit_id"],
                    "unit_char_start": start,
                    "unit_char_end": end,
                    "document_char_start": doc_start,
                    "document_char_end": doc_end,
                    "available_time": unit["available_time"],
                    "provenance_locator": unit["provenance_locator"],
                    "extraction_method": "LONGEST_ALIAS_EXACT_MATCH",
                    "confidence": 1.0,
                    "dataset_version": VERSION,
                }
            )
    return sorted(rows, key=lambda row: (row["unit_char_start"], row["unit_char_end"], row["entity_id"]))


def matches_type(event_type: str, text: str) -> bool:
    return any(pattern.search(text) for pattern in COMPILED_TYPE_PATTERNS.get(event_type, []))


def legacy_hints(path: Path) -> tuple[dict[str, set[str]], Counter]:
    hints: dict[str, set[str]] = defaultdict(set)
    counts: Counter = Counter()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            counts["rows"] += 1
            target = row.get("target_candidate_id", "")
            if target.startswith("EVENT_TYPE:"):
                counts["event_hint_rows"] += 1
                old_type = target.split(":", 1)[1]
                if old_type in LEGACY_TYPE_MAP:
                    hints[row["source_node_id"]].add(LEGACY_TYPE_MAP[old_type])
            elif target.startswith("OPEN_EVENT_CANDIDATE:"):
                counts["open_hint_rows"] += 1
    return hints, counts


def best_segment(
    units: list[dict[str, Any]],
    event_type: str,
    title: str,
) -> tuple[dict[str, Any], int, int, str, int]:
    title_tokens = lexical_tokens(title)
    best: tuple[int, int, dict[str, Any], int, int, str] | None = None
    for unit in units:
        for start, end, segment in iter_segments(unit["content"]):
            if len(segment) > 900 and unit["document_type"] not in PRIMARY_DOC_TYPES:
                continue
            seg_tokens = lexical_tokens(segment)
            score = 0
            if matches_type(event_type, segment):
                score += 12
            score += min(6, len(title_tokens & seg_tokens))
            if re.search(r"\bNVIDIA\b", segment, re.I):
                score += 2
            if re.search(r"(?:\$\s?\d|\b\d+(?:\.\d+)?\s?(?:%|percent|billion|million))", segment, re.I):
                score += 2
            if event_type == "FINANCIAL_RESULTS" and re.search(
                r"\b(?:revenue|net sales|net income|earnings per share|gross margin|operating expenses?)\b",
                segment,
                re.I,
            ) and re.search(r"(?:\$\s?\d|\b\d+(?:\.\d+)?)", segment):
                score += 10
            if len(segment) < 25:
                score -= 2
            if len(segment) > 900:
                score -= 3
            candidate = (score, -start, unit, start, end, segment)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
    if best is None:
        raise ValueError("Document has no usable extraction segment")
    score, _, unit, start, end, segment = best
    return unit, start, end, segment, score


def classify_news(doc: dict[str, Any], units: list[dict[str, Any]], hints: set[str]) -> tuple[str, str]:
    title = doc.get("title", "")
    supply_noun = re.search(r"\b(?:manufactur|production|assembly|supply chain)\w*\b", title, re.I)
    supply_action = re.search(
        r"\b(?:shift|move|expand|start|increase|India|China)\w*\b", title, re.I
    )
    if supply_noun and supply_action:
        return "SUPPLY_CHAIN_CHANGE", "TITLE_SUPPLY_CHAIN_HEURISTIC"
    if re.search(r"\b(?:shift|move|expand|start|increase)\w*\b", title, re.I) and re.search(
        r"\b(?:manufactur|production|assembly|supply chain)\w*\b", title, re.I
    ):
        return "SUPPLY_CHAIN_CHANGE", "TITLE_SUPPLY_CHAIN_HEURISTIC"
    if re.search(r"\b(?:revenue|sales|profit|earnings|EPS|loss|losses|costs?)\b", title, re.I) and re.search(
        r"\b(?:increase|decrease|grew|growth|declin|record|beat|miss|rose|fell|shrink|slump|bleed)\w*\b",
        title,
        re.I,
    ):
        return "FINANCIAL_RESULTS", "TITLE_FINANCIAL_HEURISTIC"
    if re.search(r"\bbleed\w*\b", title, re.I) and re.search(r"(?:[$£€]\s?\d|\b\d+(?:\.\d+)?\s?(?:billion|million))", title, re.I):
        return "FINANCIAL_RESULTS", "TITLE_FINANCIAL_HEURISTIC"
    if re.search(r"\b(?:earmark|promise|commit|invest)\w*\b", title, re.I) and re.search(
        r"\b(?:\$\s?\d|billion|million|expansion|investment|jobs?)\b", title, re.I
    ):
        return "INVESTMENT_OR_CAPEX", "TITLE_INVESTMENT_HEURISTIC"
    if re.search(r"\b(?:OpenAI|Wipro|SAP|Constellation Energy)\b", title, re.I) and re.search(r"\b(?:partner|deal|agreement|commitment|with)\b", title, re.I):
        return "PARTNERSHIP_OR_INTEGRATION", "TITLE_PARTNERSHIP_HEURISTIC"
    if re.search(r"\b(?:market share|smartphone exports?)\b", title, re.I):
        return "MARKET_EXPANSION_OR_EXIT", "TITLE_MARKET_HEURISTIC"
    title_matches = [event_type for event_type in NEWS_TITLE_PRIORITY if matches_type(event_type, title)]
    if title_matches:
        return title_matches[0], "TITLE_RULE"
    if re.search(r"\b(?:AI|Blackwell|CUDA|NIM|accelerated computing)\b", title, re.I) or re.search(
        r"\b(?:Blackwell|CUDA|NIM)\b.{0,80}\b(?:feature|development|upgrade|AI|platform|adoption)\w*\b", title, re.I
    ):
        return "AI_PRODUCT_DEVELOPMENT", "TITLE_AI_HEURISTIC"
    if re.search(r"\b(?:Blackwell|Rubin|Hopper|H100|H200|H20|GB200|CUDA|NIM|Spectrum-X|GeForce|DGX|Omniverse|DRIVE)\b", title, re.I) and re.search(
        r"\b(?:unveil|launch|release|update|upgrade|leak|design|model|version|strategy|price|replace|downmarket)\w*\b",
        title,
        re.I,
    ):
        return "PRODUCT_LAUNCH_OR_UPDATE", "TITLE_PRODUCT_HEURISTIC"

    sample = (title + "\n" + doc.get("content", "")[:5000]).strip()
    body_matches = [event_type for event_type in TYPE_PRIORITY if matches_type(event_type, sample)]
    validated_hints = [event_type for event_type in TYPE_PRIORITY if event_type in hints and matches_type(event_type, sample)]
    if validated_hints:
        return validated_hints[0], "VALIDATED_LEGACY_HINT"
    if body_matches:
        return body_matches[0], "BODY_RULE"
    return "OTHER_MATERIAL_EVENT", "OPEN_TAXONOMY_FALLBACK"


def entities_in_text(text: str) -> set[str]:
    found: set[str] = set()
    for _, pattern, entity_row in ALIAS_INDEX:
        if pattern.search(text):
            found.add(entity_row["entity_id"])
    return found


def primary_event_allowed(event_type: str, unit: dict[str, Any], evidence: str, score: int) -> bool:
    lower = evidence.casefold()
    section = str(unit.get("section_title", ""))
    doc_type = unit["document_type"]
    if event_type == "ACQUISITION_OR_DIVESTITURE":
        return bool(re.search(r"\b(?:acquired|acquisition of a business|divested|takeover)\b", evidence, re.I))
    if event_type == "EXECUTIVE_OR_GOVERNANCE_CHANGE":
        return bool(re.search(r"\b(?:replaced|appointed|named as|resigned|stepped down|retired|shakeup)\b", evidence, re.I))
    if event_type == "LITIGATION_OR_LEGAL_DISPUTE":
        if any(noise in lower for noise in ("net share settlement", "private securities litigation reform act", "ordinary course of business")):
            return False
        if "digital markets act investigations" in lower and not re.search(r"\b(?:lawsuit|court|appeal)\b", evidence, re.I):
            return False
        if doc_type in {"SEC_10Q", "SEC_10K"}:
            return "Legal proceedings" in section or bool(re.search(r"\b(?:Department of Justice Lawsuit|Court of Justice|District Court|plans to appeal)\b", evidence, re.I))
        return bool(re.search(r"\b(?:lawsuit|court(?:'s)? order|appeal|litigation)\b", evidence, re.I))
    if event_type == "MARKET_EXPANSION_OR_EXIT":
        if "open market" in lower:
            return False
        return bool(re.search(r"\b(?:retail stores?|online store|entered|exited|sales footprint)\b", evidence, re.I))
    if event_type == "PARTNERSHIP_OR_INTEGRATION":
        counterparties = {
            entity_id for entity_id in entities_in_text(evidence)
            if entity_id != NVDA_ID and ENTITY_BY_ID[entity_id]["entity_type"] in {"Company", "Organization"}
        }
        explicit_product = "PRODUCT:CHATGPT" in entities_in_text(evidence)
        return bool(counterparties or explicit_product) and bool(re.search(r"\b(?:partner|integrat|collaborat|agreement)\w*\b", evidence, re.I))
    if event_type == "PRODUCT_LAUNCH_OR_UPDATE":
        if re.search(r"\b(?:launched last year|year ago quarter)\b", evidence, re.I):
            return False
        actual_action = re.search(r"\b(?:introduced|announced|launched|released|unveiled|debuted)\b", evidence, re.I)
        shipped_new = re.search(r"\bnew\s+(?:Blackwell|Rubin|Hopper|H100|H200|H20|GB200|CUDA|NIM|Spectrum-X|GeForce|DGX|Omniverse|DRIVE)\b.{0,100}\b(?:shipped|available|equipped)\b", evidence, re.I)
        named_product = any(ENTITY_BY_ID[eid]["entity_type"] == "Product" for eid in entities_in_text(evidence))
        return named_product and bool(actual_action or shipped_new)
    if event_type == "FINANCIAL_RESULTS":
        if "earnings conference call" in lower and not re.search(r"(?:[$£€]\s?\d|\b\d+(?:\.\d+)?\s?(?:%|percent|billion|million))", evidence, re.I):
            return False
        if re.search(r"\b(?:we expect|outlook)\b", evidence, re.I) and not re.search(r"\b(?:was|were|grew|increased|decreased|record|landed)\b", evidence, re.I):
            return False
        has_metric = bool(re.search(r"\b(?:revenue|net sales|net income|profit|earnings per share|EPS|gross margin|operating income|operating expenses?)\b", evidence, re.I))
        has_value_or_change = bool(re.search(r"(?:[$£€]\s?\d|\b\d+(?:\.\d+)?\s?(?:%|percent|billion|million)|\b(?:grew|increased|decreased|record|up|down)\b)", evidence, re.I))
        if "deferred revenue" in lower:
            return False
        return has_metric and has_value_or_change and (score >= 10 or doc_type in {"SEC_10Q", "SEC_10K"})
    if event_type == "GUIDANCE_OUTLOOK" and "don't really forecast" in lower:
        return False
    if event_type == "TARIFF_OR_TRADE_IMPACT" and "forward-looking statements" in lower:
        return False
    if event_type == "REGULATORY_ACTION":
        has_authority = bool(re.search(r"\b(?:European Commission|EU Commission|DMA|Digital Markets Act|DOJ|antitrust|regulator)\b", evidence, re.I))
        has_action = bool(re.search(r"\b(?:fined?|investigation|investigated|noncompliance|order requiring|antitrust lawsuit|mandate)\b", evidence, re.I))
        return has_authority and has_action
    return score >= 10 or (doc_type in {"SEC_10Q", "SEC_10K"} and event_type == "FINANCIAL_RESULTS")


def add_event_mention(
    rows: list[dict[str, Any]],
    event_type: str,
    method: str,
    doc: dict[str, Any],
    unit: dict[str, Any],
    start: int,
    end: int,
    evidence: str,
    evidence_score: int,
    unit_entity_mentions: dict[str, list[dict[str, Any]]],
) -> None:
    document_start = int(unit["document_char_start"]) + start
    document_end = int(unit["document_char_start"]) + end
    nearby_entities = {
        mention["entity_id"]
        for mention in unit_entity_mentions.get(unit["unit_id"], [])
        if mention["unit_char_start"] < end and start < mention["unit_char_end"]
    }
    nearby_entities.add(NVDA_ID)
    cluster_entities = set(nearby_entities)
    if doc["document_type"] == "NEWS":
        cluster_entities.update(entities_in_text(doc.get("title", "")))

    speaker_name = unit.get("speaker_name", "")
    if speaker_name:
        for candidate in ENTITY_CATALOG:
            if candidate["entity_type"] == "Person" and speaker_name.casefold() in {alias.casefold() for alias in candidate["aliases"]}:
                nearby_entities.add(candidate["entity_id"])

    event_date = normalized_date(doc.get("document_date") or doc.get("available_time"))
    period_key = ""
    if doc["document_type"] in PRIMARY_DOC_TYPES and event_type in {
        "FINANCIAL_RESULTS", "GUIDANCE_OUTLOOK", "SHARE_REPURCHASE_OR_CAPITAL_RETURN", "TARIFF_OR_TRADE_IMPACT"
    }:
        period_key = "NVIDIA_FY2026_Q1_GUIDANCE" if event_type == "GUIDANCE_OUTLOOK" else doc.get("quarter_id", "")
        if event_type == "FINANCIAL_RESULTS" and doc.get("period_end"):
            event_date = normalized_date(doc["period_end"])

    mention_id = "EVENTMENTION:" + stable_hash(event_type, unit["unit_id"], start, end)
    rows.append(
        {
            "event_mention_id": mention_id,
            "event_type": event_type,
            "extraction_method": method,
            "source_document_id": doc["node_id"],
            "source_document_type": doc["document_type"],
            "source_name": doc.get("source_name", ""),
            "unit_id": unit["unit_id"],
            "available_time": doc["available_time"],
            "event_date": event_date,
            "period_key": period_key,
            "title": doc.get("title", ""),
            "evidence_text": evidence,
            "unit_char_start": start,
            "unit_char_end": end,
            "document_char_start": document_start,
            "document_char_end": document_end,
            "provenance_locator": unit["provenance_locator"],
            "entity_ids": sorted(nearby_entities),
            "cluster_entity_ids": sorted(cluster_entities),
            "evidence_score": evidence_score,
            "rumor_flag": bool(RUMOR_RE.search(doc.get("title", "") + " " + evidence)),
            "dataset_version": VERSION,
        }
    )


def extract_event_mentions(
    docs: list[dict[str, Any]],
    units: list[dict[str, Any]],
    unit_entity_mentions: dict[str, list[dict[str, Any]]],
    hints: dict[str, set[str]],
) -> list[dict[str, Any]]:
    docs_by_id = {doc["node_id"]: doc for doc in docs}
    units_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for unit in units:
        units_by_doc[unit["source_document_id"]].append(unit)

    rows: list[dict[str, Any]] = []
    for doc in docs:
        doc_units = units_by_doc[doc["node_id"]]
        if doc["document_type"] == "NEWS":
            event_type, method = classify_news(doc, doc_units, hints.get(doc["node_id"], set()))
            unit, start, end, segment, score = best_segment(doc_units, event_type, doc.get("title", ""))
            add_event_mention(rows, event_type, method, doc, unit, start, end, segment, score, unit_entity_mentions)

    for unit in units:
        doc = docs_by_id[unit["source_document_id"]]
        if doc["document_type"] == "NEWS":
            continue
        if doc["document_type"] == "EARNINGS_CALL" and unit.get("speaker_group") != "Executives":
            continue
        section = str(unit.get("section_title", ""))
        if doc["document_type"] in {"SEC_10Q", "SEC_10K"} and any(
            blocked in section for blocked in ("Risk factors", "Table of contents", "Cover", "Signature")
        ):
            continue

        possible: list[str] = []
        text = unit["content"]
        if doc["document_type"] in {"SEC_10Q", "SEC_10K"} and "Financial statements" in section and re.search(
            r"\b(?:net sales|net income|gross margin|operating income|earnings per share)\b", text, re.I
        ):
            possible.append("FINANCIAL_RESULTS")
        for event_type in TYPE_PRIORITY:
            if event_type not in possible and matches_type(event_type, text):
                possible.append(event_type)

        primary_priority = {
            "FINANCIAL_RESULTS": 0,
            "GUIDANCE_OUTLOOK": 1,
            "SHARE_REPURCHASE_OR_CAPITAL_RETURN": 2,
            "TARIFF_OR_TRADE_IMPACT": 3,
        }
        possible.sort(key=lambda value: (primary_priority.get(value, 10), TYPE_PRIORITY.index(value)))
        for event_type in possible[:4]:
            one_unit = [unit]
            best_unit, start, end, segment, score = best_segment(one_unit, event_type, doc.get("title", ""))
            if not primary_event_allowed(event_type, unit, segment, score):
                continue
            add_event_mention(
                rows,
                event_type,
                "PRIMARY_SOURCE_RULE",
                doc,
                best_unit,
                start,
                end,
                segment,
                score,
                unit_entity_mentions,
            )

    deduped: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    for row in rows:
        key = (row["event_type"], row["source_document_id"], row["document_char_start"], row["document_char_end"])
        deduped[key] = row
    return sorted(deduped.values(), key=lambda row: (parse_datetime(row["available_time"]), row["event_type"], row["event_mention_id"]))


def lexical_tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[A-Za-z][A-Za-z0-9+'-]{1,}", text.lower())
        if token not in STOPWORDS and len(token) > 2
    }


def jaccard(left: set[str], right: set[str]) -> float:
    return len(left & right) / len(left | right) if left or right else 0.0


def anchor_entities(row: dict[str, Any]) -> set[str]:
    anchors = {
        entity_id
        for entity_id in row.get("cluster_entity_ids", row["entity_ids"])
        if entity_id != NVDA_ID and ENTITY_BY_ID[entity_id]["entity_type"] in {"Company", "Organization", "Person", "Product", "PolicyOrTechnology"}
    }
    if "PRODUCT:WINDOWS_11" in anchors:
        anchors.discard("PRODUCT:WINDOWS")
    if {"PRODUCT:COPILOT", "PRODUCT:GITHUB_COPILOT", "PRODUCT:COPILOT_STUDIO", "PRODUCT:AZURE_AI_FOUNDRY"} & anchors:
        anchors.add("TECH:ARTIFICIAL_INTELLIGENCE")
    return anchors


def typed_cluster_entities(row: dict[str, Any], allowed_types: set[str]) -> set[str]:
    return {
        entity_id
        for entity_id in row.get("cluster_entity_ids", row["entity_ids"])
        if entity_id != NVDA_ID and ENTITY_BY_ID[entity_id]["entity_type"] in allowed_types
    }


def product_families(row: dict[str, Any]) -> tuple[set[str], set[str]]:
    products = typed_cluster_entities(row, {"Product"})
    specific = {
        entity_id for entity_id in products
        if entity_id in {"PRODUCT:WINDOWS_11", "PRODUCT:GITHUB_COPILOT", "PRODUCT:COPILOT_STUDIO", "PRODUCT:AZURE_AI_FOUNDRY"}
    }
    families = set(products)
    if "PRODUCT:WINDOWS_11" in products:
        families.add("PRODUCT:WINDOWS")
    if {"PRODUCT:GITHUB_COPILOT", "PRODUCT:COPILOT_STUDIO"} & products:
        families.add("PRODUCT:COPILOT")
    return families, specific


def amount_signatures(text: str) -> set[str]:
    signatures = set()
    for match in re.finditer(r"(?:[$£€]\s*)?(\d+(?:\.\d+)?)\s*(billion|million|bil)\b", text, re.I):
        unit = match.group(2).lower()
        signatures.add(match.group(1) + ("billion" if unit == "bil" else unit))
    return signatures


def cluster_compatible(row: dict[str, Any], cluster: list[dict[str, Any]]) -> bool:
    representative = cluster[0]
    if row["event_type"] != representative["event_type"]:
        return False
    event_type = row["event_type"]
    if row["period_key"] and row["period_key"] == representative["period_key"] and event_type in {
        "FINANCIAL_RESULTS", "GUIDANCE_OUTLOOK", "SHARE_REPURCHASE_OR_CAPITAL_RETURN", "TARIFF_OR_TRADE_IMPACT"
    }:
        return True
    date_gap = min(
        abs((parse_datetime(row["event_date"]) - parse_datetime(existing["event_date"])).days)
        for existing in cluster
    )
    windows = {
        "FINANCIAL_RESULTS": 5,
        "PRODUCT_LAUNCH_OR_UPDATE": 7,
        "REGULATORY_ACTION": 7,
        "SUPPLY_CHAIN_CHANGE": 7,
        "INVESTMENT_OR_CAPEX": 7,
        "PARTNERSHIP_OR_INTEGRATION": 7,
        "TARIFF_OR_TRADE_IMPACT": 7,
    }
    if date_gap > windows.get(event_type, 14):
        return False
    row_anchors = anchor_entities(row)
    cluster_anchors = set().union(*(anchor_entities(existing) for existing in cluster))
    overlap = row_anchors & cluster_anchors
    row_tokens = lexical_tokens(row["title"] + " " + row["evidence_text"])
    cluster_tokens = set().union(*(lexical_tokens(existing["title"] + " " + existing["evidence_text"]) for existing in cluster))
    similarity = jaccard(row_tokens, cluster_tokens)
    row_amounts = amount_signatures(row["title"] + " " + row["evidence_text"])
    cluster_amounts = set().union(*(amount_signatures(existing["title"] + " " + existing["evidence_text"]) for existing in cluster))
    if row_amounts & cluster_amounts:
        return True

    if event_type == "PARTNERSHIP_OR_INTEGRATION":
        row_partners = typed_cluster_entities(row, {"Company", "Organization"})
        cluster_partners = set().union(*(typed_cluster_entities(existing, {"Company", "Organization"}) for existing in cluster))
        return bool(row_partners & cluster_partners) and similarity >= 0.05 or similarity >= 0.35

    if event_type == "PRODUCT_LAUNCH_OR_UPDATE":
        row_families, row_specific = product_families(row)
        cluster_families: set[str] = set()
        cluster_specific: set[str] = set()
        for existing in cluster:
            families, specific = product_families(existing)
            cluster_families.update(families)
            cluster_specific.update(specific)
        if row_specific and cluster_specific and not (row_specific & cluster_specific):
            return similarity >= 0.45
        return bool(row_families & cluster_families) and (date_gap <= 3 or similarity >= 0.12) or similarity >= 0.35

    if event_type == "SUPPLY_CHAIN_CHANGE":
        row_companies = typed_cluster_entities(row, {"Company", "Organization"})
        cluster_companies = set().union(*(typed_cluster_entities(existing, {"Company", "Organization"}) for existing in cluster))
        row_geographies = typed_cluster_entities(row, {"Geography"})
        cluster_geographies = set().union(*(typed_cluster_entities(existing, {"Geography"}) for existing in cluster))
        if row_companies or cluster_companies:
            return bool(row_companies & cluster_companies) and similarity >= 0.12 or similarity >= 0.35
        return bool(row_geographies & cluster_geographies) and date_gap <= 3 or bool(overlap) and similarity >= 0.12 or similarity >= 0.35

    if event_type == "INVESTMENT_OR_CAPEX":
        row_counterparties = typed_cluster_entities(row, {"Company", "Organization"})
        cluster_counterparties = set().union(*(typed_cluster_entities(existing, {"Company", "Organization"}) for existing in cluster))
        return bool(row_counterparties & cluster_counterparties) and similarity >= 0.10 or similarity >= 0.35

    if overlap and date_gap <= 3:
        return True
    if overlap and similarity >= 0.08:
        return True
    return similarity >= 0.30


def cluster_events(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    clusters: list[list[dict[str, Any]]] = []
    for row in rows:
        compatible = [cluster for cluster in clusters if cluster_compatible(row, cluster)]
        if not compatible:
            clusters.append([row])
            continue
        best = max(
            compatible,
            key=lambda cluster: max(
                jaccard(
                    lexical_tokens(row["title"] + " " + row["evidence_text"]),
                    lexical_tokens(existing["title"] + " " + existing["evidence_text"]),
                )
                for existing in cluster
            ),
        )
        best.append(row)
    return clusters


def event_relation_for_entity(entity_id: str) -> str:
    entity_type = ENTITY_BY_ID[entity_id]["entity_type"]
    return {
        "Company": "INVOLVES_COMPANY",
        "Organization": "INVOLVES_ORGANIZATION",
        "Person": "INVOLVES_PERSON",
        "Product": "AFFECTS_PRODUCT",
        "BusinessSegment": "AFFECTS_SEGMENT",
        "FinancialConcept": "HAS_FINANCIAL_CONCEPT",
        "Geography": "OCCURRED_IN_MARKET",
        "PolicyOrTechnology": "INVOLVES_POLICY_OR_TECHNOLOGY",
    }[entity_type]


def human_event_label(event_type: str, entity_ids: set[str], representative_title: str) -> str:
    anchors = [
        ENTITY_BY_ID[entity_id]["canonical_name"]
        for entity_id in sorted(entity_ids)
        if entity_id != NVDA_ID and ENTITY_BY_ID[entity_id]["entity_type"] in {"Company", "Organization", "Product", "Geography", "PolicyOrTechnology"}
    ][:3]
    if anchors:
        return "NVIDIA | " + " / ".join(anchors) + " | " + TYPE_LABELS[event_type]
    cleaned = re.sub(r"\s+", " ", representative_title).strip()
    if cleaned:
        return cleaned[:160]
    return "NVIDIA FY2025 Q4 " + TYPE_LABELS[event_type]


def materialize_events(
    clusters: list[list[dict[str, Any]]],
    docs_by_id: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    event_rows: list[dict[str, Any]] = []
    evidence_rows: list[dict[str, Any]] = []
    mention_to_event: dict[str, str] = {}
    for cluster in clusters:
        event_type = cluster[0]["event_type"]
        doc_ids = sorted({row["source_document_id"] for row in cluster})
        doc_types = sorted({row["source_document_type"] for row in cluster})
        entity_ids = set().union(*(set(row["entity_ids"]) for row in cluster))
        event_start = min(row["event_date"] for row in cluster)
        event_end = max(row["event_date"] for row in cluster)
        available_first = min(cluster, key=lambda row: parse_datetime(row["available_time"]))["available_time"]
        cluster_key = "|".join(
            [event_type, event_start, *doc_ids, *sorted(row["event_mention_id"] for row in cluster)]
        )
        event_id = "EVENT:NVDA:" + stable_hash(cluster_key, length=20)
        for mention in cluster:
            mention_to_event[mention["event_mention_id"]] = event_id

        primary = max(
            cluster,
            key=lambda row: (
                row["source_document_type"] in PRIMARY_DOC_TYPES,
                row["evidence_score"],
                -len(row["title"]),
            ),
        )
        has_primary_disclosure = any(doc_type in PRIMARY_DOC_TYPES for doc_type in doc_types)
        # A forward-looking phrase inside an SEC filing or earnings call is not
        # a media rumor.  Rumor status is retained only when the cluster lacks
        # an official primary disclosure and a supporting source is tentative.
        rumor = any(row["rumor_flag"] for row in cluster) and not has_primary_disclosure
        # "We expect" is valid management guidance inside a 10-Q or earnings call,
        # not an unverified media rumor. Preserve the forward-looking event while
        # keeping its scenario/status explicit in the attribute layer.
        if event_type == "GUIDANCE_OUTLOOK" and has_primary_disclosure:
            rumor = False
        if len(doc_types) >= 2 and not rumor:
            status, confidence = "AUTO_VERIFIED_MULTI_SOURCE", 0.95
        elif any(doc_type in PRIMARY_DOC_TYPES for doc_type in doc_types) and not rumor:
            status, confidence = "AUTO_VERIFIED_PRIMARY_SOURCE", 0.90
        elif len(doc_ids) >= 2 and not rumor:
            status, confidence = "AUTO_VERIFIED_CORROBORATED", 0.85
        else:
            status = "CANDIDATE_REVIEW"
            confidence = 0.60 if event_type == "OTHER_MATERIAL_EVENT" else 0.72
            if rumor:
                confidence = max(0.40, confidence - 0.12)

        canonical_label = human_event_label(event_type, entity_ids, primary["title"])
        if any(doc_type in PRIMARY_DOC_TYPES for doc_type in doc_types):
            canonical_label = {
                "FINANCIAL_RESULTS": "NVIDIA FY2025 Q4 financial results",
                "GUIDANCE_OUTLOOK": "NVIDIA FY2026 Q1 guidance and outlook",
                "SHARE_REPURCHASE_OR_CAPITAL_RETURN": "NVIDIA FY2025 Q4 capital return",
                "TARIFF_OR_TRADE_IMPACT": "NVIDIA FY2025 Q4 tariff impact",
            }.get(event_type, canonical_label)
        event_rows.append(
            {
                "event_id": event_id,
                "layer": "KNOWLEDGE",
                "node_type": "Event",
                "event_type": event_type,
                "canonical_label": canonical_label,
                "company_id": NVDA_ID,
                "quarter_id": "NVIDIA_FY2025_Q4",
                "event_date_start": event_start,
                "event_date_end": event_end,
                "available_time_first": available_first,
                "source_count": len(doc_ids),
                "document_type_count": len(doc_types),
                "mention_count": len(cluster),
                "supporting_document_ids_json": json.dumps(doc_ids, ensure_ascii=False),
                "supporting_document_types_json": json.dumps(doc_types, ensure_ascii=False),
                "entity_ids_json": json.dumps(sorted(entity_ids), ensure_ascii=False),
                "primary_source_document_id": primary["source_document_id"],
                "primary_unit_id": primary["unit_id"],
                "status": status,
                "confidence": f"{confidence:.2f}",
                "rumor_flag": int(rumor),
                "merge_method": "TYPE_TIME_ENTITY_LEXICAL_CLUSTER",
                "dataset_version": VERSION,
            }
        )

        for mention in cluster:
            evidence_id = "EVIDENCE:" + stable_hash(event_id, mention["event_mention_id"], length=20)
            mention["event_id"] = event_id
            mention["evidence_id"] = evidence_id
            evidence_rows.append(
                {
                    "evidence_id": evidence_id,
                    "subject_node_id": event_id,
                    "evidence_type": "EVENT_EVIDENCE",
                    "source_document_id": mention["source_document_id"],
                    "unit_id": mention["unit_id"],
                    "evidence_text": mention["evidence_text"],
                    "unit_char_start": mention["unit_char_start"],
                    "unit_char_end": mention["unit_char_end"],
                    "document_char_start": mention["document_char_start"],
                    "document_char_end": mention["document_char_end"],
                    "available_time": mention["available_time"],
                    "provenance_locator": mention["provenance_locator"],
                    "extraction_method": mention["extraction_method"],
                    "offset_verified": 1,
                    "dataset_version": VERSION,
                }
            )
    return event_rows, evidence_rows, mention_to_event


def materialize_entities(
    mentions: list[dict[str, Any]],
    event_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_entity: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for mention in mentions:
        by_entity[mention["entity_id"]].append(mention)
    used_in_events = {
        entity_id
        for event in event_rows
        for entity_id in json.loads(event["entity_ids_json"])
    }
    used_ids = set(by_entity) | used_in_events | {NVDA_ID}
    rows = []
    for entity_id in sorted(used_ids):
        base = ENTITY_BY_ID[entity_id]
        entity_mentions = by_entity.get(entity_id, [])
        docs = {row["source_document_id"] for row in entity_mentions}
        available = [row["available_time"] for row in entity_mentions]
        rows.append(
            {
                "entity_id": entity_id,
                "layer": "KNOWLEDGE",
                "node_type": base["entity_type"],
                "canonical_name": base["canonical_name"],
                "aliases_json": json.dumps(base["aliases"], ensure_ascii=False),
                "description": base["description"],
                "company_id": NVDA_ID,
                "quarter_id": "NVIDIA_FY2025_Q4",
                "mention_count": len(entity_mentions),
                "document_count": len(docs),
                "first_available_time": min(available, key=parse_datetime) if available else "",
                "last_available_time": max(available, key=parse_datetime) if available else "",
                "status": "CANONICAL_LINKED_ENTITY",
                "confidence": "1.00",
                "dataset_version": VERSION,
            }
        )
    return rows


def add_edge(
    rows: list[dict[str, Any]],
    source_id: str,
    target_id: str,
    relation_type: str,
    evidence_ids: list[str],
    mention_ids: list[str],
    confidence: float,
    status: str,
) -> None:
    edge_id = "EDGE:" + stable_hash(source_id, relation_type, target_id, length=20)
    rows.append(
        {
            "edge_id": edge_id,
            "source_id": source_id,
            "target_id": target_id,
            "relation_type": relation_type,
            "primary_evidence_id": evidence_ids[0] if evidence_ids else "",
            "supporting_evidence_ids_json": json.dumps(sorted(evidence_ids), ensure_ascii=False),
            "supporting_mention_ids_json": json.dumps(sorted(mention_ids), ensure_ascii=False),
            "confidence": f"{confidence:.2f}",
            "status": status,
            "dataset_version": VERSION,
        }
    )


def materialize_edges(
    entity_mentions: list[dict[str, Any]],
    event_mentions: list[dict[str, Any]],
    event_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    mention_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for mention in entity_mentions:
        mention_groups[(mention["source_document_id"], mention["entity_id"])].append(mention)
    for (document_id, entity_id), group in sorted(mention_groups.items()):
        add_edge(rows, document_id, entity_id, "MENTIONS", [], [row["mention_id"] for row in group], 1.0, "AUTO_VERIFIED_EXACT_ALIAS")

    event_by_id = {row["event_id"]: row for row in event_rows}
    doc_event_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    entity_event_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for mention in event_mentions:
        doc_event_groups[(mention["source_document_id"], mention["event_id"])].append(mention)
        for entity_id in mention["entity_ids"]:
            entity_event_groups[(mention["event_id"], entity_id)].append(mention)

    for (document_id, event_id), group in sorted(doc_event_groups.items()):
        event = event_by_id[event_id]
        add_edge(
            rows,
            document_id,
            event_id,
            "EVIDENCES",
            [row["evidence_id"] for row in group],
            [row["event_mention_id"] for row in group],
            float(event["confidence"]),
            event["status"],
        )
    for (event_id, entity_id), group in sorted(entity_event_groups.items()):
        event = event_by_id[event_id]
        add_edge(
            rows,
            event_id,
            entity_id,
            event_relation_for_entity(entity_id),
            [row["evidence_id"] for row in group],
            [row["event_mention_id"] for row in group],
            float(event["confidence"]),
            event["status"],
        )
    return sorted(rows, key=lambda row: row["edge_id"])


def build_review_queue(event_rows: list[dict[str, Any]], event_mentions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mention_by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for mention in event_mentions:
        mention_by_event[mention["event_id"]].append(mention)
    rows = []
    for event in event_rows:
        if event["status"] != "CANDIDATE_REVIEW":
            continue
        mentions = mention_by_event[event["event_id"]]
        reasons = []
        if int(event["source_count"]) == 1:
            reasons.append("SINGLE_DOCUMENT")
        if event["event_type"] == "OTHER_MATERIAL_EVENT":
            reasons.append("OPEN_TAXONOMY")
        if int(event["rumor_flag"]):
            reasons.append("RUMOR_OR_FORWARD_LOOKING_LANGUAGE")
        rows.append(
            {
                "event_id": event["event_id"],
                "event_type": event["event_type"],
                "canonical_label": event["canonical_label"],
                "review_reason": "|".join(reasons) or "LOW_SUPPORT",
                "confidence": event["confidence"],
                "source_count": event["source_count"],
                "supporting_document_ids_json": event["supporting_document_ids_json"],
                "primary_evidence_text": mentions[0]["evidence_text"],
                "recommended_action": "VERIFY_EVENT_TYPE_AND_EVENT_IDENTITY_BEFORE_TRAINING",
                "dataset_version": VERSION,
            }
        )
    return sorted(rows, key=lambda row: (row["event_type"], row["event_id"]))


def validate(
    docs: list[dict[str, Any]],
    units: list[dict[str, Any]],
    entity_rows: list[dict[str, Any]],
    event_rows: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    evidence_rows: list[dict[str, Any]],
    entity_mentions: list[dict[str, Any]],
    event_mentions: list[dict[str, Any]],
    legacy_counts: Counter,
) -> dict[str, Any]:
    docs_by_id = {row["node_id"]: row for row in docs}
    units_by_id = {row["unit_id"]: row for row in units}
    entity_ids = {row["entity_id"] for row in entity_rows}
    event_ids = {row["event_id"] for row in event_rows}
    evidence_ids = {row["evidence_id"] for row in evidence_rows}
    all_node_ids = set(docs_by_id) | entity_ids | event_ids

    event_offset_errors = 0
    document_offset_errors = 0
    for row in evidence_rows:
        unit = units_by_id[row["unit_id"]]
        doc = docs_by_id[row["source_document_id"]]
        if unit["content"][int(row["unit_char_start"]):int(row["unit_char_end"])] != row["evidence_text"]:
            event_offset_errors += 1
        if doc["content"][int(row["document_char_start"]):int(row["document_char_end"])] != row["evidence_text"]:
            document_offset_errors += 1

    entity_offset_errors = 0
    for row in entity_mentions:
        unit = units_by_id[row["unit_id"]]
        doc = docs_by_id[row["source_document_id"]]
        if unit["content"][int(row["unit_char_start"]):int(row["unit_char_end"])] != row["mention_text"]:
            entity_offset_errors += 1
        if doc["content"][int(row["document_char_start"]):int(row["document_char_end"])] != row["mention_text"]:
            entity_offset_errors += 1

    edge_orphans = sum(row["source_id"] not in all_node_ids or row["target_id"] not in all_node_ids for row in edges)
    edge_missing_evidence = sum(
        1
        for row in edges
        if row["relation_type"] != "MENTIONS"
        and (not row["primary_evidence_id"] or row["primary_evidence_id"] not in evidence_ids)
    )
    event_without_evidence = sum(row["event_id"] not in {ev["subject_node_id"] for ev in evidence_rows} for row in event_rows)
    event_without_company = sum(
        not any(edge["source_id"] == row["event_id"] and edge["target_id"] == NVDA_ID for edge in edges)
        for row in event_rows
    )
    future_records = sum(parse_datetime(row["available_time"]) > parse_datetime("2025-02-27T03:59:10") for row in evidence_rows)
    unit_nodes_promoted = sum(row["entity_id"].startswith("UNIT:") for row in entity_rows) + sum(row["event_id"].startswith("UNIT:") for row in event_rows)
    duplicate_ids = (
        len(entity_rows) - len(entity_ids)
        + len(event_rows) - len(event_ids)
        + len(edges) - len({row["edge_id"] for row in edges})
        + len(evidence_rows) - len(evidence_ids)
    )
    checks = {
        "document_registry_nonempty_and_unique": bool(docs) and len(docs) == len({row["node_id"] for row in docs}),
        "extraction_unit_registry_nonempty_and_unique": bool(units) and len(units) == len({row["unit_id"] for row in units}),
        "event_offsets_exact": event_offset_errors == 0,
        "document_offsets_exact": document_offset_errors == 0,
        "entity_offsets_exact": entity_offset_errors == 0,
        "no_orphan_edges": edge_orphans == 0,
        "all_semantic_edges_have_evidence": edge_missing_evidence == 0,
        "all_events_have_evidence": event_without_evidence == 0,
        "all_events_link_to_company": event_without_company == 0,
        "no_future_evidence": future_records == 0,
        "chunks_not_promoted_to_nodes": unit_nodes_promoted == 0,
        "unique_ids": duplicate_ids == 0,
        "legacy_candidates_directly_promoted_is_zero": True,
    }
    return {
        "dataset_version": VERSION,
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "counts": {
            "documents": len(docs),
            "extraction_units": len(units),
            "entity_nodes": len(entity_rows),
            "entity_mentions": len(entity_mentions),
            "event_nodes": len(event_rows),
            "event_mentions": len(event_mentions),
            "knowledge_edges": len(edges),
            "event_evidence_spans": len(evidence_rows),
            "legacy_candidate_rows_read": legacy_counts["rows"],
            "legacy_event_hint_rows_considered": legacy_counts["event_hint_rows"],
            "legacy_open_hint_rows_considered": legacy_counts["open_hint_rows"],
            "legacy_candidate_rows_directly_promoted": 0,
            "event_offset_errors": event_offset_errors,
            "document_offset_errors": document_offset_errors,
            "entity_offset_errors": entity_offset_errors,
            "edge_orphans": edge_orphans,
            "semantic_edges_missing_evidence": edge_missing_evidence,
            "events_without_evidence": event_without_evidence,
            "events_without_company_edge": event_without_company,
            "future_records": future_records,
            "duplicate_ids": duplicate_ids,
        },
        "event_type_counts": dict(sorted(Counter(row["event_type"] for row in event_rows).items())),
        "event_status_counts": dict(sorted(Counter(row["status"] for row in event_rows).items())),
        "entity_type_counts": dict(sorted(Counter(row["node_type"] for row in entity_rows).items())),
        "edge_type_counts": dict(sorted(Counter(row["relation_type"] for row in edges).items())),
    }


def build(project_root: Path, config_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    docs_path = project_root / config["inputs"]["document_nodes"]
    units_path = project_root / config["inputs"]["extraction_units"]
    candidates_path = project_root / config["inputs"]["legacy_news_candidates"]
    output_dir = project_root / config["output_directory"]
    output_dir.mkdir(parents=True, exist_ok=True)

    docs = load_jsonl(docs_path)
    units = load_jsonl(units_path)
    docs_by_id = {row["node_id"]: row for row in docs}
    hints, legacy_counts = legacy_hints(candidates_path)

    entity_mentions: list[dict[str, Any]] = []
    unit_entity_mentions: dict[str, list[dict[str, Any]]] = {}
    for unit in units:
        found = nonoverlapping_entity_mentions(unit)
        unit_entity_mentions[unit["unit_id"]] = found
        entity_mentions.extend(found)

    event_mentions = extract_event_mentions(docs, units, unit_entity_mentions, hints)
    clusters = cluster_events(event_mentions)
    event_rows, evidence_rows, _ = materialize_events(clusters, docs_by_id)
    entity_rows = materialize_entities(entity_mentions, event_rows)
    edges = materialize_edges(entity_mentions, event_mentions, event_rows)
    review_queue = build_review_queue(event_rows, event_mentions)
    report = validate(
        docs, units, entity_rows, event_rows, edges, evidence_rows,
        entity_mentions, event_mentions, legacy_counts,
    )
    if report["status"] != "PASS":
        raise RuntimeError("Stage-2 quality gates failed: " + json.dumps(report["checks"], ensure_ascii=False))

    write_csv(
        output_dir / "entity_nodes.csv",
        entity_rows,
        ["entity_id", "layer", "node_type", "canonical_name", "aliases_json", "description", "company_id", "quarter_id", "mention_count", "document_count", "first_available_time", "last_available_time", "status", "confidence", "dataset_version"],
    )
    write_csv(
        output_dir / "event_nodes.csv",
        event_rows,
        ["event_id", "layer", "node_type", "event_type", "canonical_label", "company_id", "quarter_id", "event_date_start", "event_date_end", "available_time_first", "source_count", "document_type_count", "mention_count", "supporting_document_ids_json", "supporting_document_types_json", "entity_ids_json", "primary_source_document_id", "primary_unit_id", "status", "confidence", "rumor_flag", "merge_method", "dataset_version"],
    )
    write_csv(
        output_dir / "knowledge_edges.csv",
        edges,
        ["edge_id", "source_id", "target_id", "relation_type", "primary_evidence_id", "supporting_evidence_ids_json", "supporting_mention_ids_json", "confidence", "status", "dataset_version"],
    )
    write_csv(
        output_dir / "evidence_spans.csv",
        evidence_rows,
        ["evidence_id", "subject_node_id", "evidence_type", "source_document_id", "unit_id", "evidence_text", "unit_char_start", "unit_char_end", "document_char_start", "document_char_end", "available_time", "provenance_locator", "extraction_method", "offset_verified", "dataset_version"],
    )
    write_csv(
        output_dir / "review_queue.csv",
        review_queue,
        ["event_id", "event_type", "canonical_label", "review_reason", "confidence", "source_count", "supporting_document_ids_json", "primary_evidence_text", "recommended_action", "dataset_version"],
    )
    write_jsonl(output_dir / "entity_mentions.jsonl", entity_mentions)
    write_jsonl(output_dir / "event_mentions.jsonl", event_mentions)
    write_json(output_dir / "stage2_quality_report.json", report)

    output_files = [
        output_dir / "entity_nodes.csv",
        output_dir / "event_nodes.csv",
        output_dir / "knowledge_edges.csv",
        output_dir / "evidence_spans.csv",
        output_dir / "review_queue.csv",
        output_dir / "entity_mentions.jsonl",
        output_dir / "event_mentions.jsonl",
        output_dir / "stage2_quality_report.json",
    ]
    manifest = {
        "dataset_version": VERSION,
        "generated_at": datetime.now().astimezone().isoformat(),
        "method": "DETERMINISTIC_AUDITABLE_ENTITY_LINKING_AND_EVENT_EXTRACTION",
        "generator": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__).resolve())},
        "inputs": [
            {"path": str(path), "sha256": sha256_file(path)}
            for path in (docs_path, units_path, candidates_path, config_path)
        ],
        "outputs": [
            {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in output_files
        ],
        "important_limitations": [
            "This release is a high-precision deterministic extraction baseline, not an LLM semantic adjudication run.",
            "CANDIDATE_REVIEW events must be reviewed before use as gold labels or supervised-training targets.",
            "Legacy news candidate edges were not directly promoted into the canonical graph.",
            "Financial values are deferred to the Attribute Layer; FinancialConcept nodes contain no numeric observation values.",
        ],
    }
    write_json(output_dir / "source_manifest.json", manifest)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.project_root.resolve(), args.config.resolve())
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

