"""Deterministic metric, unit and event metadata. No model calls or label access."""

from __future__ import annotations

import math
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Any


def phrase(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = re.sub(r"['\u2019]", "", text)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text)).strip()


class MetricRegistry:
    def __init__(self, config: dict[str, Any]) -> None:
        if config.get("status") != "READY":
            raise ValueError("Metric registry must be READY")
        self.metrics = {row["metric_id"]: row for row in config["metrics"]}
        if len(self.metrics) != len(config["metrics"]):
            raise ValueError("Duplicate canonical metric ID")
        self.aliases: dict[str, str] = {}
        self.source_ids: dict[str, str] = {}
        for key, row in self.metrics.items():
            for alias in row["aliases"]:
                normalized = phrase(alias)
                if normalized in self.aliases and self.aliases[normalized] != key:
                    raise ValueError(f"Ambiguous alias: {alias}")
                self.aliases[normalized] = key
            for raw_id in row["source_metric_ids"]:
                if raw_id in self.source_ids and self.source_ids[raw_id] != key:
                    raise ValueError(f"Ambiguous source ID: {raw_id}")
                self.source_ids[raw_id] = key

    def resolve(self, name: str, source_id: str = "") -> dict[str, Any]:
        from_alias = self.aliases.get(phrase(name))
        from_id = self.source_ids.get(source_id)
        if from_alias and from_id and from_alias != from_id:
            return {
                "metric_id": None,
                "metric_status": "CONFLICTING_ID_AND_NAME",
                "value_type": None,
            }
        resolved = from_id or from_alias
        if resolved:
            return {
                "metric_id": resolved,
                "metric_status": "EXACT_SOURCE_ID" if from_id else "EXACT_ALIAS",
                "value_type": self.metrics[resolved]["value_type"],
            }
        return {"metric_id": None, "metric_status": "UNRESOLVED", "value_type": None}


# canonical unit, factor from raw value, semantic dimension.
UNIT_SPECS = {
    "usd": ("USD million", "0.000001", "currency"),
    "usd dollars": ("USD million", "0.000001", "currency"),
    "usd thousand": ("USD million", "0.001", "currency"),
    "usd thousands": ("USD million", "0.001", "currency"),
    "usd million": ("USD million", "1", "currency"),
    "usd millions": ("USD million", "1", "currency"),
    "usd billion": ("USD million", "1000", "currency"),
    "usd billions": ("USD million", "1000", "currency"),
    "usd per share": ("USD per share", "1", "currency_per_share"),
    "percent": ("percent", "1", "percent"),
    "percentage": ("percent", "1", "percent"),
    "percentage point": ("percentage points", "1", "percentage_points"),
    "percentage points": ("percentage points", "1", "percentage_points"),
    "ratio": ("ratio", "1", "ratio"),
    "shares": ("shares", "1", "shares"),
    "shares millions": ("shares", "1000000", "shares"),
    "customers millions": ("customers", "1000000", "customers"),
    "count": ("count", "1", "count"),
    "gwh": ("GWh", "1", "energy"),
    "qualitative": ("qualitative", None, "qualitative"),
}


def unit_spec(unit: str) -> dict[str, Any]:
    spec = UNIT_SPECS.get(phrase(unit))
    if spec is None:
        return {
            "canonical_unit": None,
            "scale_factor": None,
            "dimension": None,
            "unit_status": "UNRESOLVED",
        }
    name, factor, dimension = spec
    return {
        "canonical_unit": name,
        "scale_factor": float(factor) if factor is not None else None,
        "dimension": dimension,
        "unit_status": "RESOLVED",
    }


def number(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool) or not str(value).strip():
        return None
    text = str(value).strip().replace(",", "")
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    try:
        result = Decimal(text)
        return result if result.is_finite() else None
    except InvalidOperation:
        return None


def normalize_numeric(raw_value: Any, raw_unit: str) -> dict[str, Any]:
    spec = unit_spec(raw_unit)
    result = {
        "raw_value": raw_value,
        "raw_unit": raw_unit,
        **spec,
        "canonical_value": None,
        "value_status": "NON_NUMERIC",
    }
    parsed = number(raw_value)
    if parsed is None:
        return result
    if spec["scale_factor"] is None:
        result["value_status"] = (
            "UNIT_UNRESOLVED" if spec["unit_status"] != "RESOLVED" else "QUALITATIVE"
        )
        return result
    converted = float(parsed * Decimal(str(spec["scale_factor"])))
    if not math.isfinite(converted):
        result["value_status"] = "NON_FINITE"
        return result
    result["canonical_value"] = converted
    result["value_status"] = "RESOLVED"
    return result


def numeric_target(question: str, registry: MetricRegistry) -> dict[str, Any]:
    match = re.search(r"(?:'s|\u2019s)\s+(.+?)\s+balance\b", question, re.IGNORECASE)
    if not match:
        return {
            "target_metric_text": None,
            "metric_id": None,
            "metric_status": "TARGET_PARSE_UNRESOLVED",
            "value_type": None,
        }
    text = match.group(1).strip()
    return {"target_metric_text": text, **registry.resolve(text)}


def family_metadata(
    text: str, rules: dict[str, Any], raw_type: str = ""
) -> dict[str, Any]:
    matches = []
    for rule in rules["family_patterns"]:
        match = re.search(rule["pattern"], text, re.IGNORECASE)
        if match:
            matches.append(
                {"event_family": rule["event_family"], "matched_text": match.group()}
            )
    source_family = rules["source_event_type_map"].get(raw_type)
    primary = source_family or (matches[0]["event_family"] if matches else None)
    return {
        "event_family": primary,
        "family_status": (
            "SOURCE_TYPE_MAPPING"
            if source_family
            else "LEXICAL_CUE" if matches else "UNRESOLVED"
        ),
        "source_event_type": raw_type or None,
        "family_candidates": matches,
    }


def stage_metadata(
    evidence: list[dict[str, Any]], rules: dict[str, Any]
) -> dict[str, Any]:
    signals = []
    for row in evidence:
        text = row["evidence_text"]
        for rule in rules["stage_patterns"]:
            for match in re.finditer(rule["pattern"], text, re.IGNORECASE):
                start = max(0, match.start() - 85)
                prefix = re.split(r"[.;!?\n]", text[start : match.start()])[-1]
                negated = bool(
                    re.search(
                        r"\b(no|not|never|without|yet to)\b(?:\W+\w+){0,5}\W*$",
                        prefix,
                        re.I,
                    )
                )
                speculative = bool(
                    re.search(
                        r"\b(will|would|may|might|could|plans? to|expects? to)\b",
                        prefix,
                        re.I,
                    )
                )
                stage = rule["event_stage"]
                asserted = not negated and (
                    not speculative or stage in {"planning", "discussion"}
                )
                signals.append(
                    {
                        "event_stage": stage,
                        "matched_text": match.group(),
                        "negated": negated,
                        "speculative_context": speculative,
                        "stage_asserted": asserted,
                        "source_evidence_id": row["source_evidence_id"],
                        "start": match.start(),
                        "end": match.end(),
                        "context": text[start : min(len(text), match.end() + 85)],
                    }
                )
    asserted = sorted({s["event_stage"] for s in signals if s["stage_asserted"]})
    current = asserted[0] if len(asserted) == 1 else "unknown"
    positive = {"approved", "completed", "execution"}
    negative = {"cancelled", "rejected", "delayed"}
    has_positive = bool(positive.intersection(asserted))
    has_negative = bool(negative.intersection(asserted))
    polarity = (
        "mixed"
        if has_positive and has_negative
        else "negative" if has_negative else "positive" if has_positive else "neutral"
    )
    return {
        "event_stage": current,
        "stage_status": (
            "SINGLE_EXPLICIT_STAGE"
            if len(asserted) == 1
            else "CONFLICTING_SIGNALS" if asserted else "UNRESOLVED"
        ),
        "stage_candidates": asserted,
        "stage_signals": signals,
        "signal_polarity": polarity,
        "stage_scope": "descriptive_of_source_event_not_target_forecast",
    }
