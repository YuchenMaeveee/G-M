"""Conservative target alignment and evidence roles over a fixed candidate set."""

from __future__ import annotations

import re
from typing import Any

from .common import sha256_text
from .normalization import MetricRegistry, phrase


def specific_terms(
    question: str, policy: dict[str, Any], aliases: list[str]
) -> set[str]:
    stop = set(policy["stopwords"])
    for alias in aliases:
        stop.update(phrase(alias).split())
    return {
        word
        for word in phrase(question).split()
        if len(word) >= 3
        and not word.isdigit()
        and not word.startswith("fy20")
        and word not in stop
    }


def jurisdictions(text: str, policy: dict[str, Any]) -> set[str]:
    found = set()
    for region, aliases in policy["jurisdictions"].items():
        for alias in aliases:
            # "us" as an English pronoun is not a geographical mention.
            flags = 0 if alias in {"US", "EU", "UK", "USA"} else re.IGNORECASE
            if re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", text, flags):
                found.add(region)
                break
    return found


def _windows(
    text: str, terms: set[str], width: int, maximum: int
) -> list[dict[str, Any]]:
    if not terms:
        return []
    regex = re.compile(
        r"\b(?:" + "|".join(re.escape(x) for x in sorted(terms)) + r")\b", re.I
    )
    candidates = {}
    for match in regex.finditer(text):
        start = max(0, match.start() - width // 2)
        end = min(len(text), start + width)
        excerpt = text[start:end]
        matched = sorted(set(phrase(excerpt).split()).intersection(terms))
        candidates[(start, end)] = {
            "start": start,
            "end": end,
            "text": excerpt,
            "matched_terms": matched,
            "text_sha256": sha256_text(excerpt),
        }
    selected = []
    for item in sorted(
        candidates.values(), key=lambda x: (-len(x["matched_terms"]), x["start"])
    ):
        if any(
            max(item["start"], old["start"]) < min(item["end"], old["end"])
            for old in selected
        ):
            continue
        selected.append(item)
        if len(selected) >= maximum:
            break
    return selected


def metric_passages(
    text: str,
    target: dict[str, Any],
    registry: MetricRegistry,
    policy: dict[str, Any],
) -> list[dict[str, Any]]:
    """Locate exact metric row labels, preserving nearby table headers and columns."""
    metric_id = target.get("metric_id")
    if not metric_id:
        return []
    passages = []
    for match in re.finditer(r"(?m)^[^\n]+", text):
        line = match.group()
        prefix = re.split(r"[$\d]", line, maxsplit=1)[0].strip(" \t:-")
        if registry.resolve(prefix)["metric_id"] != metric_id:
            continue
        if not re.search(r"\d", line[len(prefix) :]):
            continue
        start = max(0, match.start() - policy["numeric_context_before"])
        end = min(len(text), match.end() + policy["numeric_context_after"])
        if any(max(start, old["start"]) < min(end, old["end"]) for old in passages):
            continue
        passages.append(
            {
                "start": start,
                "end": end,
                "text": text[start:end],
                "text_sha256": sha256_text(text[start:end]),
                "metric_id": metric_id,
                "matched_label": prefix,
                "matched_line": line,
                "status": "EXACT_LABEL_TABLE_CONTEXT_UNVERIFIED",
                "numeric_value": None,
                "unit_and_column_verified": False,
                "reporting_period_verified": False,
            }
        )
        if len(passages) >= policy["max_passages_per_node"]:
            break
    return passages


def _families(
    target: dict[str, Any], event: dict[str, Any], policy: dict[str, Any]
) -> str:
    wanted = target.get("event_family")
    if wanted is None:
        return "unresolved"
    observed = {event.get("event_family")}
    observed.update(row["event_family"] for row in event.get("family_candidates", []))
    if wanted in observed:
        return "exact"
    if observed.intersection(policy["family_compatibility"].get(wanted, [])):
        return "compatible"
    return "mismatch"


def classify_evidence(
    node: dict[str, Any],
    target: dict[str, Any],
    *,
    attribute: dict[str, Any] | None,
    event: dict[str, Any] | None,
    context_company_id: str,
    company_aliases: list[str],
    registry: MetricRegistry,
    policy: dict[str, Any],
) -> dict[str, Any]:
    text = node.get("search_text") or node.get("label") or ""
    terms = specific_terms(target["question"], policy, company_aliases)
    role = "background"
    reason = "GENERAL_CONTEXT"
    info: dict[str, Any] = {
        "method": "RULE_BASED_NOT_HUMAN_VERIFIED",
        "target_metric_match": False,
        "event_family_match": None,
        "specific_terms": sorted(terms),
        "matched_specific_terms": [],
        "object_entity_ids_required": [],
        "object_entity_ids_matched": [],
        "target_jurisdictions": sorted(jurisdictions(target["question"], policy)),
        "evidence_jurisdictions": [],
        "jurisdiction_status": "not_required",
        "directional_role_deferred": False,
    }
    passages = []
    if target["task_type"] == "numeric":
        if attribute is not None:
            info["target_metric_match"] = attribute["metric_id"] == target.get(
                "metric_id"
            )
            if (
                info["target_metric_match"]
                and attribute["anchor_eligible"]
                and attribute["canonical_unit"] == target.get("canonical_unit")
            ):
                role, reason = "anchor", "EXACT_CURRENT_ACTUAL_COMPANY_METRIC_AND_UNIT"
            elif attribute["source_metric_id"] in policy[
                "numeric_driver_source_ids"
            ].get(target.get("metric_id"), []):
                role, reason = "driver", "EXPLICIT_DRIVER_MAPPING_NOT_TARGET_VALUE"
            elif info["target_metric_match"]:
                reason = "MATCHING_METRIC_BUT_ANCHOR_CONTRACT_NOT_SATISFIED"
            else:
                reason = "DIFFERENT_METRIC_NOT_AN_ANCHOR"
        elif node["canonical_type"] == "document":
            passages = metric_passages(text, target, registry, policy)
            if passages:
                role, reason = (
                    "anchor_candidate",
                    "EXACT_DOCUMENT_METRIC_LABEL_VALUE_NOT_VERIFIED",
                )
        matched = set(phrase(text).split()).intersection(terms)
        info["matched_specific_terms"] = sorted(matched)
        if role == "background" and not matched:
            role, reason = "unrelated", "NO_TARGET_TERMS_OR_EXPLICIT_DRIVER"
    else:
        source_evidence = event.get("source_evidence", []) if event else []
        ranked_quotes = []
        for quote in source_evidence:
            quote_text = quote["evidence_text"]
            matched = set(phrase(quote_text).split()).intersection(terms)
            ranked_quotes.append((len(matched), quote))
        selected_quotes = [
            q
            for n, q in sorted(
                ranked_quotes, key=lambda x: (-x[0], x[1]["source_evidence_id"])
            )
            if n
        ]
        selected_quotes = selected_quotes[: policy["max_passages_per_node"]]
        for quote in selected_quotes:
            passages.append(
                {
                    "text": quote["evidence_text"],
                    "text_sha256": quote["evidence_text_sha256"],
                    "source_evidence_id": quote["source_evidence_id"],
                    "source_file": quote["source_file"],
                    "source_csv_row": quote["source_csv_row"],
                    "source_document_id": quote["source_document_id"],
                    "source_unit_id": quote["source_unit_id"],
                    "available_time": quote["available_time"],
                    "provenance_locator": quote["provenance_locator"],
                    "origin": "STAGE02_EVIDENCE_SPAN",
                }
            )
        if not passages:
            passages = _windows(
                text,
                terms,
                policy["event_window_chars"],
                policy["max_passages_per_node"],
            )
            for item in passages:
                item["origin"] = "M0_SEARCH_TEXT_WINDOW"
        grounded_text = "\n".join(p["text"] for p in passages)
        matched = set(phrase(grounded_text).split()).intersection(terms)
        info["matched_specific_terms"] = sorted(matched)
        geo_target = set(info["target_jurisdictions"])
        geo_evidence = jurisdictions(grounded_text, policy)
        info["evidence_jurisdictions"] = sorted(geo_evidence)
        geo_ok = not geo_target or geo_target.issubset(geo_evidence)
        if geo_target:
            info["jurisdiction_status"] = (
                "matched" if geo_ok else "mismatch" if geo_evidence else "unknown"
            )
        if event:
            info["event_family_match"] = _families(target, event, policy)
            required = {
                row["entity_id"]
                for row in target.get("mentioned_entities", [])
                if row["entity_id"] != context_company_id
                and row.get("node_type")
                not in {"Geography", "FinancialConcept", "PolicyOrTechnology"}
            }
            observed = set(event.get("participant_entity_ids", []))
            obj_matched = required.intersection(observed)
            info["object_entity_ids_required"] = sorted(required)
            info["object_entity_ids_matched"] = sorted(obj_matched)
            objects_ok = not required or required.issubset(observed)
            subject_ok = context_company_id in observed
            info["context_company_in_event_participants"] = subject_ok
            minimum = min(policy["min_specific_term_matches"], len(terms))
            lexical_ok = len(matched) >= minimum and minimum > 0
            strong = (
                subject_ok
                and objects_ok
                and lexical_ok
                and geo_ok
                and info["event_family_match"] in {"exact", "compatible"}
            )
            # The signal must occur in a relevant cited passage, not elsewhere in a broad event.
            selected_ids = {p.get("source_evidence_id") for p in passages}
            signals = [
                s
                for s in event.get("stage_signals", [])
                if s["source_evidence_id"] in selected_ids
                and s["stage_asserted"]
                and len(set(phrase(s["context"]).split()).intersection(terms))
                >= minimum
                and minimum > 0
                and (
                    not geo_target
                    or geo_target.issubset(jurisdictions(s["context"], policy))
                )
                and all(
                    " " + phrase(entity["matched_alias"]) + " "
                    in " " + phrase(s["context"]) + " "
                    for entity in target.get("mentioned_entities", [])
                    if entity["entity_id"] in required
                )
            ]
            stages = {s["event_stage"] for s in signals}
            complex_question = bool(
                re.search(
                    policy["negative_or_complex_question_pattern"],
                    target["question"],
                    re.I,
                )
            )
            info["directional_role_deferred"] = complex_question
            info["aligned_stage_signals"] = signals
            negative = bool(stages.intersection({"cancelled", "rejected", "delayed"}))
            positive = bool(stages.intersection({"approved", "completed", "execution"}))
            precursor = bool(
                stages.intersection(
                    {"discussion", "planning", "application", "testing"}
                )
            )
            if (
                strong
                and not complex_question
                and not (negative and (positive or precursor))
            ):
                if negative:
                    role, reason = "counter", "ALIGNED_EXPLICIT_BLOCKER_SIGNAL"
                elif precursor:
                    role, reason = "precursor", "ALIGNED_PREPARATION_OR_PLANNING_SIGNAL"
                elif positive:
                    role, reason = "support", "ALIGNED_EXPLICIT_EXECUTION_SIGNAL"
                else:
                    role, reason = (
                        "related",
                        "ALIGNED_EVENT_WITHOUT_DECISIVE_STAGE_SIGNAL",
                    )
            elif matched:
                role, reason = "related" if strong else "background", (
                    "COMPLEX_PROPOSITION_DEFERRED"
                    if strong and complex_question
                    else "INSUFFICIENT_TARGET_ALIGNMENT_FOR_DIRECTIONAL_ROLE"
                )
            else:
                role, reason = "unrelated", "NO_SPECIFIC_TARGET_OVERLAP"
        elif (
            len(matched) >= min(policy["min_specific_term_matches"], len(terms))
            and matched
            and geo_ok
        ):
            role, reason = "related", "ALIGNED_CONTEXT_WITHOUT_EVENT_ROLE_INFERENCE"
        elif matched:
            role, reason = "background", "INSUFFICIENT_TOPIC_OR_JURISDICTION_ALIGNMENT"
        else:
            role, reason = "unrelated", "NO_SPECIFIC_TARGET_OVERLAP"
    return {
        "evidence_role": role,
        "role_reason": reason,
        "role_priority": policy["role_priority"][role],
        "target_alignment": info,
        "matched_passages": passages,
        "is_prediction": False,
    }
