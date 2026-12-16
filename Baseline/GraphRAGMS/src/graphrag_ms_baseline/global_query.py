from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
from graphrag.config.load_config import load_config as load_graphrag_config
from graphrag.query.factory import get_global_search_engine
from graphrag.query.indexer_adapters import (
    read_indexer_communities,
    read_indexer_entities,
    read_indexer_reports,
)
from graphrag.utils.api import load_search_prompt

from .common import (
    forbidden_keys,
    make_sample_id,
    normalize_answer_format,
    question_path,
    read_jsonl,
    selected_pairs,
    write_json,
    write_jsonl,
)


RETRIEVAL_METHOD = "GraphRAGMS_global"
NUMBER_RE = re.compile(r"-?\d(?:[\d_,]*\d)?(?:\.\d+)?(?:[eE][+-]?\d+)?")
REPORT_CITATION_RE = re.compile(r"Reports?\s*\(([^)]*)\)", re.IGNORECASE)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def _json_safe(value: Any) -> Any:
    if isinstance(value, pd.DataFrame):
        return [_json_safe(row) for row in value.to_dict(orient="records")]
    if isinstance(value, dict):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(child) for child in value]
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except (TypeError, ValueError):
            pass
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _context_summary(value: Any) -> Any:
    """Keep context provenance without duplicating full report text per query."""
    if isinstance(value, pd.DataFrame):
        preferred = [
            name
            for name in (
                "id",
                "short_id",
                "community",
                "title",
                "rank",
                "level",
                "occurrence weight",
            )
            if name in value.columns
        ]
        frame = value.loc[:, preferred] if preferred else value.iloc[:, :3]
        return _json_safe(frame)
    if isinstance(value, dict):
        return {str(key): _context_summary(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_context_summary(child) for child in value]
    return _json_safe(value)


def _extract_json_object(text: str) -> tuple[dict[str, Any] | None, str]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I)
    try:
        value = json.loads(cleaned)
        return (value, "OK") if isinstance(value, dict) else (None, "INVALID_JSON")
    except json.JSONDecodeError:
        pass
    repaired_number = re.sub(
        r'("answer"\s*:\s*)(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?)(?=\s*[,}])',
        lambda match: match.group(1) + match.group(2).replace(",", ""),
        cleaned,
    )
    if repaired_number != cleaned:
        try:
            value = json.loads(repaired_number)
            if isinstance(value, dict):
                return value, "REPAIRED_JSON"
        except json.JSONDecodeError:
            pass
    decoder = json.JSONDecoder()
    for index, character in enumerate(cleaned):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value, "REPAIRED_JSON"
    return None, "INVALID_JSON"


def _as_number(value: Any) -> int | float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    match = NUMBER_RE.search(str(value).replace("$", ""))
    if not match:
        return None
    normalized = match.group(0).replace(",", "").replace("_", "")
    number = float(normalized)
    return int(number) if number.is_integer() else number


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"true", "yes", "1"}:
        return True
    if normalized in {"false", "no", "0"}:
        return False
    return None


def _evidence_ids(value: Any, response: str) -> list[str]:
    observed: list[str] = []
    if isinstance(value, list):
        observed.extend(str(item).strip() for item in value if str(item).strip())
    for citation in REPORT_CITATION_RE.findall(response):
        for token in re.findall(r"\d+", citation):
            observed.append(f"R{token}")
    deduplicated: list[str] = []
    for item in observed:
        normalized = item if re.fullmatch(r"[A-Za-z]+\d+", item) else f"R{item}"
        if normalized not in deduplicated:
            deduplicated.append(normalized)
    return deduplicated


def parse_global_response(
    response: str, answer_format: str, default_unit: str
) -> tuple[dict[str, Any] | None, str]:
    value, parse_status = _extract_json_object(response)
    if value is None:
        return None, parse_status

    common = {
        "confidence": _as_number(value.get("confidence")),
        "evidence_ids": _evidence_ids(value.get("evidence_ids"), response),
        "rationale": str(value.get("rationale") or "").strip(),
    }
    if answer_format.lower() == "number":
        answer = _as_number(value.get("answer"))
        if answer is None:
            return None, "INVALID_SCHEMA"
        parsed = {
            "answer": answer,
            "unit": str(value.get("unit") or default_unit),
            **common,
        }
    else:
        answer = _as_bool(value.get("answer"))
        if answer is None:
            return None, "INVALID_SCHEMA"
        probability = _as_number(value.get("probability_true"))
        if probability is None:
            probability = 1.0 if answer else 0.0
        probability = max(0.0, min(1.0, float(probability)))
        parsed = {
            "answer": answer,
            "probability_true": probability,
            **common,
        }
    if parsed["confidence"] is None:
        parsed["confidence"] = 0.0
    parsed["confidence"] = max(0.0, min(1.0, float(parsed["confidence"])))
    return parsed, parse_status


def _query_text(row: dict[str, Any]) -> str:
    question = str(row["question"]).strip()
    if row["answer_format"].lower() == "number":
        task_instruction = (
            "Task type: numeric. "
            f"Required unit: {row.get('unit') or 'the unit stated in the question'}."
        )
    else:
        task_instruction = "Task type: boolean event forecast."
    return (
        f"Forecasting question: {question}\n\n"
        f"{task_instruction}\n"
        "Use only the indexed community reports. Do not use outside or future knowledge. "
        "Identify historical facts and forecast drivers relevant to making the best forecast "
        "supported by information available at the source-quarter cutoff."
    )


def load_query_manifest(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for company, quarter in selected_pairs(cfg):
        path = question_path(cfg, company, quarter)
        questions = read_jsonl(path)
        expected_per_pair = int(cfg["experiment"]["expected_questions_per_company_quarter"])
        if len(questions) != expected_per_pair:
            raise ValueError(f"Expected {expected_per_pair} questions in {path}, got {len(questions)}")
        input_manifest_path = (
            Path(cfg["project"]["output_root"])
            / "01_input"
            / company
            / quarter
            / "manifest.json"
        )
        input_manifest = json.loads(input_manifest_path.read_text(encoding="utf-8"))
        for question in questions:
            blocked = forbidden_keys(question)
            if blocked:
                raise ValueError(f"Forbidden pre-prediction keys in {path}: {blocked}")
            answer_format, repaired = normalize_answer_format(question)
            row = {
                "sample_id": make_sample_id(company, quarter, question["question"]),
                "company": company,
                "source_quarter": quarter,
                "question_id": question.get("id"),
                "question": question["question"],
                "category": question.get("category"),
                "answer_format": answer_format,
                "answer_format_repaired": repaired,
                "unit": question.get("unit", ""),
                "information_cutoff": input_manifest.get("graph_as_of"),
                "retrieval_method": RETRIEVAL_METHOD,
                "prompt_version": cfg["global_query"]["prompt_version"],
                "workspace": str(
                    Path(cfg["project"]["output_root"])
                    / "02_indexes"
                    / company
                    / quarter
                ),
            }
            row["query_text"] = _query_text(row)
            rows.append(row)
    expected = int(cfg["experiment"]["expected_total_questions"])
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} total questions, got {len(rows)}")
    ids = [row["sample_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Query sample_id values are not unique")
    return rows


def _make_engine(
    workspace: Path,
    community_level: int,
    dynamic: bool,
    response_type: str,
    map_max_completion_tokens: int,
    reduce_max_completion_tokens: int,
    map_system_prompt: str,
    reduce_system_prompt: str,
):
    config = load_graphrag_config(root_dir=workspace)
    output = workspace / "output"
    entities_df = pd.read_parquet(output / "entities.parquet")
    communities_df = pd.read_parquet(output / "communities.parquet")
    reports_df = pd.read_parquet(output / "community_reports.parquet")
    communities = read_indexer_communities(communities_df, reports_df)
    reports = read_indexer_reports(
        reports_df,
        communities_df,
        community_level=community_level,
        dynamic_community_selection=dynamic,
    )
    entities = read_indexer_entities(entities_df, communities_df, community_level)
    engine = get_global_search_engine(
        config=config,
        reports=reports,
        entities=entities,
        communities=communities,
        response_type=response_type,
        dynamic_community_selection=dynamic,
        map_system_prompt=map_system_prompt,
        reduce_system_prompt=reduce_system_prompt,
        general_knowledge_inclusion_prompt=load_search_prompt(
            config.global_search.knowledge_prompt
        ),
    )
    engine.map_llm_params["max_completion_tokens"] = map_max_completion_tokens
    engine.reduce_llm_params["max_completion_tokens"] = reduce_max_completion_tokens
    return engine


def _usage(result: Any, query_text: str, tokenizer: Any, model_id: str, cfg: dict[str, Any]) -> dict[str, Any]:
    categories = dict(result.llm_calls_categories or {})
    query_calls = int(categories.get("map", 0)) + int(categories.get("reduce", 0))
    query_tokens = len(tokenizer.encode(query_text)) * query_calls
    input_tokens = int(result.prompt_tokens) + query_tokens
    output_tokens = int(result.output_tokens)
    prices = cfg["global_query"]["pricing_per_million_tokens"]
    cost = (
        input_tokens / 1_000_000 * float(prices["input"])
        + output_tokens / 1_000_000 * float(prices["output"])
    )
    return {
        "model_id": model_id,
        "llm_calls": int(result.llm_calls),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "estimated_cost_usd": round(cost, 6),
        "llm_calls_categories": categories,
        "input_tokens_categories": _json_safe(result.prompt_tokens_categories or {}),
        "output_tokens_categories": _json_safe(result.output_tokens_categories or {}),
        "query_tokens_added": query_tokens,
        "counting_method": "GraphRAG tokenizer estimate including repeated user query",
    }


def aggregate_usage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    usage_rows = [row.get("usage") or {} for row in rows if row.get("status") == "OK"]
    return {
        "queries": len(usage_rows),
        "llm_calls": sum(int(row.get("llm_calls", 0)) for row in usage_rows),
        "input_tokens": sum(int(row.get("input_tokens", 0)) for row in usage_rows),
        "output_tokens": sum(int(row.get("output_tokens", 0)) for row in usage_rows),
        "total_tokens": sum(int(row.get("total_tokens", 0)) for row in usage_rows),
        "estimated_cost_usd": round(
            sum(float(row.get("estimated_cost_usd", 0)) for row in usage_rows), 6
        ),
    }


async def _run_pending(
    cfg: dict[str, Any],
    pending: list[dict[str, Any]],
    checkpoint_path: Path,
    existing_rows: list[dict[str, Any]],
) -> None:
    query_cfg = cfg["global_query"]
    community_level = int(query_cfg["community_level"])
    dynamic = bool(query_cfg.get("dynamic_community_selection", False))
    response_type = str(query_cfg["response_type"])
    model_id = str(cfg["answer_model"]["model_id"])
    project_root = Path(cfg["_config_path"]).parent
    map_system_prompt = (project_root / str(query_cfg["map_prompt"])).read_text(
        encoding="utf-8"
    )
    reduce_system_prompt = (
        project_root / str(query_cfg["reduce_prompt"])
    ).read_text(encoding="utf-8")
    engine = None
    active_workspace: Path | None = None
    total_expected = int(cfg["experiment"]["expected_total_questions"])

    for row in pending:
        workspace = Path(row["workspace"])
        if workspace != active_workspace:
            engine = _make_engine(
                workspace,
                community_level,
                dynamic,
                response_type,
                int(query_cfg.get("map_max_completion_tokens", 1000)),
                int(query_cfg.get("reduce_max_completion_tokens", 512)),
                map_system_prompt,
                reduce_system_prompt,
            )
            active_workspace = workspace
        assert engine is not None
        started = time.perf_counter()
        result = await engine.search(query=row["query_text"])
        response = str(result.response or "").strip()
        parsed, parse_status = parse_global_response(
            response, row["answer_format"], str(row.get("unit") or "")
        )
        usage = _usage(result, row["query_text"], engine.tokenizer, model_id, cfg)
        record = {
            **{key: value for key, value in row.items() if key != "query_text"},
            "status": "OK",
            "query_text": row["query_text"],
            "query_method": "global",
            "community_level": community_level,
            "dynamic_community_selection": dynamic,
            "model_id": model_id,
            "response": response,
            "parse_status": parse_status,
            "parsed": parsed,
            "usage": usage,
            "completion_time_seconds": round(time.perf_counter() - started, 6),
            "context_records": _context_summary(result.context_data),
            "reduce_context": _json_safe(result.reduce_context_data),
            "map_responses": [
                {
                    "points": _json_safe(map_result.response),
                    "llm_calls": int(map_result.llm_calls),
                    "input_tokens": int(map_result.prompt_tokens),
                    "output_tokens": int(map_result.output_tokens),
                }
                for map_result in result.map_responses
            ],
        }
        _append_jsonl(checkpoint_path, record)
        existing_rows.append(record)
        completed = len({item["sample_id"] for item in existing_rows if item.get("status") == "OK"})
        total_usage = aggregate_usage(existing_rows)
        print(
            f"[{completed}/{total_expected}] {row['company']} {row['source_quarter']} "
            f"{row['question_id']} {parse_status}",
            flush=True,
        )
        print(
            "    used tokens: "
            f"input={usage['input_tokens']:,}, output={usage['output_tokens']:,}, "
            f"total={usage['total_tokens']:,}; cost=${usage['estimated_cost_usd']:.4f}",
            flush=True,
        )
        print(
            "    cumulative: "
            f"total={total_usage['total_tokens']:,}; "
            f"cost=${total_usage['estimated_cost_usd']:.4f}",
            flush=True,
        )


def run_global_queries(
    cfg: dict[str, Any],
    *,
    limit: int | None = None,
    start_index: int = 1,
    dry_run: bool = False,
    retry_parse_failures: bool = False,
) -> dict[str, Any]:
    if limit is not None and limit < 1:
        raise ValueError("--limit must be at least 1")
    manifest = load_query_manifest(cfg)
    expected = len(manifest)
    if start_index < 1 or start_index > expected:
        raise ValueError(f"--start-index must be between 1 and {expected}")

    root = Path(cfg["project"]["output_root"])
    prompt_dir = root / "04_prompts"
    query_manifest_path = prompt_dir / "global_search_queries.jsonl"
    write_jsonl(query_manifest_path, manifest)
    write_json(
        prompt_dir / "prompt_manifest.json",
        {
            "status": "PROMPTS_BUILT",
            "baseline": "GraphRAGMS",
            "retrieval_method": RETRIEVAL_METHOD,
            "prompt_version": cfg["global_query"]["prompt_version"],
            "queries": len(manifest),
            "api_calls": 0,
        },
    )

    checkpoint_path = root / "03_retrieval" / "global_search_checkpoint.jsonl"
    existing_rows = read_jsonl(checkpoint_path) if checkpoint_path.exists() else []
    parse_failure_rows = [
        row
        for row in existing_rows
        if row.get("status") == "OK"
        and row.get("parse_status") not in {"OK", "REPAIRED_JSON"}
    ]
    retry_ids = {str(row["sample_id"]) for row in parse_failure_rows}
    if retry_parse_failures and parse_failure_rows and not dry_run:
        history_path = root / "03_retrieval" / "parse_failure_history.jsonl"
        for row in parse_failure_rows:
            _append_jsonl(history_path, row)
        existing_rows = [
            row for row in existing_rows if str(row.get("sample_id")) not in retry_ids
        ]
        write_jsonl(checkpoint_path, existing_rows)
    existing_ids = [str(row.get("sample_id")) for row in existing_rows]
    if len(set(existing_ids)) != len(existing_ids):
        raise ValueError("Checkpoint contains duplicate sample_id values")
    completed_ids = {
        str(row["sample_id"]) for row in existing_rows if row.get("status") == "OK"
    }
    candidates = manifest[start_index - 1 :]
    if retry_parse_failures:
        pending = [row for row in candidates if row["sample_id"] in retry_ids]
    else:
        pending = [row for row in candidates if row["sample_id"] not in completed_ids]
    if limit is not None:
        pending = pending[:limit]

    if dry_run:
        first = pending[0] if pending else None
        result = {
            "status": "DRY_RUN",
            "queries": expected,
            "already_completed": len(completed_ids),
            "selected_pending": len(pending),
            "parse_failures_available_for_retry": len(parse_failure_rows),
            "first_pending": (
                {
                    key: first[key]
                    for key in ("sample_id", "company", "source_quarter", "question_id", "workspace")
                }
                if first
                else None
            ),
            "query_manifest_path": str(query_manifest_path),
            "checkpoint_path": str(checkpoint_path),
        }
        return result

    api_key_env = str(
        cfg["global_query"].get("api_key_env", cfg["answer_model"]["api_key_env"])
    )
    if pending and not os.getenv(api_key_env):
        raise RuntimeError(
            f"{api_key_env} is missing in this terminal"
        )
    if pending:
        asyncio.run(_run_pending(cfg, pending, checkpoint_path, existing_rows))

    checkpoint_rows = read_jsonl(checkpoint_path) if checkpoint_path.exists() else []
    completed_ids = {
        str(row["sample_id"]) for row in checkpoint_rows if row.get("status") == "OK"
    }
    usage = aggregate_usage(checkpoint_rows)
    summary = {
        "status": "COMPLETED" if len(completed_ids) == expected else "PARTIAL",
        "baseline": "GraphRAGMS",
        "retrieval_method": RETRIEVAL_METHOD,
        "query_method": "global",
        "model_id": cfg["answer_model"]["model_id"],
        "community_level": cfg["global_query"]["community_level"],
        "dynamic_community_selection": cfg["global_query"].get(
            "dynamic_community_selection", False
        ),
        "queries": expected,
        "completed": len(completed_ids),
        "remaining": expected - len(completed_ids),
        "parse_failures": sum(
            row.get("parse_status") not in {"OK", "REPAIRED_JSON"}
            for row in checkpoint_rows
            if row.get("status") == "OK"
        ),
        "usage": usage,
        "parse_failure_history_path": str(
            root / "03_retrieval" / "parse_failure_history.jsonl"
        ),
        "checkpoint_path": str(checkpoint_path),
    }
    write_json(root / "03_retrieval" / "query_manifest.json", summary)
    return summary
