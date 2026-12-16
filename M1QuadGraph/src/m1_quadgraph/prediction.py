"""Unified numeric/event prediction runner with resumable, metered API calls."""

from __future__ import annotations
import json
import os
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from .common import (
    PROJECT_ROOT,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_text,
    write_json,
    write_jsonl,
)
from . import numeric, events
from .prompts import compact


def load_policy(cfg):
    policy = read_json(PROJECT_ROOT / cfg["answer"]["validation"]["policy_file"])
    numeric_policy = read_json(
        PROJECT_ROOT / cfg["answer"]["validation"]["numeric_policy_file"]
    )["validation"]
    return {**policy, "numeric": numeric_policy}


def _preflight(cfg):
    root = Path(cfg["project"]["output_root"])
    path = root / "04_prompts/prompts.jsonl"
    manifest = read_json(root / "04_prompts/prompt_manifest.json")
    if (
        manifest["status"] != "PROMPTS_BUILT"
        or sha256_file(path) != manifest["prompts_sha256"]
    ):
        raise ValueError(
            "Complete stage 04 before stage 05; prompts must match their manifest"
        )
    prompts = read_jsonl(path)
    if len(prompts) != cfg["experiment"]["expected_total_questions"] or len(
        {p["sample_id"] for p in prompts}
    ) != len(prompts):
        raise ValueError("Missing or duplicated prompts")
    fixed = {
        k: cfg["answer"][k]
        for k in (
            "provider",
            "model_id",
            "temperature",
            "max_output_tokens",
            "store",
            "tools_enabled",
        )
    }
    if fixed["provider"] != "openai" or fixed["store"] or fixed["tools_enabled"]:
        raise ValueError(
            "Only direct OpenAI Responses without tools/storage are supported"
        )
    policy = load_policy(cfg)
    sources = {
        p.name: sha256_file(p)
        for p in [
            Path(__file__),
            Path(__file__).with_name("numeric.py"),
            Path(__file__).with_name("events.py"),
            Path(__file__).with_name("response_schema.py"),
        ]
    }
    signature = sha256_text(
        compact(
            {
                "prompt_sha256": manifest["prompts_sha256"],
                "model": fixed,
                "policy": policy,
                "code": sources,
                "pricing": cfg["answer"]["pricing_per_million_tokens"],
            }
        )
    )
    for prompt in prompts:
        if prompt["prompt_signature"] != manifest["prompt_signature"]:
            raise ValueError("Mixed prompt sets")
        fmt = prompt["response_text_config"]["format"]
        if fmt["type"] != "json_schema" or fmt["strict"] is not True:
            raise ValueError("Strict structured outputs are required")
    return {
        "root": root,
        "prompts": prompts,
        "policy": policy,
        "signature": signature,
        "prompt_signature": manifest["prompt_signature"],
        "sources": sources,
    }


def _read_ledger(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path) if path.is_file() else []


def _load_attempts(
    prepared: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    directory = prepared["root"] / "05_predictions"
    originals = _read_ledger(directory / "direct_checkpoint.jsonl")
    retries = _read_ledger(directory / "retry_attempts.jsonl")
    allowed = {p["sample_id"] for p in prepared["prompts"]}
    initial_ids, counts = set(), Counter()
    for row in originals + retries:
        if row["run_signature"] != prepared["signature"]:
            raise ValueError(
                "Checkpoint inputs/model/code differ; use a new output directory"
            )
        if row["sample_id"] not in allowed:
            raise ValueError("Attempt references an unknown prompt")
    for row in originals:
        if row["sample_id"] in initial_ids or row["attempt_index"] != 0:
            raise ValueError(
                "Duplicate initial checkpoint ID or invalid attempt number"
            )
        initial_ids.add(row["sample_id"])
    for row in retries:
        sid = row["sample_id"]
        counts[sid] += 1
        if (
            sid not in initial_ids
            or row["attempt_index"] != counts[sid]
            or counts[sid] > prepared["policy"]["invalid_output_retry_limit"]
        ):
            raise ValueError("Retry history is inconsistent with the bounded policy")
    return originals, retries


def usage_dict(response: Any, pricing: dict[str, Any]) -> dict[str, Any]:
    usage = getattr(response, "usage", None)
    raw = (
        usage.model_dump(mode="json")
        if hasattr(usage, "model_dump")
        else dict(usage or {})
    )
    input_tokens = int(raw.get("input_tokens") or 0)
    output_tokens = int(raw.get("output_tokens") or 0)
    cached = int((raw.get("input_tokens_details") or {}).get("cached_tokens") or 0)
    if min(input_tokens, output_tokens, cached) < 0 or cached > input_tokens:
        raise ValueError("Invalid API token usage")
    cost = (
        (input_tokens - cached) * pricing["input"]
        + cached * pricing["cached_input"]
        + output_tokens * pricing["output"]
    ) / 1_000_000
    return {
        **raw,
        "usage_available": bool(raw),
        "input_tokens": input_tokens,
        "cached_input_tokens": cached,
        "output_tokens": output_tokens,
        "total_tokens": int(raw.get("total_tokens") or input_tokens + output_tokens),
        "estimated_cost_usd": round(cost, 9),
        "cost_is_billing_record": False,
    }


def aggregate_usage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {
        key: sum(r["usage"][key] for r in rows)
        for key in (
            "input_tokens",
            "cached_input_tokens",
            "output_tokens",
            "total_tokens",
        )
    }
    return {
        "llm_calls": len(rows),
        **result,
        "estimated_cost_usd": round(
            sum(r["usage"]["estimated_cost_usd"] for r in rows), 9
        ),
        "responses_without_usage": sum(not r["usage"]["usage_available"] for r in rows),
        "pricing_type": "reference_estimate_not_billing",
    }


def _metadata(prompt: dict[str, Any]) -> dict[str, Any]:
    return {
        key: prompt.get(key)
        for key in (
            "sample_id",
            "company",
            "source_quarter",
            "question_id",
            "question",
            "category",
            "answer_format",
            "task_type",
            "unit",
            "information_cutoff",
            "prompt_version",
        )
    }


def _assess(
    row: dict[str, Any], prompt: dict[str, Any], policy: dict[str, Any]
) -> dict[str, Any]:
    if prompt["task_type"] == "numeric":
        return numeric.assess(row, prompt, policy["numeric"])
    return events.assess(row, prompt, policy)


def _response_record(
    response: Any,
    prompt: dict[str, Any],
    prepared: dict[str, Any],
    cfg: dict[str, Any],
    attempt_index: int,
    request_messages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    dump = response.model_dump(mode="json") if hasattr(response, "model_dump") else {}
    refusals = [
        part.get("refusal", "refused")
        for item in dump.get("output", [])
        if item.get("type") == "message"
        for part in item.get("content", [])
        if part.get("type") == "refusal"
    ]
    record = {
        **_metadata(prompt),
        "run_signature": prepared["signature"],
        "prompt_signature": prepared["prompt_signature"],
        "prompt_messages_sha256": sha256_text(compact(prompt["messages"])),
        "attempt_index": attempt_index,
        "model_id": cfg["answer"]["model_id"],
        "response_id": getattr(response, "id", None),
        "request_id": getattr(response, "_request_id", None),
        "response_status": getattr(response, "status", None),
        "incomplete_details": dump.get("incomplete_details"),
        "refusals": refusals,
        "response": str(response.output_text or "").strip(),
        "usage": usage_dict(response, cfg["answer"]["pricing_per_million_tokens"]),
        "raw_response": dump,
        "response_format": "json_schema_strict",
        "max_output_tokens": cfg["answer"]["max_output_tokens"],
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    record.update(_assess(record, prompt, prepared["policy"]))
    record["request_messages_sha256"] = sha256_text(
        compact(request_messages or prompt["messages"])
    )
    record["retry_request_messages"] = request_messages if attempt_index else None
    return record


def _append_durable(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(compact(record) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


@contextmanager
def _run_lock(directory: Path) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".runner.lock").open("a+b") as lock:
        if lock.seek(0, 2) == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(
                "Another M1 answer/retry process is already running"
            ) from exc
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _effective(
    prepared: dict[str, Any],
    originals: list[dict[str, Any]],
    retries: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    prompts = {p["sample_id"]: p for p in prepared["prompts"]}
    active = {}
    for row in originals:
        active[row["sample_id"]] = {
            **row,
            **_assess(row, prompts[row["sample_id"]], prepared["policy"]),
        }
    for row in retries:
        checked = {**row, **_assess(row, prompts[row["sample_id"]], prepared["policy"])}
        if checked["parse_status"] == "OK":
            active[row["sample_id"]] = checked
    return active


def _materialize(
    prepared: dict[str, Any],
    cfg: dict[str, Any],
    processed: int,
    session_rows: list[dict[str, Any]],
    interruption: str | None = None,
) -> dict[str, Any]:
    directory = prepared["root"] / "05_predictions"
    originals, retries = _load_attempts(prepared)
    active = _effective(prepared, originals, retries)
    parsed_rows, raw_rows, checks_rows = [], [], []
    for prompt in prepared["prompts"]:
        if prompt["sample_id"] not in active:
            continue
        row = active[prompt["sample_id"]]
        parsed = row["parsed"] or {"answer": None}
        metadata = {
            **_metadata(prompt),
            "attempt_index": row["attempt_index"],
            "response_id": row["response_id"],
            "model_id": row["model_id"],
            "run_signature": row["run_signature"],
        }
        parsed_rows.append(
            {
                **metadata,
                **parsed,
                "parse_status": row["parse_status"],
                "validation_status": row["validation"]["status"],
                "validation_flags": row["validation"]["flags"],
                "validation_warnings": row["validation"]["warnings"],
            }
        )
        raw_rows.append(
            {
                **metadata,
                "response": row["response"],
                "usage": row["usage"],
                "parse_status": row["parse_status"],
                "incomplete_details": row["incomplete_details"],
            }
        )
        if "model_payload" in row:
            raw_rows[-1].update(
                model_payload=row["model_payload"], derivation=row["derivation"]
            )
        checks_rows.append(
            {
                **metadata,
                "parse_status": row["parse_status"],
                "parse_errors": row["parse_errors"],
                **row["validation"],
            }
        )
    write_jsonl(directory / "parsed_predictions.jsonl", parsed_rows)
    write_jsonl(directory / "raw_generations.jsonl", raw_rows)
    write_jsonl(directory / "validation_results.jsonl", checks_rows)
    attempted_retries = Counter(r["sample_id"] for r in retries)
    invalid = [sid for sid, row in active.items() if row["parse_status"] != "OK"]
    api_errors = _read_ledger(directory / "api_errors.jsonl")
    result = {
        "status": (
            "INTERRUPTED"
            if interruption
            else "COMPLETED" if len(active) == len(prepared["prompts"]) else "PARTIAL"
        ),
        "baseline": "M1QuadGraph",
        "retrieval_method": cfg["retrieval"]["retrieval_method"],
        "execution_mode": "m1_subgraph_retrieval_then_direct_answer",
        "model_id": cfg["answer"]["model_id"],
        "temperature": cfg["answer"]["temperature"],
        "max_output_tokens": cfg["answer"]["max_output_tokens"],
        "store": cfg["answer"]["store"],
        "tools_enabled": False,
        "response_formats": ["json_schema_strict"],
        "structured_outputs_applied_to_all": True,
        "prompt_signature": prepared["prompt_signature"],
        "run_signature": prepared["signature"],
        "prompt_definition": cfg["prompt"]["version"],
        "numeric_answer_construction": "reference_plus_signed_magnitude",
        "event_answer_construction": "model_boolean_probability_and_diagnostics",
        "numeric_contract_failures": sum(
            r["parse_status"] == "INVALID_NUMERIC_CONTRACT" for r in parsed_rows
        ),
        "prompts": len(prepared["prompts"]),
        "predictions": len(active),
        "remaining": len(prepared["prompts"]) - len(active),
        "processed_this_run": processed,
        "parse_failures": len(invalid),
        "repaired_json": 0,
        "consistency_flagged": sum(
            r["validation_status"] == "FLAGGED" for r in parsed_rows
        ),
        "consistency_flag_counts": dict(
            Counter(flag for r in parsed_rows for flag in r["validation_flags"])
        ),
        "validation_warning_counts": dict(
            Counter(
                warning for r in parsed_rows for warning in r["validation_warnings"]
            )
        ),
        "numeric_abstentions": sum(
            r["task_type"] == "numeric"
            and r["parse_status"] == "OK"
            and r["answer"] is None
            for r in parsed_rows
        ),
        "retry_calls": len(retries),
        "retry_successes": sum(row["attempt_index"] > 0 for row in active.values()),
        "retry_pending": sum(
            attempted_retries[sid] < prepared["policy"]["invalid_output_retry_limit"]
            for sid in invalid
        ),
        "retry_exhausted": sum(
            attempted_retries[sid] >= prepared["policy"]["invalid_output_retry_limit"]
            for sid in invalid
        ),
        "usage": aggregate_usage(originals + retries),
        "session_usage": aggregate_usage(session_rows),
        "api_errors_recorded": len(api_errors),
        "unmetered_api_errors": len(api_errors),
        "cost_estimate_complete_for_received_responses": all(
            r["usage"]["usage_available"] for r in originals + retries
        ),
        "cost_is_billing_record": False,
        "evaluation_labels_read": False,
        "semantic_answers_modified": 0,
        "evaluation_denominator_policy": "all_1200_questions_retained",
        "checkpoint_path": str(directory / "direct_checkpoint.jsonl"),
        "parsed_predictions_path": str(directory / "parsed_predictions.jsonl"),
        "validation_results_path": str(directory / "validation_results.jsonl"),
        "interruption": interruption,
    }
    write_json(directory / "prediction_manifest.json", result)
    return result


def run_answers(
    cfg: dict[str, Any],
    *,
    limit: int | None = None,
    through: int | None = None,
    dry_run: bool = False,
    retry_invalid: bool = False,
    task_type: str | None = None,
) -> dict[str, Any]:
    if limit is not None and (limit < 1 or through is not None):
        raise ValueError("Use a positive --limit or --through, not both")
    prepared = _preflight(cfg)
    if task_type not in (None, "numeric", "event"):
        raise ValueError("Task selection must be numeric or event")
    task_prompts = [
        p
        for p in prepared["prompts"]
        if task_type is None or p["task_type"] == task_type
    ]
    if through is not None and not 1 <= through <= len(task_prompts):
        raise ValueError("--through must be within the selected task's prompt count")
    originals, retries = _load_attempts(prepared)
    active = _effective(prepared, originals, retries)
    retry_counts = Counter(r["sample_id"] for r in retries)
    selected = task_prompts[:through] if through is not None else task_prompts
    if retry_invalid:
        selected = [
            p
            for p in selected
            if p["sample_id"] in active
            and active[p["sample_id"]]["parse_status"] != "OK"
            and retry_counts[p["sample_id"]]
            < prepared["policy"]["invalid_output_retry_limit"]
        ]
    else:
        selected = [p for p in selected if p["sample_id"] not in active]
    if limit is not None:
        selected = selected[:limit]
    key = os.getenv(cfg["answer"]["api_key_env"], "").strip()
    if dry_run:
        return {
            "status": "DRY_RUN",
            "baseline": "M1QuadGraph",
            "prompts": len(prepared["prompts"]),
            "predictions": len(active),
            "selected_pending": len(selected),
            "retry_invalid": retry_invalid,
            "first_pending": _metadata(selected[0]) if selected else None,
            "model_id": cfg["answer"]["model_id"],
            "max_output_tokens": cfg["answer"]["max_output_tokens"],
            "api_key": "SET" if key else "MISSING",
            "api_calls": 0,
            "selected_task": task_type,
            "numeric_api_calls_planned": sum(
                p["task_type"] == "numeric" for p in selected
            ),
            "event_api_calls_planned": sum(p["task_type"] == "event" for p in selected),
            "run_signature": prepared["signature"],
        }
    if selected and not key:
        raise RuntimeError(
            f"API key missing. Set {cfg['answer']['api_key_env']} in this terminal, then rerun."
        )
    directory = prepared["root"] / "05_predictions"
    with _run_lock(directory):
        # Another process could have completed records between preflight and lock acquisition.
        now_originals, now_retries = _load_attempts(prepared)
        if now_originals != originals or now_retries != retries:
            raise RuntimeError(
                "Checkpoints changed during startup. Rerun to refresh the pending set."
            )
        write_json(
            prepared["root"] / "00_config/answer_freeze_manifest.json",
            {
                "baseline": "M1QuadGraph",
                "run_signature": prepared["signature"],
                "prompt_signature": prepared["prompt_signature"],
                "input_and_code_fingerprints": prepared["sources"],
                "policy": prepared["policy"],
                "model_configuration": cfg["answer"],
            },
        )
        if cfg.get("_config_path"):
            (prepared["root"] / "00_config/stage05_config.yaml").write_bytes(
                Path(cfg["_config_path"]).read_bytes()
            )
        from openai import OpenAI

        client = (
            OpenAI(
                api_key=key,
                max_retries=0,
                timeout=prepared["policy"]["request_timeout_seconds"],
            )
            if selected
            else None
        )
        session_rows, interruption = [], None
        in_flight_prompt = None
        prior_usage_rows = originals + retries
        try:
            for prompt in selected:
                sid = prompt["sample_id"]
                in_flight_prompt = prompt
                request_messages = prompt["messages"]
                if retry_invalid and prompt["task_type"] == "numeric":
                    previous = active[sid]
                    feedback = (
                        "The previous payload failed the declared deterministic checks. Correct only the payload; "
                        "do not use labels or change the question. Errors: "
                        + compact(previous["parse_errors"])
                        + "\nPrevious payload:\n"
                        + previous["response"]
                        + "\nUse the permitted reference ID and required unit. A numeric change_magnitude must be "
                        "strictly positive; do not return answer or signed_delta. Event target support/counter IDs "
                        "must be eligible for the named object. Return only the required JSON schema."
                    )
                    request_messages = [
                        *prompt["messages"],
                        {"role": "user", "content": feedback},
                    ]
                try:
                    response = client.responses.create(
                        model=cfg["answer"]["model_id"],
                        input=request_messages,
                        temperature=cfg["answer"]["temperature"],
                        max_output_tokens=cfg["answer"]["max_output_tokens"],
                        store=False,
                        tools=[],
                        text=prompt["response_text_config"],
                    )
                except Exception as exc:
                    message = str(exc).replace(key, "[REDACTED]") if key else str(exc)
                    _append_durable(
                        directory / "api_errors.jsonl",
                        {
                            **_metadata(prompt),
                            "run_signature": prepared["signature"],
                            "error_type": type(exc).__name__,
                            "message": message,
                            "request_id": getattr(exc, "request_id", None),
                            "usage_known": False,
                            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                        },
                    )
                    interruption = f"{type(exc).__name__}: {message}"
                    break
                attempt_index = retry_counts[sid] + 1 if retry_invalid else 0
                row = _response_record(
                    response, prompt, prepared, cfg, attempt_index, request_messages
                )
                ledger = directory / (
                    "retry_attempts.jsonl"
                    if retry_invalid
                    else "direct_checkpoint.jsonl"
                )
                _append_durable(ledger, row)
                session_rows.append(row)
                in_flight_prompt = None
                usage = row["usage"]
                cumulative = aggregate_usage(prior_usage_rows + session_rows)
                position = next(
                    i for i, p in enumerate(task_prompts, 1) if p["sample_id"] == sid
                )
                status = (
                    row["parse_status"]
                    if row["parse_status"] != "OK"
                    else row["validation"]["status"]
                )
                if row["parse_status"] == "OK" and row["parsed"]["answer"] is None:
                    status += "_ABSTAIN"
                print(
                    f"[{position}/{len(task_prompts)}] {prompt['company']} {prompt['source_quarter']} {prompt['question_id']} {status}",
                    flush=True,
                )
                print(
                    f"    used tokens: input={usage['input_tokens']:,}, cached={usage['cached_input_tokens']:,}, output={usage['output_tokens']:,}, total={usage['total_tokens']:,}; estimated cost=${usage['estimated_cost_usd']:.6f}",
                    flush=True,
                )
                print(
                    f"    cumulative: total={cumulative['total_tokens']:,}; estimated cost=${cumulative['estimated_cost_usd']:.6f}",
                    flush=True,
                )
                if row["validation"]["flags"]:
                    print(
                        "    consistency flags: "
                        + ", ".join(row["validation"]["flags"]),
                        flush=True,
                    )
        except KeyboardInterrupt:
            interruption = "Stopped by user; completed checkpoint records are retained"
            if in_flight_prompt is not None:
                _append_durable(
                    directory / "api_errors.jsonl",
                    {
                        **_metadata(in_flight_prompt),
                        "run_signature": prepared["signature"],
                        "error_type": "USER_INTERRUPTED_REQUEST",
                        "usage_known": False,
                        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                    },
                )
        finally:
            try:
                if client is not None:
                    client.close()
            finally:
                result = _materialize(
                    prepared, cfg, len(session_rows), session_rows, interruption
                )
    return result
