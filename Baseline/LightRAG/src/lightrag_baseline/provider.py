from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

@dataclass
class ProviderState:
    model_id: str = "gpt-4o-mini-2024-07-18"
    embedding_model_id: str = "text-embedding-3-small"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    max_output_tokens: int = 4096
    phase: str = "unconfigured"
    company: str | None = None
    quarter: str | None = None
    usage_log_path: Path | None = None
    prices: dict[str, float] = field(
        default_factory=lambda: {
            "input": 0.15,
            "cached_input": 0.075,
            "output": 0.60,
            "embedding_input": 0.02,
        }
    )


_STATE = ProviderState()
_LOCK = threading.Lock()
_TOTALS = {
    "llm_calls": 0,
    "embedding_calls": 0,
    "llm_input_tokens": 0,
    "cached_input_tokens": 0,
    "llm_output_tokens": 0,
    "embedding_input_tokens": 0,
    "estimated_cost_usd": 0.0,
}


def configure_provider(
    cfg: dict[str, Any],
    *,
    phase: str,
    company: str | None = None,
    quarter: str | None = None,
    usage_log_path: str | Path | None = None,
    max_output_tokens: int | None = None,
) -> None:
    global _STATE
    llm = cfg["llm"]
    embedding = cfg["embedding"]
    llm_prices = llm["pricing_per_million_tokens"]
    embedding_prices = embedding["pricing_per_million_tokens"]
    _STATE = ProviderState(
        model_id=str(llm["model_id"]),
        embedding_model_id=str(embedding["model_id"]),
        api_key_env=str(llm["api_key_env"]),
        temperature=float(llm["temperature"]),
        max_output_tokens=int(
            max_output_tokens
            if max_output_tokens is not None
            else llm["indexing_max_output_tokens"]
        ),
        phase=phase,
        company=company,
        quarter=quarter,
        usage_log_path=Path(usage_log_path) if usage_log_path else None,
        prices={
            "input": float(llm_prices["input"]),
            "cached_input": float(llm_prices["cached_input"]),
            "output": float(llm_prices["output"]),
            "embedding_input": float(embedding_prices["input"]),
        },
    )


def reset_usage() -> None:
    with _LOCK:
        for key in _TOTALS:
            _TOTALS[key] = 0.0 if key == "estimated_cost_usd" else 0


def usage_snapshot() -> dict[str, Any]:
    with _LOCK:
        result = dict(_TOTALS)
    result["total_tokens"] = (
        result["llm_input_tokens"]
        + result["llm_output_tokens"]
        + result["embedding_input_tokens"]
    )
    result["estimated_cost_usd"] = round(float(result["estimated_cost_usd"]), 6)
    return result


def _api_key() -> str:
    value = os.getenv(_STATE.api_key_env, "").strip()
    if not value:
        raise RuntimeError(f"Missing API key environment variable: {_STATE.api_key_env}")
    return value


def _append_record(record: dict[str, Any]) -> None:
    path = _STATE.usage_log_path
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def _record_llm(response: Any, call_kind: str) -> dict[str, Any]:
    usage = response.usage
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    details = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = int(getattr(details, "cached_tokens", 0) or 0)
    uncached_tokens = max(0, prompt_tokens - cached_tokens)
    cost = (
        uncached_tokens * _STATE.prices["input"]
        + cached_tokens * _STATE.prices["cached_input"]
        + completion_tokens * _STATE.prices["output"]
    ) / 1_000_000
    record = {
        "phase": _STATE.phase,
        "call_kind": call_kind,
        "company": _STATE.company,
        "quarter": _STATE.quarter,
        "model_id": _STATE.model_id,
        "request_id": getattr(response, "_request_id", None),
        "input_tokens": prompt_tokens,
        "cached_input_tokens": cached_tokens,
        "output_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "estimated_cost_usd": round(cost, 8),
    }
    with _LOCK:
        _TOTALS["llm_calls"] += 1
        _TOTALS["llm_input_tokens"] += prompt_tokens
        _TOTALS["cached_input_tokens"] += cached_tokens
        _TOTALS["llm_output_tokens"] += completion_tokens
        _TOTALS["estimated_cost_usd"] += cost
        _append_record(record)
    return record


def _record_embedding(response: Any, texts: list[str]) -> dict[str, Any]:
    usage = response.usage
    input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    cost = input_tokens * _STATE.prices["embedding_input"] / 1_000_000
    record = {
        "phase": _STATE.phase,
        "call_kind": "embedding",
        "company": _STATE.company,
        "quarter": _STATE.quarter,
        "model_id": _STATE.embedding_model_id,
        "request_id": getattr(response, "_request_id", None),
        "items": len(texts),
        "input_tokens": input_tokens,
        "total_tokens": input_tokens,
        "estimated_cost_usd": round(cost, 8),
    }
    with _LOCK:
        _TOTALS["embedding_calls"] += 1
        _TOTALS["embedding_input_tokens"] += input_tokens
        _TOTALS["estimated_cost_usd"] += cost
        _append_record(record)
    return record


def _keyword_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "lightrag_keywords",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "high_level_keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "low_level_keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["high_level_keywords", "low_level_keywords"],
                "additionalProperties": False,
            },
        },
    }


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, APITimeoutError)),
    reraise=True,
)
async def gpt_4o_mini_complete(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list[dict[str, Any]] | None = None,
    keyword_extraction: bool = False,
    **kwargs: Any,
) -> str:
    kwargs.pop("hashing_kv", None)
    kwargs.pop("stream", None)
    explicit_max = kwargs.pop("max_tokens", None)
    kwargs.pop("max_completion_tokens", None)
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(history_messages or [])
    messages.append({"role": "user", "content": prompt})

    request: dict[str, Any] = {
        "model": _STATE.model_id,
        "messages": messages,
        "temperature": _STATE.temperature,
        "max_completion_tokens": int(explicit_max or _STATE.max_output_tokens),
        "store": False,
    }
    request.update(kwargs)
    if keyword_extraction:
        request["response_format"] = _keyword_response_format()

    async with AsyncOpenAI(api_key=_api_key()) as client:
        response = await client.chat.completions.create(**request)
    _record_llm(response, "keyword_extraction" if keyword_extraction else _STATE.phase)
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("OpenAI returned an empty completion")
    return content


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, APITimeoutError)),
    reraise=True,
)
async def openai_embedding(texts: list[str], **kwargs: Any) -> np.ndarray:
    del kwargs
    async with AsyncOpenAI(api_key=_api_key()) as client:
        response = await client.embeddings.create(
            model=_STATE.embedding_model_id,
            input=texts,
            encoding_format="float",
        )
    _record_embedding(response, texts)
    return np.asarray([item.embedding for item in response.data], dtype=np.float32)


# LightRAG reads these attributes when it initializes vector storage.  Keep
# them directly on the callable so provider.py does not need to import
# lightrag.utils while LightRAG is importing provider.py through lightrag.llm.
openai_embedding.embedding_dim = 1536
openai_embedding.max_token_size = 8192


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    retry=retry_if_exception_type((RateLimitError, APIConnectionError, APITimeoutError)),
    reraise=True,
)
async def answer_completion(
    messages: list[dict[str, Any]],
    *,
    schema_name: str,
    schema: dict[str, Any],
    max_output_tokens: int,
) -> tuple[str, dict[str, Any]]:
    async with AsyncOpenAI(api_key=_api_key()) as client:
        response = await client.chat.completions.create(
            model=_STATE.model_id,
            messages=messages,
            temperature=_STATE.temperature,
            max_completion_tokens=max_output_tokens,
            store=False,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            },
        )
    usage = _record_llm(response, "answer")
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("OpenAI returned an empty answer completion")
    return content, usage
