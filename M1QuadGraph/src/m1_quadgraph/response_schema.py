"""Strict output parsing and shared scalar checks for the current experiment."""

from __future__ import annotations
import json
import math
from typing import Any


def _number(value: Any) -> bool:
    try:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    except OverflowError:
        return False


def schema_errors(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate the deliberately small JSON Schema subset emitted by stage04."""
    allowed = {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "minimum",
        "maximum",
        "maxItems",
        "maxLength",
    }
    if set(schema) - allowed:
        raise ValueError(f"Unsupported schema keywords: {set(schema) - allowed}")
    types = schema.get("type", [])
    types = [types] if isinstance(types, str) else types
    matches = {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "number": _number(value),
        "boolean": isinstance(value, bool),
        "null": value is None,
    }
    if not any(matches.get(t, False) for t in types):
        return [f"{path}: expected {types}"]
    errors = []
    if "enum" in schema and not any(
        type(value) == type(x) and value == x for x in schema["enum"]
    ):
        errors.append(f"{path}: not in allowed enum")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        errors.extend(
            f"{path}.{key}: missing"
            for key in schema.get("required", [])
            if key not in value
        )
        if schema.get("additionalProperties") is False:
            errors.extend(
                f"{path}.{key}: extra property"
                for key in value
                if key not in properties
            )
        for key in value.keys() & properties.keys():
            errors.extend(schema_errors(value[key], properties[key], f"{path}.{key}"))
    elif isinstance(value, list):
        if len(value) > schema.get("maxItems", len(value)):
            errors.append(f"{path}: too many items")
        for i, child in enumerate(value):
            errors.extend(schema_errors(child, schema["items"], f"{path}[{i}]"))
    elif isinstance(value, str) and len(value) > schema.get("maxLength", len(value)):
        errors.append(f"{path}: string too long")
    elif _number(value):
        if value < schema.get("minimum", value) or value > schema.get("maximum", value):
            errors.append(f"{path}: outside allowed numeric range")
    return errors


def parse_prediction(
    text: str, schema: dict[str, Any]
) -> tuple[dict[str, Any] | None, str, list[str]]:
    def pairs(items):
        value = {}
        for key, child in items:
            if key in value:
                raise ValueError(f"Duplicate JSON key: {key}")
            value[key] = child
        return value

    def constant(value):
        raise ValueError(f"Non-finite JSON constant: {value}")

    try:
        result = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except (json.JSONDecodeError, ValueError) as exc:
        return None, "INVALID_JSON", [str(exc)]
    errors = schema_errors(result, schema)
    if errors:
        return None, "INVALID_SCHEMA", errors
    return result, "OK", []


def _close(a: Any, b: Any, policy: dict[str, Any]) -> bool:
    return (
        _number(a)
        and _number(b)
        and math.isclose(
            a,
            b,
            rel_tol=policy["arithmetic_relative_tolerance"],
            abs_tol=policy["arithmetic_absolute_tolerance"],
        )
    )


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
