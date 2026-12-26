"""Shared structured responses, token usage, and JSON helpers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

@dataclass(slots=True)
class LLMUsage:
    """Provider-neutral token-usage container."""

    input_tokens: int = 0
    output_tokens: int = 0

    # Return the combined input and output token count.
    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    # Serialize the current record to a dictionary.
    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(slots=True)
class StructuredLLMResult:
    """Provider-neutral structured LLM response."""

    data: dict[str, Any]
    usage: LLMUsage
    provider: str
    model: str
    raw_text: str


# Remove optional Markdown fences around a JSON response.
def _strip_json_fences(text: str) -> str:
    value = text.strip()
    if value.startswith("```json"):
        value = value[len("```json") :].strip()
    elif value.startswith("```"):
        value = value[3:].strip()
    if value.endswith("```"):
        value = value[:-3].strip()
    return value


# Extract the JSON object from model output.
def _extract_json_object(text: str) -> str:
    value = _strip_json_fences(text)
    if value.startswith("{") and value.endswith("}"):
        return value
    start = value.find("{")
    end = value.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model response.")
    return value[start : end + 1]


# Normalize the JSON schema for strict structured output.
def _strict_schema(value: Any) -> Any:
    """Normalize a Pydantic schema into the strict shared output contract.

    Every object property is required and Pydantic ``default`` annotations are
    removed. OpenAI requires this form natively; Ollama accepts the same JSON
    Schema. Google receives the original Pydantic model but the returned payload
    is still validated against the same Pydantic contract in Python.
    """
    if isinstance(value, dict):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if key == "default":
                continue
            normalized[key] = _strict_schema(item)
        properties = normalized.get("properties")
        if isinstance(properties, dict):
            normalized["required"] = list(properties.keys())
        return normalized
    if isinstance(value, list):
        return [_strict_schema(item) for item in value]
    return value


# Add token usage across model calls.
def _combine_usage(first: LLMUsage, second: LLMUsage) -> LLMUsage:
    return LLMUsage(
        input_tokens=first.input_tokens + second.input_tokens,
        output_tokens=first.output_tokens + second.output_tokens,
    )
