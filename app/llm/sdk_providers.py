"""OpenAI, Anthropic and Google SDK calls. Each function is bound directly as a provider method."""
from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from app.llm.structured_response import (
    LLMUsage, StructuredLLMResult, _combine_usage, _strict_schema, _extract_json_object,
)

try:  # Imported only when the Google provider is selected.
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover - dependency checked at runtime
    genai = None
    genai_types = None


# Send a structured OpenAI request and preserve its retry policy.
def _call_openai(
    self,
    *,
    instructions: str,
    payload: dict[str, Any],
    response_model: type[BaseModel],
    schema_name: str,
    max_output_tokens: int,
) -> StructuredLLMResult:
    if self._openai_client is None:
        raise RuntimeError("OpenAI client is not initialized.")

    schema = _strict_schema(response_model.model_json_schema())
    request_kwargs = {
        "model": self.model,
        "instructions": instructions,
        "input": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        "text": {
            "format": {
                "type": "json_schema",
                "name": schema_name,
                "schema": schema,
                "strict": True,
            },
        },
        "store": False,
    }

    # Read token usage from the provider response.
    def usage_from(value: Any) -> LLMUsage:
        usage_obj = getattr(value, "usage", None)
        return LLMUsage(
            input_tokens=int(getattr(usage_obj, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage_obj, "output_tokens", 0) or 0),
        )

    # Read the provider reason for an incomplete response.
    def incomplete_reason(value: Any) -> str:
        details = getattr(value, "incomplete_details", None)
        return str(getattr(details, "reason", "") or "")

    response = self._openai_client.responses.create(
        **request_kwargs,
        max_output_tokens=max_output_tokens,
    )
    total_usage = usage_from(response)
    raw_text = str(getattr(response, "output_text", "") or "").strip()
    status = str(getattr(response, "status", "") or "")
    reason = incomplete_reason(response)

    # Exactly one provider-neutral output-budget recovery attempt.
    if not raw_text or (status == "incomplete" and reason == "max_output_tokens"):
        retry_limit = max(max_output_tokens * 2, 3000)
        retry_response = self._openai_client.responses.create(
            **request_kwargs,
            max_output_tokens=retry_limit,
        )
        total_usage = _combine_usage(total_usage, usage_from(retry_response))
        response = retry_response
        raw_text = str(getattr(response, "output_text", "") or "").strip()
        status = str(getattr(response, "status", "") or "")
        reason = incomplete_reason(response)

    if not raw_text:
        raise RuntimeError(
            "OpenAI returned empty structured output after the fixed "
            f"recovery policy. status={status!r} reason={reason!r}"
        )
    if status == "incomplete" and reason == "max_output_tokens":
        raise RuntimeError(
            "OpenAI structured output remained incomplete after the fixed "
            "one-retry output-budget policy. "
            f"raw_text_preview={raw_text[:1200]!r}"
        )

    try:
        validated = response_model.model_validate_json(raw_text)
    except Exception as exc:
        raise RuntimeError(
            "OpenAI structured-output validation failed. "
            f"schema_name={schema_name!r} raw_text_preview={raw_text[:1200]!r} "
            f"validation_error={type(exc).__name__}: {exc}"
        ) from exc

    return StructuredLLMResult(
        data=validated.model_dump(mode="json"),
        usage=total_usage,
        provider=self.provider,
        model=self.model,
        raw_text=raw_text,
    )


# Send a structured Anthropic request and validate the response.
def _call_anthropic(
    self,
    *,
    instructions: str,
    payload: dict[str, Any],
    response_model: type[BaseModel],
    schema_name: str,
    max_output_tokens: int,
) -> StructuredLLMResult:
    if self._anthropic_client is None:
        raise RuntimeError("Anthropic client is not initialized.")

    parse_method = getattr(self._anthropic_client.messages, "parse", None)
    if parse_method is None:
        raise RuntimeError(
            "The installed Anthropic SDK does not expose messages.parse(); "
            "upgrade the anthropic package before using this provider."
        )

    user_content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    # Send one request with the current retry settings.
    def call_once(token_limit: int) -> Any:
        return parse_method(
            model=self.model,
            max_tokens=token_limit,
            system=instructions,
            messages=[{"role": "user", "content": user_content}],
            output_format=response_model,
        )

    # Read token usage from the provider response.
    def usage_from(value: Any) -> LLMUsage:
        usage_obj = getattr(value, "usage", None)
        return LLMUsage(
            input_tokens=int(getattr(usage_obj, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage_obj, "output_tokens", 0) or 0),
        )

    # Extract response text from the provider payload.
    def text_from(value: Any) -> str:
        parts: list[str] = []
        for block in getattr(value, "content", []) or []:
            if getattr(block, "type", None) == "text":
                text = getattr(block, "text", None)
                if text:
                    parts.append(str(text))
        return "".join(parts).strip()

    response = call_once(max_output_tokens)
    total_usage = usage_from(response)
    raw_text = text_from(response)
    stop_reason = str(getattr(response, "stop_reason", "") or "")

    if not raw_text or stop_reason == "max_tokens":
        retry_limit = max(max_output_tokens * 2, 3000)
        retry_response = call_once(retry_limit)
        total_usage = _combine_usage(total_usage, usage_from(retry_response))
        response = retry_response
        raw_text = text_from(response)
        stop_reason = str(getattr(response, "stop_reason", "") or "")

    if not raw_text:
        raise RuntimeError(
            "Anthropic returned empty structured output after the fixed "
            f"recovery policy. stop_reason={stop_reason!r}"
        )
    if stop_reason == "max_tokens":
        raise RuntimeError(
            "Anthropic structured output remained incomplete after the fixed "
            "one-retry output-budget policy. "
            f"raw_text_preview={raw_text[:1200]!r}"
        )

    parsed_output = getattr(response, "parsed_output", None)
    try:
        if isinstance(parsed_output, response_model):
            validated = parsed_output
        elif parsed_output is not None:
            validated = response_model.model_validate(parsed_output)
        else:
            validated = response_model.model_validate_json(raw_text)
    except Exception as exc:
        raise RuntimeError(
            "Anthropic structured-output validation failed. "
            f"schema_name={schema_name!r} raw_text_preview={raw_text[:1200]!r} "
            f"validation_error={type(exc).__name__}: {exc}"
        ) from exc

    return StructuredLLMResult(
        data=validated.model_dump(mode="json"),
        usage=total_usage,
        provider=self.provider,
        model=self.model,
        raw_text=raw_text,
    )


# Send a structured Gemini request and validate the response.
def _call_google(
    self,
    *,
    instructions: str,
    payload: dict[str, Any],
    response_model: type[BaseModel],
    schema_name: str,
    max_output_tokens: int,
) -> StructuredLLMResult:
    if self._google_client is None or genai_types is None:
        raise RuntimeError("Google GenAI client is not initialized.")

    user_content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    # Send one request with the current retry settings.
    def call_once(token_limit: int) -> Any:
        return self._google_client.models.generate_content(
            model=self.model,
            contents=user_content,
            config=genai_types.GenerateContentConfig(
                system_instruction=instructions,
                response_mime_type="application/json",
                # Pydantic emits standard JSON Schema (including
                # additionalProperties=False for extra="forbid").
                # Gemini's response_schema field is an OpenAPI-style
                # subset and rejects that keyword. response_json_schema
                # is the official JSON-Schema path and accepts the
                # Pydantic schema used by the shared pipeline contract.
                response_json_schema=response_model.model_json_schema(),
                max_output_tokens=token_limit,
            ),
        )

    # Read token usage from the provider response.
    def usage_from(value: Any) -> LLMUsage:
        usage_obj = getattr(value, "usage_metadata", None)
        return LLMUsage(
            input_tokens=int(getattr(usage_obj, "prompt_token_count", 0) or 0),
            # Gemini reports visible candidate tokens and internal
            # thinking tokens separately.  Count both as output usage so
            # the provider-neutral total reflects billed generation work.
            output_tokens=(
                int(getattr(usage_obj, "candidates_token_count", 0) or 0)
                + int(getattr(usage_obj, "thoughts_token_count", 0) or 0)
            ),
        )

    # Extract response text from the provider payload.
    def text_from(value: Any) -> str:
        try:
            return str(getattr(value, "text", "") or "").strip()
        except Exception:
            return ""

    # Read the provider finish reason.
    def finish_reason(value: Any) -> str:
        candidates = getattr(value, "candidates", None) or []
        if not candidates:
            return ""
        reason = getattr(candidates[0], "finish_reason", None)
        name = getattr(reason, "name", None)
        if name:
            return str(name).upper()
        text = str(reason or "").upper()
        return text.rsplit(".", 1)[-1]

    response = call_once(max_output_tokens)
    total_usage = usage_from(response)
    raw_text = text_from(response)
    reason = finish_reason(response)

    # Exactly one retry only for an explicit token ceiling or an otherwise
    # empty normal completion. Safety/block reasons are never retried here.
    if reason == "MAX_TOKENS" or (not raw_text and reason in {"", "STOP"}):
        retry_limit = max(max_output_tokens * 2, 3000)
        retry_response = call_once(retry_limit)
        total_usage = _combine_usage(total_usage, usage_from(retry_response))
        response = retry_response
        raw_text = text_from(response)
        reason = finish_reason(response)

    if not raw_text:
        raise RuntimeError(
            "Gemini returned no structured text. "
            f"finish_reason={reason!r} schema_name={schema_name!r}"
        )
    if reason == "MAX_TOKENS":
        raise RuntimeError(
            "Gemini structured output remained incomplete after the fixed "
            "one-retry output-budget policy. "
            f"raw_text_preview={raw_text[:1200]!r}"
        )
    if reason not in {"", "STOP"}:
        raise RuntimeError(
            "Gemini stopped for a non-normal reason. "
            f"finish_reason={reason!r} raw_text_preview={raw_text[:1200]!r}"
        )

    try:
        validated = response_model.model_validate_json(raw_text)
    except Exception as exc:
        raise RuntimeError(
            "Gemini structured-output validation failed. "
            f"schema_name={schema_name!r} raw_text_preview={raw_text[:1200]!r} "
            f"validation_error={type(exc).__name__}: {exc}"
        ) from exc

    return StructuredLLMResult(
        data=validated.model_dump(mode="json"),
        usage=total_usage,
        provider=self.provider,
        model=self.model,
        raw_text=raw_text,
    )
