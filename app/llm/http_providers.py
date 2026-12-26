"""OpenCode, Cohere and Ollama HTTP calls. Each function is bound directly as a provider method."""
from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel

from app.llm.structured_response import (
    LLMUsage, StructuredLLMResult, _combine_usage, _strict_schema, _extract_json_object,
)

# Send a structured OpenCode Messages request.
def _call_opencode(
    self,
    *,
    instructions: str,
    payload: dict[str, Any],
    response_model: type[BaseModel],
    schema_name: str,
    max_output_tokens: int,
) -> StructuredLLMResult:
    if self._opencode_session is None:
        raise RuntimeError("OpenCode session is not initialized.")

    schema = _strict_schema(response_model.model_json_schema())
    user_content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    schema_text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))

    # OpenCode documents qwen3.7-plus on its Anthropic-compatible /v1/messages
    # endpoint. Unlike OpenAI/Gemini, the gateway does not document a native
    # JSON-Schema response parameter for this model, so the exact same schema
    # contract is supplied in the system instruction and then enforced again
    # with Pydantic in Python. No semantic repair retry is allowed.
    structured_instructions = (
        instructions
        + "\n\nSTRUCTURED OUTPUT CONTRACT\n"
        + f"Return exactly one JSON object matching schema {schema_name!r}. "
          "Return JSON only: no Markdown fences, commentary, or extra keys.\n"
        + "JSON Schema:\n"
        + schema_text
    )

    url = f"{self.opencode_base_url}/v1/messages"
    headers = {
        # OpenCode Go exposes qwen3.7-plus through its Anthropic-compatible
        # /v1/messages endpoint. Anthropic Messages authentication uses
        # x-api-key rather than the OpenAI-compatible Bearer header.
        "x-api-key": self.opencode_api_key,
        "Content-Type": "application/json",
        "anthropic-version": "2023-06-01",
    }

    # Send one request with the current retry settings.
    def call_once(token_limit: int) -> dict[str, Any]:
        body = {
            "model": self.model,
            "max_tokens": token_limit,
            "system": structured_instructions,
            "messages": [
                {"role": "user", "content": user_content},
            ],
        }
        response = self._opencode_session.post(
            url,
            headers=headers,
            json=body,
            timeout=self.opencode_timeout_seconds,
        )
        if response.status_code >= 400:
            preview = response.text[:1600]
            raise RuntimeError(
                "OpenCode request failed. "
                f"status={response.status_code} body_preview={preview!r}"
            )
        value = response.json()
        if not isinstance(value, dict):
            raise RuntimeError("OpenCode returned a non-object JSON response.")
        return value

    # Read token usage from the provider response.
    def usage_from(value: dict[str, Any]) -> LLMUsage:
        usage = value.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        return LLMUsage(
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
        )

    # Extract response text from the provider payload.
    def text_from(value: dict[str, Any]) -> str:
        parts: list[str] = []
        content = value.get("content")
        if not isinstance(content, list):
            return ""
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and block.get("text"):
                parts.append(str(block["text"]))
        return "".join(parts).strip()

    response = call_once(max_output_tokens)
    total_usage = usage_from(response)
    raw_text = text_from(response)
    stop_reason = str(response.get("stop_reason") or "").lower()

    # Same fixed reliability policy used by the other providers: exactly
    # one retry for an output-token ceiling or an empty normal completion.
    budget_limited = stop_reason in {
        "max_tokens", "length", "max_output_tokens"
    }
    if budget_limited or (not raw_text and stop_reason in {"", "end_turn", "stop"}):
        retry_limit = max(max_output_tokens * 2, 3000)
        retry_response = call_once(retry_limit)
        total_usage = _combine_usage(total_usage, usage_from(retry_response))
        response = retry_response
        raw_text = text_from(response)
        stop_reason = str(response.get("stop_reason") or "").lower()
        budget_limited = stop_reason in {
            "max_tokens", "length", "max_output_tokens"
        }

    if not raw_text:
        raise RuntimeError(
            "OpenCode returned empty structured output after the fixed "
            f"recovery policy. stop_reason={stop_reason!r}"
        )
    if budget_limited:
        raise RuntimeError(
            "OpenCode structured output remained incomplete after the fixed "
            "one-retry output-budget policy. "
            f"raw_text_preview={raw_text[:1200]!r}"
        )

    try:
        json_text = _extract_json_object(raw_text)
        validated = response_model.model_validate_json(json_text)
    except Exception as exc:
        raise RuntimeError(
            "OpenCode structured-output validation failed. "
            f"schema_name={schema_name!r} stop_reason={stop_reason!r} "
            f"raw_text_preview={raw_text[:1200]!r} "
            f"validation_error={type(exc).__name__}: {exc}"
        ) from exc

    return StructuredLLMResult(
        data=validated.model_dump(mode="json"),
        usage=total_usage,
        provider=self.provider,
        model=self.model,
        raw_text=raw_text,
    )


# Send a structured Cohere Chat request.
def _call_cohere(
    self,
    *,
    instructions: str,
    payload: dict[str, Any],
    response_model: type[BaseModel],
    schema_name: str,
    max_output_tokens: int,
) -> StructuredLLMResult:
    if self._cohere_session is None:
        raise RuntimeError("Cohere session is not initialized.")

    schema = _strict_schema(response_model.model_json_schema())
    user_content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    schema_text = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))

    # Aya Expanse is not documented by Cohere as supporting guaranteed
    # native JSON-Schema structured outputs. Keep the same logical output
    # contract by placing the schema in the system instruction, then
    # enforce it locally with the same Pydantic response model.
    #
    # There is no semantic repair retry. The only retry allowed below is
    # the frozen provider-neutral recovery for an output-token ceiling or
    # an empty otherwise-normal completion.
    structured_instructions = (
        instructions
        + "\n\nSTRUCTURED OUTPUT CONTRACT\n"
        + f"Return exactly one JSON object matching schema {schema_name!r}. "
          "Return JSON only: no Markdown fences, commentary, or extra keys.\n"
        + "JSON Schema:\n"
        + schema_text
    )

    url = f"{self.cohere_base_url}/v2/chat"
    headers = {
        "Authorization": f"Bearer {self.cohere_api_key}",
        "Content-Type": "application/json",
    }

    # Send one request with the current retry settings.
    def call_once(token_limit: int) -> dict[str, Any]:
        # Aya Expanse 32B exposes a 4K maximum output window.
        effective_limit = min(int(token_limit), 4000)

        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": structured_instructions,
                },
                {
                    "role": "user",
                    "content": user_content,
                },
            ],
            "max_tokens": effective_limit,
        }

        response = self._cohere_session.post(
            url,
            headers=headers,
            json=body,
            timeout=self.cohere_timeout_seconds,
        )

        if response.status_code >= 400:
            preview = response.text[:1600]
            raise RuntimeError(
                "Cohere request failed. "
                f"status={response.status_code} "
                f"body_preview={preview!r}"
            )

        value = response.json()

        if not isinstance(value, dict):
            raise RuntimeError("Cohere returned a non-object JSON response.")

        return value

    # Read token usage from the provider response.
    def usage_from(value: dict[str, Any]) -> LLMUsage:
        usage = value.get("usage")
        if not isinstance(usage, dict):
            usage = {}

        tokens = usage.get("tokens")
        if not isinstance(tokens, dict):
            tokens = usage.get("billed_units")
        if not isinstance(tokens, dict):
            tokens = {}

        return LLMUsage(
            input_tokens=int(tokens.get("input_tokens") or 0),
            output_tokens=int(tokens.get("output_tokens") or 0),
        )

    # Extract response text from the provider payload.
    def text_from(value: dict[str, Any]) -> str:
        message = value.get("message")
        if not isinstance(message, dict):
            return ""

        content = message.get("content")
        if not isinstance(content, list):
            return ""

        parts: list[str] = []

        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and block.get("text"):
                parts.append(str(block["text"]))

        return "".join(parts).strip()

    response = call_once(max_output_tokens)
    total_usage = usage_from(response)
    raw_text = text_from(response)
    finish_reason = str(
        response.get("finish_reason") or ""
    ).lower()

    if finish_reason in {"error", "timeout"}:
        raise RuntimeError(
            "Cohere generation failed. "
            f"finish_reason={finish_reason!r}"
        )

    budget_limited = finish_reason in {
        "max_tokens",
        "length",
        "max_output_tokens",
    }

    if budget_limited or (not raw_text and finish_reason in {"", "complete", "stop_sequence"}):
        retry_limit = min(max(max_output_tokens * 2, 3000), 4000)

        retry_response = call_once(retry_limit)

        total_usage = _combine_usage(total_usage, usage_from(retry_response))

        response = retry_response
        raw_text = text_from(response)
        finish_reason = str(
            response.get("finish_reason") or ""
        ).lower()

        if finish_reason in {"error", "timeout"}:
            raise RuntimeError(
                "Cohere generation failed during the fixed "
                "output-budget recovery attempt. "
                f"finish_reason={finish_reason!r}"
            )

        budget_limited = finish_reason in {
            "max_tokens",
            "length",
            "max_output_tokens",
        }

    if not raw_text:
        raise RuntimeError(
            "Cohere returned empty structured output after the "
            "fixed recovery policy. "
            f"finish_reason={finish_reason!r}"
        )

    if budget_limited:
        raise RuntimeError(
            "Cohere structured output remained incomplete after "
            "the fixed one-retry output-budget policy. "
            f"raw_text_preview={raw_text[:1200]!r}"
        )

    try:
        json_text = _extract_json_object(raw_text)

        # Aya may emit literal ASCII control characters such as
        # newlines inside JSON string values. Python's lenient JSON
        # decoder accepts those characters without changing their
        # semantic content. Pydantic still performs the same strict
        # schema/type validation on the resulting object.
        parsed_json = json.loads(json_text, strict=False)
        validated = response_model.model_validate(parsed_json)
    except Exception as exc:
        raise RuntimeError(
            "Cohere structured-output validation failed. "
            f"schema_name={schema_name!r} "
            f"finish_reason={finish_reason!r} "
            f"raw_text_preview={raw_text[:1200]!r} "
            f"validation_error={type(exc).__name__}: {exc}"
        ) from exc

    return StructuredLLMResult(
        data=validated.model_dump(mode="json"),
        usage=total_usage,
        provider=self.provider,
        model=self.model,
        raw_text=raw_text,
    )


# Send a structured request to the local Ollama API.
def _call_ollama(
    self,
    *,
    instructions: str,
    payload: dict[str, Any],
    response_model: type[BaseModel],
    schema_name: str,
    max_output_tokens: int,
) -> StructuredLLMResult:
    if self._ollama_session is None:
        raise RuntimeError("Ollama session is not initialized.")

    schema = _strict_schema(response_model.model_json_schema())
    user_content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    url = f"{self.ollama_base_url}/api/chat"

    # Send one request with the current retry settings.
    def call_once(token_limit: int) -> dict[str, Any]:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": user_content},
            ],
            "stream": False,
            "format": schema,
            # Disable separate thinking output so the fixed output budget is
            # reserved for the structured JSON contract on thinking models.
            "think": False,
            "options": {
                "num_ctx": self.ollama_num_ctx,
                "num_predict": token_limit,
            },
        }
        response = self._ollama_session.post(
            url,
            json=body,
            timeout=self.ollama_timeout_seconds,
        )
        response.raise_for_status()
        value = response.json()
        if not isinstance(value, dict):
            raise RuntimeError("Ollama returned a non-object JSON response.")
        return value

    # Read token usage from the provider response.
    def usage_from(value: dict[str, Any]) -> LLMUsage:
        return LLMUsage(
            input_tokens=int(value.get("prompt_eval_count") or 0),
            output_tokens=int(value.get("eval_count") or 0),
        )

    # Extract response text from the provider payload.
    def text_from(value: dict[str, Any]) -> str:
        message = value.get("message")
        if isinstance(message, dict):
            return str(message.get("content") or "").strip()
        return ""

    response = call_once(max_output_tokens)
    total_usage = usage_from(response)
    raw_text = text_from(response)
    done_reason = str(response.get("done_reason") or "").lower()

    # Ollama reports a length-limited generation through done_reason. Also
    # retry one empty normal completion. No other semantic retry is allowed.
    budget_limited = done_reason in {"length", "max_tokens", "max_output_tokens"}
    if budget_limited or (not raw_text and done_reason in {"", "stop"}):
        retry_limit = max(max_output_tokens * 2, 3000)
        retry_response = call_once(retry_limit)
        total_usage = _combine_usage(total_usage, usage_from(retry_response))
        response = retry_response
        raw_text = text_from(response)
        done_reason = str(response.get("done_reason") or "").lower()
        budget_limited = done_reason in {
            "length", "max_tokens", "max_output_tokens"
        }

    if not raw_text:
        raise RuntimeError(
            "Ollama returned empty structured output after the fixed "
            f"recovery policy. done_reason={done_reason!r}"
        )
    if budget_limited:
        raise RuntimeError(
            "Ollama structured output remained incomplete after the fixed "
            "one-retry output-budget policy. "
            f"raw_text_preview={raw_text[:1200]!r}"
        )

    try:
        json_text = _extract_json_object(raw_text)
        validated = response_model.model_validate_json(json_text)
    except Exception as exc:
        raise RuntimeError(
            "Ollama structured-output validation failed. "
            f"schema_name={schema_name!r} done_reason={done_reason!r} "
            f"raw_text_preview={raw_text[:1200]!r} "
            f"validation_error={type(exc).__name__}: {exc}"
        ) from exc

    return StructuredLLMResult(
        data=validated.model_dump(mode="json"),
        usage=total_usage,
        provider=self.provider,
        model=self.model,
        raw_text=raw_text,
    )
