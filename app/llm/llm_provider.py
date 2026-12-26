from __future__ import annotations

import requests
from anthropic import Anthropic
from openai import OpenAI
from pydantic import BaseModel
from typing import Any

from app.llm.structured_response import (
    LLMUsage, StructuredLLMResult, _strip_json_fences, _extract_json_object,
    _strict_schema, _combine_usage,
)
from app.llm.sdk_providers import genai, genai_types


class StructuredLLMProvider:
    """Unified structured-output adapter for every evaluated LLM provider.

    Supported providers:
      - openai   -> GPT models
      - anthropic -> Claude models (kept for compatibility; not required now)
      - google   -> Gemini models through the official google-genai SDK
      - opencode -> hosted Qwen models through OpenCode Go /v1/messages
      - cohere   -> hosted Aya models through Cohere Chat API V2
      - ollama   -> local models through Ollama's native REST API

    Planner, route verifier, reranker, generator, and citation retry depend only
    on ``generate_structured``. Provider-specific details remain isolated here.
    """

    # Validate provider settings and initialize the selected client.
    def __init__(
        self,
        *,
        provider: str,
        model: str,
        openai_api_key: str | None = None,
        anthropic_api_key: str | None = None,
        google_api_key: str | None = None,
        opencode_api_key: str | None = None,
        cohere_api_key: str | None = None,
        openai_timeout_seconds: float = 120.0,
        anthropic_timeout_seconds: float = 120.0,
        google_timeout_seconds: float = 120.0,
        opencode_base_url: str = "https://opencode.ai/zen/go",
        opencode_timeout_seconds: float = 120.0,
        cohere_base_url: str = "https://api.cohere.com",
        cohere_timeout_seconds: float = 120.0,
        openai_max_retries: int = 3,
        anthropic_max_retries: int = 3,
        ollama_base_url: str = "http://host.docker.internal:11434",
        ollama_timeout_seconds: float = 600.0,
        ollama_num_ctx: int = 8192,
    ) -> None:
        provider = provider.strip().lower()
        allowed = {
            "openai",
            "anthropic",
            "google",
            "opencode",
            "cohere",
            "ollama",
        }
        if provider not in allowed:
            raise ValueError(
                "pipeline_llm_provider must be one of: "
                + ", ".join(sorted(allowed))
            )
        if not model.strip():
            raise ValueError("pipeline_llm_model must not be empty.")

        self.provider = provider
        self.model = model.strip()
        self.opencode_api_key = (opencode_api_key or "").strip()
        self.opencode_base_url = opencode_base_url.rstrip("/")
        self.opencode_timeout_seconds = float(opencode_timeout_seconds)

        self.cohere_api_key = (cohere_api_key or "").strip()
        self.cohere_base_url = cohere_base_url.rstrip("/")
        self.cohere_timeout_seconds = float(cohere_timeout_seconds)

        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.ollama_timeout_seconds = float(ollama_timeout_seconds)
        self.ollama_num_ctx = int(ollama_num_ctx)

        self._openai_client: OpenAI | None = None
        self._anthropic_client: Anthropic | None = None
        self._google_client: Any | None = None
        self._opencode_session: requests.Session | None = None
        self._cohere_session: requests.Session | None = None
        self._ollama_session: requests.Session | None = None

        if provider == "openai":
            if not openai_api_key:
                raise ValueError(
                    "OPENAI_API_KEY is required when "
                    "PIPELINE_LLM_PROVIDER=openai."
                )
            self._openai_client = OpenAI(
                api_key=openai_api_key,
                timeout=openai_timeout_seconds,
                max_retries=openai_max_retries,
            )

        elif provider == "anthropic":
            if not anthropic_api_key:
                raise ValueError(
                    "ANTHROPIC_API_KEY is required when "
                    "PIPELINE_LLM_PROVIDER=anthropic."
                )
            self._anthropic_client = Anthropic(
                api_key=anthropic_api_key,
                timeout=anthropic_timeout_seconds,
                max_retries=anthropic_max_retries,
            )

        elif provider == "google":
            if not google_api_key:
                raise ValueError(
                    "GOOGLE_API_KEY is required when "
                    "PIPELINE_LLM_PROVIDER=google."
                )
            if genai is None or genai_types is None:
                raise RuntimeError(
                    "The 'google-genai' package is required when "
                    "PIPELINE_LLM_PROVIDER=google."
                )
            # google-genai HttpOptions timeout is expressed in milliseconds.
            self._google_client = genai.Client(
                api_key=google_api_key,
                http_options=genai_types.HttpOptions(
                    timeout=int(float(google_timeout_seconds) * 1000),
                ),
            )

        elif provider == "opencode":
            if not self.opencode_api_key:
                raise ValueError(
                    "OPENCODE_API_KEY is required when "
                    "PIPELINE_LLM_PROVIDER=opencode."
                )
            self._opencode_session = requests.Session()

        elif provider == "cohere":
            if not self.cohere_api_key:
                raise ValueError(
                    "COHERE_API_KEY is required when "
                    "PIPELINE_LLM_PROVIDER=cohere."
                )
            self._cohere_session = requests.Session()

        else:  # ollama
            self._ollama_session = requests.Session()

    # Dispatch a structured request to the selected provider.
    def generate_structured(
        self,
        *,
        instructions: str,
        payload: dict[str, Any],
        response_model: type[BaseModel],
        schema_name: str,
        max_output_tokens: int,
    ) -> StructuredLLMResult:
        if max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be greater than zero.")

        if self.provider == "openai":
            return self._call_openai(
                instructions=instructions,
                payload=payload,
                response_model=response_model,
                schema_name=schema_name,
                max_output_tokens=max_output_tokens,
            )
        if self.provider == "anthropic":
            return self._call_anthropic(
                instructions=instructions,
                payload=payload,
                response_model=response_model,
                schema_name=schema_name,
                max_output_tokens=max_output_tokens,
            )
        if self.provider == "google":
            return self._call_google(
                instructions=instructions,
                payload=payload,
                response_model=response_model,
                schema_name=schema_name,
                max_output_tokens=max_output_tokens,
            )
        if self.provider == "opencode":
            return self._call_opencode(
                instructions=instructions,
                payload=payload,
                response_model=response_model,
                schema_name=schema_name,
                max_output_tokens=max_output_tokens,
            )
        if self.provider == "cohere":
            return self._call_cohere(
                instructions=instructions,
                payload=payload,
                response_model=response_model,
                schema_name=schema_name,
                max_output_tokens=max_output_tokens,
            )
        return self._call_ollama(
            instructions=instructions,
            payload=payload,
            response_model=response_model,
            schema_name=schema_name,
            max_output_tokens=max_output_tokens,
        )

    def close(self):
        for client in (self._openai_client,self._anthropic_client,self._google_client,self._opencode_session,self._cohere_session,self._ollama_session):
            if client is not None and hasattr(client,"close"):client.close()

    # Bind the provider implementations directly, without a forwarding wrapper.
    from app.llm.sdk_providers import _call_openai, _call_anthropic, _call_google
    from app.llm.http_providers import _call_opencode, _call_cohere, _call_ollama


# Create the shared adapter using application settings.
def build_pipeline_llm(settings: Any) -> StructuredLLMProvider:
    """Build the one shared adapter used by all LLM-dependent stages."""

    return StructuredLLMProvider(
        provider=settings.pipeline_llm_provider,
        model=settings.pipeline_llm_model,
        openai_api_key=settings.openai_api_key,
        anthropic_api_key=getattr(settings, "anthropic_api_key", ""),
        google_api_key=getattr(settings, "google_api_key", ""),
        opencode_api_key=getattr(settings, "opencode_api_key", ""),
        cohere_api_key=getattr(settings, "cohere_api_key", ""),
        openai_timeout_seconds=settings.openai_timeout_seconds,
        anthropic_timeout_seconds=getattr(settings, "anthropic_timeout_seconds", 120.0),
        google_timeout_seconds=getattr(settings, "google_timeout_seconds", 120.0),
        opencode_base_url=getattr(settings, "opencode_base_url", "https://opencode.ai/zen/go"),
        opencode_timeout_seconds=getattr(settings, "opencode_timeout_seconds", 120.0),
        cohere_base_url=getattr(settings, "cohere_base_url", "https://api.cohere.com"),
        cohere_timeout_seconds=getattr(settings, "cohere_timeout_seconds", 120.0),
        openai_max_retries=settings.openai_max_retries,
        anthropic_max_retries=getattr(settings, "anthropic_max_retries", 3),
        ollama_base_url=getattr(
            settings,
            "ollama_base_url",
            "http://host.docker.internal:11434",
        ),
        ollama_timeout_seconds=getattr(settings, "ollama_timeout_seconds", 600.0),
        ollama_num_ctx=getattr(settings, "ollama_num_ctx", 8192),
    )
