"""Shared configuration for OpenAI-compatible LLM endpoints."""

import os


def get_llm_settings(default_model: str = "gpt-4o-mini") -> tuple[str, str | None, str]:
    base_url = os.getenv("LLM_BASE_URL")
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    model = os.getenv("LLM_MODEL", default_model)

    if base_url and not api_key:
        api_key = "ollama"

    if not api_key:
        raise RuntimeError(
            "Configure LLM_API_KEY or OPENAI_API_KEY, or set LLM_BASE_URL for a local endpoint."
        )

    return api_key, base_url, model


def create_llm_client():
    from openai import OpenAI

    api_key, base_url, _ = get_llm_settings()
    options = {"api_key": api_key}
    if base_url:
        options["base_url"] = base_url
    return OpenAI(**options)