"""Settings, read from environment variables (and an optional .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date

from dotenv import load_dotenv

# Default base URLs for the OpenAI-compatible providers we support.
PROVIDER_BASE_URLS = {
    "ollama": "http://localhost:11434/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "openai": "https://api.openai.com/v1",
}
PROVIDER_KEY_VARS = {
    "ollama": None,
    "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
}


@dataclass
class Settings:
    policies_path: str = "./data/policies.md"
    manifest_path: str = "./data/manifest.json"
    db_path: str = "./data/shopsphere.db"
    app_today: date = date(2026, 7, 1)

    llm_provider: str = "ollama"
    llm_model: str = "qwen3.6:35b"
    llm_base_url: str = ""
    llm_api_key: str = ""
    # Optional separate model for routing / argument extraction (e.g. typesafe/jev-router).
    router_provider: str = ""
    router_model: str = ""
    llm_timeout_s: float = 25.0

    search_mode: str = "bm25"  # bm25 | hybrid
    embed_base_url: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"

    max_tool_calls: int = 6
    reply_budget_s: float = 28.0


def _base_url(provider: str) -> str:
    return os.getenv("LLM_BASE_URL") or PROVIDER_BASE_URLS.get(provider, "")


def api_key_for(provider: str) -> str:
    var = PROVIDER_KEY_VARS.get(provider)
    return (os.getenv(var) if var else "") or os.getenv("LLM_API_KEY", "")


def load_settings() -> Settings:
    load_dotenv(override=False)
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    return Settings(
        policies_path=os.getenv("POLICIES_PATH", "./data/policies.md"),
        manifest_path=os.getenv("MANIFEST_PATH", "./data/manifest.json"),
        db_path=os.getenv("DB_PATH", "./data/shopsphere.db"),
        app_today=date.fromisoformat(os.getenv("APP_TODAY", "2026-07-01").strip()),
        llm_provider=provider,
        llm_model=os.getenv("LLM_MODEL", "qwen3.6:35b"),
        llm_base_url=_base_url(provider),
        llm_api_key=api_key_for(provider),
        router_provider=os.getenv("ROUTER_PROVIDER", "").strip().lower(),
        router_model=os.getenv("ROUTER_MODEL", "").strip(),
        llm_timeout_s=float(os.getenv("LLM_TIMEOUT_S", "25")),
        search_mode=os.getenv("SEARCH_MODE", "bm25").strip().lower(),
        embed_base_url=os.getenv("EMBED_BASE_URL", "http://localhost:11434"),
        embed_model=os.getenv("EMBED_MODEL", "nomic-embed-text"),
        max_tool_calls=int(os.getenv("MAX_TOOL_CALLS", "6")),
    )
