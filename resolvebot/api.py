"""HTTP API: POST /chat. main.py creates the app; tests call create_app() with their own settings."""
from __future__ import annotations

import json

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from . import db
from .agent import Agent
from .config import PROVIDER_BASE_URLS, Settings, api_key_for, load_settings
from .llm import LLMClient
from .policy_search import PolicyIndex
from .sessions import SessionStore


def build_llms(s: Settings):
    main_llm = LLMClient(s.llm_provider, s.llm_model, s.llm_base_url, s.llm_api_key, s.llm_timeout_s)
    router = None
    if s.router_model:
        provider = s.router_provider or s.llm_provider
        base = PROVIDER_BASE_URLS.get(provider, s.llm_base_url)
        router = LLMClient(provider, s.router_model, base, api_key_for(provider), s.llm_timeout_s)
    return main_llm, router


def create_app(settings: Settings | None = None, llm=None, router_llm=None) -> FastAPI:
    s = settings or load_settings()
    index = PolicyIndex(s.policies_path, s.manifest_path, s.app_today, s.search_mode, s.embed_base_url, s.embed_model)
    if llm is None:
        llm, router_llm = build_llms(s)
    agent = Agent(s, index, llm, router_llm)
    store = SessionStore()
    app = FastAPI(title="ResolveBot")
    app.state.agent = agent
    app.state.sessions = store

    def error(status: int, detail: str) -> JSONResponse:
        return JSONResponse(status_code=status, content={"error": detail})

    @app.post("/chat")
    async def chat(request: Request):
        # 401: missing or unknown customer
        customer_id = (request.headers.get("X-Customer-Id") or "").strip()
        if not customer_id or not db.customer_exists(s.db_path, customer_id):
            return error(401, "Missing or unknown X-Customer-Id")

        # 400: body must be JSON with non-empty string session_id and message
        try:
            body = json.loads(await request.body())
        except (ValueError, UnicodeDecodeError):
            return error(400, "Body is not valid JSON")
        if not isinstance(body, dict):
            return error(400, "Body must be a JSON object")
        session_id, message = body.get("session_id"), body.get("message")
        if not isinstance(session_id, str) or not session_id.strip() or not isinstance(message, str) or not message.strip():
            return error(400, "session_id and message are required strings")

        # 403: the session belongs to another customer
        session = store.get_or_create(session_id, customer_id)
        if session is None:
            return error(403, "This session belongs to another customer")

        # The agent is synchronous (blocking HTTP calls); run it in a worker thread.
        def run():
            with session.lock:
                return agent.handle(session, message.strip())

        return JSONResponse(await run_in_threadpool(run))

    return app

