"""One small client for any OpenAI-compatible chat API (Ollama, OpenRouter, OpenAI).

The model must answer with JSON that matches a Pydantic model. We send the JSON schema as
`response_format` (structured outputs), then validate with Pydantic anyway, and retry once
with the validation error if the JSON is wrong.
"""
from __future__ import annotations

import json
import re
import time
from typing import Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    pass


class LLMClient:
    def __init__(self, provider: str, model: str, base_url: str, api_key: str = "", timeout_s: float = 25.0):
        self.provider = provider
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.stats = {"calls": 0, "format_errors": 0, "seconds": 0.0, "served_models": {}, "cost_usd": 0.0, "tokens": 0}

    def _post(self, messages: list[dict], schema: dict | None, name: str, timeout: float, mode: str = "schema") -> str:
        """mode: "schema" (structured outputs), "json" (plain JSON mode) or "free" (no response_format;
        the prompt asks for JSON and Pydantic checks it)."""
        body = {"model": self.model, "messages": messages, "temperature": 0, "seed": 0}
        if mode == "schema":
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": name, "schema": schema, "strict": False}}
        elif mode == "json":
            body["response_format"] = {"type": "json_object"}
        if self.provider == "ollama":
            # Turn off "thinking" for qwen3-style models (faster, same JSON). gpt-oss cannot switch it off,
            # only lower it, so it gets "low".
            body["reasoning_effort"] = "low" if self.model.startswith("gpt-oss") else "none"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        t0 = time.monotonic()
        try:
            r = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=timeout)
            r.raise_for_status()
            data = r.json()
        except (httpx.HTTPError, ValueError) as e:
            raise LLMError(f"LLM request failed: {e}") from e
        finally:
            self.stats["calls"] += 1
            self.stats["seconds"] += time.monotonic() - t0
        usage = data.get("usage") or {}
        self.stats["tokens"] += usage.get("total_tokens") or 0
        self.stats["cost_usd"] += usage.get("cost") or 0.0  # OpenRouter reports cost; Ollama doesn't
        # Routers such as typesafe/jev-router forward to another model; record which one answered.
        served = data.get("model") or self.model
        self.stats["served_models"][served] = self.stats["served_models"].get(served, 0) + 1
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"Unexpected LLM response: {str(data)[:300]}") from e

    def complete_json(self, messages: list[dict], out: Type[T], timeout: float | None = None) -> T:
        timeout = min(timeout or self.timeout_s, self.timeout_s)
        schema = out.model_json_schema()
        msgs = list(messages)
        for attempt in range(2):
            try:
                raw = self._post(msgs, schema, out.__name__, timeout)
            except LLMError:
                raw = ""  # e.g. a 500 from the JSON-schema grammar: try plain JSON mode below
            if not raw.strip():
                # Ollama sometimes returns an empty message for json_schema + thinking off;
                # plain JSON mode works there, and Pydantic still checks the shape.
                self.stats["format_errors"] += 1
                msgs_obj = msgs + [{"role": "system", "content": "Answer with one JSON object matching this schema: "
                                    + json.dumps(schema)}]
                for mode in ("json", "free"):
                    # Ollama's grammar engine can fail for some models ("empty grammar stack" -> empty reply);
                    # then drop the grammar altogether. Pydantic still validates the result.
                    try:
                        raw = self._post(msgs_obj, schema, out.__name__, timeout, mode=mode)
                    except LLMError:
                        raw = ""
                    if raw.strip():
                        break
            try:
                return out.model_validate(json.loads(_clean(raw)))
            except (ValidationError, ValueError) as e:
                self.stats["format_errors"] += 1
                if attempt == 1:
                    raise LLMError(f"Invalid JSON from model: {e}") from e
                msgs = msgs + [
                    {"role": "assistant", "content": raw[:2000]},
                    {"role": "user", "content": f"That was not valid JSON for the schema ({str(e)[:300]}). "
                                                f"Reply again with only the JSON object."},
                ]
        raise LLMError("unreachable")


def _clean(raw: str) -> str:
    """Remove <think> blocks and ``` fences that some models add around JSON."""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.S)
    if m:
        raw = m.group(1)
    start, end = raw.find("{"), raw.rfind("}")
    return raw[start:end + 1] if start != -1 and end != -1 else raw


class ScriptedLLM:
    """Test double: returns pre-written steps in order. Used by pytest, never in production."""

    def __init__(self, steps: list[dict]):
        self.steps = list(steps)
        self.stats = {"calls": 0, "format_errors": 0, "seconds": 0.0}
        self.model = "scripted"

    def complete_json(self, messages, out, timeout=None):
        self.stats["calls"] += 1
        if not self.steps:
            raise LLMError("script exhausted")
        return out.model_validate(self.steps.pop(0))
