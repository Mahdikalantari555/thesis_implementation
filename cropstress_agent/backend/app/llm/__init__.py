"""Provider-independent LLM abstraction.

Supports OpenAI-compatible chat completions (incl. OpenRouter) and Gemini
generative models. Used only for planning / tool selection / report
polish — never for computing scores, dates or spatial observations.
All calls are optional: with ``LLM_PROVIDER=none`` the agent runs fully
offline on the deterministic keyword planner.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

from ..config import Settings, load_settings
from ..logging_conf import get_logger

logger = get_logger("llm")

TIMEOUT = 45.0


class LLMError(Exception):
    pass


@dataclass
class LLMResponse:
    text: str
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    raw: Optional[Dict[str, Any]] = None
    provider: str = "none"
    model: str = ""
    api_calls: int = 1


class LLMClient:
    """Minimal chat-completion client over HTTP."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or load_settings()
        self.provider = (self.settings.llm_provider or "none").lower()
        self.model = self.settings.llm_model or ""
        self.api_key = self.settings.llm_api_key or ""
        self.base_url = (self.settings.llm_base_url or "").rstrip("/")

    # ------------------------------------------------------------------ #

    @property
    def configured(self) -> bool:
        if self.provider in ("none", "", "off", "disabled"):
            return False
        if self.provider == "gemini":
            return bool(self.api_key and self.model)
        # A local OpenAI-compatible endpoint needs a URL + model, not a key;
        # hosted providers always need a key.
        if self.provider == "openai_compatible":
            return bool(self.base_url and self.model)
        return bool(self.api_key and (self.model or self.base_url))

    def _endpoint(self) -> str:
        if self.provider in (
            "openai", "openrouter", "openai_compatible", "openai-compatible", "custom"
        ):
            base = self.base_url or (
                "https://openrouter.ai/api/v1"
                if self.provider == "openrouter"
                else "https://api.openai.com/v1"
            )
            return f"{base}/chat/completions"
        if self.provider == "gemini":
            base = self.base_url or "https://generativelanguage.googleapis.com/v1beta"
            return f"{base}/models/{self.model}:generateContent"
        raise LLMError(f"unsupported llm provider: {self.provider}")

    def _headers(self) -> Dict[str, str]:
        if self.provider == "gemini":
            return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        auth_provider = "openrouter" if self.provider == "openrouter" else "openai"
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Title": "CropStress Agent",
            "HTTP-Referer": "https://cropstress.local",
            **({"X-Provider": auth_provider} if auth_provider == "openrouter" else {}),
        }

    # ------------------------------------------------------------------ #

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.1,
        max_tokens: int = 1500,
    ) -> LLMResponse:
        """Single chat completion. ``tools`` = OpenAI function schemas."""
        if not self.configured:
            raise LLMError("LLM not configured")
        if self.provider == "gemini":
            return self._chat_gemini(messages, tools, temperature, max_tokens)
        return self._chat_openai(messages, tools, temperature, max_tokens)

    def _chat_openai(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        payload: Dict[str, Any] = {
            "model": self.model or "gpt-4o-mini",
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = [
                {"type": "function", "function": t} for t in tools
            ]
            payload["tool_choice"] = "auto"
        try:
            with httpx.Client(timeout=TIMEOUT) as client:
                r = client.post(self._endpoint(), headers=self._headers(), json=payload)
                r.raise_for_status()
                data = r.json()
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"HTTP {exc.response.status_code}: {exc.response.text[:300]}") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"connection error: {exc}") from exc

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        text = msg.get("content") or ""
        tool_calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_calls.append({"name": fn.get("name", ""), "arguments": args, "id": tc.get("id")})
        return LLMResponse(
            text=text or "",
            tool_calls=tool_calls,
            raw=data,
            provider=self.provider,
            model=payload["model"],
        )

    def _chat_gemini(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        # Map OpenAI-style messages to Gemini contents
        contents = []
        system_parts: List[str] = []
        for m in messages:
            role = m.get("role")
            if role == "system":
                system_parts.append(str(m.get("content", "")))
            elif role == "assistant":
                contents.append({"role": "model", "parts": [{"text": str(m.get("content", ""))}]})
            else:
                contents.append({"role": "user", "parts": [{"text": str(m.get("content", ""))}]})
        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}
        if tools:
            payload["tools"] = [
                {"functionDeclarations": [
                    {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": _gemini_schema(t.get("parameters", {})),
                    }
                    for t in tools
                ]}
            ]
        try:
            with httpx.Client(timeout=TIMEOUT) as client:
                r = client.post(self._endpoint(), headers=self._headers(), json=payload)
                r.raise_for_status()
                data = r.json()
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"HTTP {exc.response.status_code}: {exc.response.text[:300]}") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"connection error: {exc}") from exc

        cand = (data.get("candidates") or [{}])[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if "text" in p)
        tool_calls = []
        for p in parts:
            fc = p.get("functionCall")
            if fc:
                tool_calls.append({"name": fc.get("name", ""), "arguments": fc.get("args", {}), "id": None})
        return LLMResponse(
            text=text, tool_calls=tool_calls, raw=data, provider="gemini", model=self.model
        )


def _gemini_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a JSON schema subset to Gemini's schema format."""
    out: Dict[str, Any] = {}
    if schema.get("type") == "object":
        out["type"] = "OBJECT"
        props = schema.get("properties") or {}
        out["properties"] = {k: _gemini_schema(v) for k, v in props.items()}
        if schema.get("required"):
            out["required"] = list(schema["required"])
    elif schema.get("type") == "string":
        out["type"] = "STRING"
        if schema.get("description"):
            out["description"] = schema["description"]
    elif schema.get("type") == "number":
        out["type"] = "NUMBER"
    elif schema.get("type") == "integer":
        out["type"] = "INTEGER"
    elif schema.get("type") == "boolean":
        out["type"] = "BOOLEAN"
    elif schema.get("type") == "array":
        out["type"] = "ARRAY"
        if schema.get("items"):
            out["items"] = _gemini_schema(schema["items"])
    else:
        out["type"] = "STRING"
    if schema.get("description") and "description" not in out:
        out["description"] = schema["description"]
    return out
