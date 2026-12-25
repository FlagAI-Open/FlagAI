"""Zero-dependency urllib LLM clients (OpenAI-compatible & Anthropic) plus offline FakeLLMClient."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from .config import EndpointConfig


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM completion response."""

    text: str
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient(ABC):
    """Abstract client interface injected into LLM-backed operators and Supervisor."""

    @abstractmethod
    def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Generate a completion for the given prompt."""


class OpenAICompatClient(LLMClient):
    """Minimal stdlib-only OpenAI Chat Completions client."""

    def __init__(self, endpoint: EndpointConfig, environ: Optional[Mapping[str, str]] = None) -> None:
        self.endpoint = endpoint
        env = os.environ if environ is None else environ
        self._api_key = env.get(endpoint.api_key_env, "") if endpoint.api_key_env else ""

    def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        url = self.endpoint.base_url.rstrip("/") + "/chat/completions"
        payload = json.dumps(
            {
                "model": self.endpoint.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.endpoint.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        text = body["choices"][0]["message"]["content"]
        usage = body.get("usage") or {}
        return LLMResponse(
            text=text,
            model=str(body.get("model", self.endpoint.model)),
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
        )


class AnthropicClient(LLMClient):
    """Minimal stdlib-only Anthropic Messages API client."""

    def __init__(self, endpoint: EndpointConfig, environ: Optional[Mapping[str, str]] = None) -> None:
        self.endpoint = endpoint
        env = os.environ if environ is None else environ
        self._api_key = env.get(endpoint.api_key_env, "") if endpoint.api_key_env else ""

    def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        url = self.endpoint.base_url.rstrip("/") + "/v1/messages"
        req_body: Dict[str, Any] = {
            "model": self.endpoint.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            req_body["system"] = system_prompt

        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        if self._api_key:
            headers["x-api-key"] = self._api_key

        req = urllib.request.Request(url, data=json.dumps(req_body).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.endpoint.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        blocks = body.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict))
        usage = body.get("usage") or {}
        return LLMResponse(
            text=text,
            model=str(body.get("model", self.endpoint.model)),
            prompt_tokens=int(usage.get("input_tokens", 0)),
            completion_tokens=int(usage.get("output_tokens", 0)),
        )


class FakeLLMClient(LLMClient):
    """Deterministic offline LLM stub for unit tests and local dry-runs."""

    def __init__(
        self,
        responses: Optional[Sequence[str]] = None,
        handler: Optional[Callable[[str, str], str]] = None,
        model: str = "fake-llm",
    ) -> None:
        self._responses = list(responses or [])
        self._handler = handler
        self._model = model
        self.calls: List[Dict[str, Any]] = []

    def complete(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        idx = len(self.calls)
        self.calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if self._handler is not None:
            text = self._handler(prompt, system_prompt)
        elif self._responses:
            text = self._responses[min(idx, len(self._responses) - 1)]
        else:
            text = json.dumps({"status": "ok"})
        return LLMResponse(text=text, model=self._model, prompt_tokens=len(prompt), completion_tokens=len(text))


def build_llm_client(endpoint: EndpointConfig, environ: Optional[Mapping[str, str]] = None) -> LLMClient:
    """Instantiate an LLMClient from an EndpointConfig."""
    if endpoint.provider == "openai_compat":
        return OpenAICompatClient(endpoint, environ=environ)
    if endpoint.provider == "anthropic":
        return AnthropicClient(endpoint, environ=environ)
    if endpoint.provider == "mock":
        return FakeLLMClient(model=endpoint.model or "mock-llm")
    raise ValueError(f"Endpoint provider '{endpoint.provider}' does not map to an HTTP LLMClient.")


__all__ = [
    "LLMResponse",
    "LLMClient",
    "OpenAICompatClient",
    "AnthropicClient",
    "FakeLLMClient",
    "build_llm_client",
]
