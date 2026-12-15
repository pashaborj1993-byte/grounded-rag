"""LLM providers behind one small async interface.

Plain HTTP (httpx) instead of vendor SDKs: one shared connection pool per process,
explicit timeouts, and the same code path for every provider. The ``openai`` provider
works with any OpenAI-compatible endpoint, including a self-hosted LLM gateway.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

import httpx

from grounded_rag.config import Settings


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    name: str

    async def complete(self, messages: list[Message], max_tokens: int = 700) -> str: ...

    def stream(self, messages: list[Message], max_tokens: int = 700) -> AsyncIterator[str]: ...


def _raise_for(resp: httpx.Response, provider: str) -> None:
    if resp.is_success:
        return
    raise LLMError(f"{provider} returned HTTP {resp.status_code}: {resp.text[:300]}")


class OllamaLLM:
    def __init__(self, client: httpx.AsyncClient, base_url: str, model: str) -> None:
        self.client, self.base_url, self.model = client, base_url.rstrip("/"), model
        self.name = f"ollama:{model}"

    def _body(self, messages: list[Message], max_tokens: int, stream: bool) -> dict:
        return {
            "model": self.model,
            "messages": [m.__dict__ for m in messages],
            "stream": stream,
            "options": {"temperature": 0, "num_predict": max_tokens},
        }

    async def complete(self, messages: list[Message], max_tokens: int = 700) -> str:
        r = await self.client.post(
            f"{self.base_url}/api/chat", json=self._body(messages, max_tokens, False)
        )
        _raise_for(r, "Ollama")
        return r.json()["message"]["content"]

    async def stream(self, messages: list[Message], max_tokens: int = 700) -> AsyncIterator[str]:
        async with self.client.stream(
            "POST", f"{self.base_url}/api/chat", json=self._body(messages, max_tokens, True)
        ) as r:
            if not r.is_success:
                await r.aread()
                _raise_for(r, "Ollama")
            async for line in r.aiter_lines():
                if line.strip():
                    data = json.loads(line)
                    if piece := data.get("message", {}).get("content"):
                        yield piece


class OpenAILLM:
    def __init__(self, client: httpx.AsyncClient, base_url: str, api_key: str, model: str) -> None:
        self.client, self.base_url, self.model = client, base_url.rstrip("/"), model
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.name = f"openai:{model}"

    def _body(self, messages: list[Message], max_tokens: int, stream: bool) -> dict:
        return {
            "model": self.model,
            "messages": [m.__dict__ for m in messages],
            "max_completion_tokens": max_tokens,
            "stream": stream,
        }

    async def complete(self, messages: list[Message], max_tokens: int = 700) -> str:
        r = await self.client.post(
            f"{self.base_url}/chat/completions",
            json=self._body(messages, max_tokens, False),
            headers=self.headers,
        )
        _raise_for(r, "OpenAI")
        return r.json()["choices"][0]["message"]["content"] or ""

    async def stream(self, messages: list[Message], max_tokens: int = 700) -> AsyncIterator[str]:
        async with self.client.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            json=self._body(messages, max_tokens, True),
            headers=self.headers,
        ) as r:
            if not r.is_success:
                await r.aread()
                _raise_for(r, "OpenAI")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                choices = json.loads(payload).get("choices") or [{}]
                if piece := choices[0].get("delta", {}).get("content"):
                    yield piece


class AnthropicLLM:
    def __init__(self, client: httpx.AsyncClient, base_url: str, api_key: str, model: str) -> None:
        self.client, self.base_url, self.model = client, base_url.rstrip("/"), model
        self.headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
        self.name = f"anthropic:{model}"

    def _body(self, messages: list[Message], max_tokens: int, stream: bool) -> dict:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        body = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [m.__dict__ for m in messages if m.role != "system"],
            "stream": stream,
        }
        if system:
            body["system"] = system
        return body

    async def complete(self, messages: list[Message], max_tokens: int = 700) -> str:
        r = await self.client.post(
            f"{self.base_url}/v1/messages",
            json=self._body(messages, max_tokens, False),
            headers=self.headers,
        )
        _raise_for(r, "Anthropic")
        return "".join(b.get("text", "") for b in r.json()["content"] if b["type"] == "text")

    async def stream(self, messages: list[Message], max_tokens: int = 700) -> AsyncIterator[str]:
        async with self.client.stream(
            "POST",
            f"{self.base_url}/v1/messages",
            json=self._body(messages, max_tokens, True),
            headers=self.headers,
        ) as r:
            if not r.is_success:
                await r.aread()
                _raise_for(r, "Anthropic")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:])
                if event.get("type") == "content_block_delta":
                    if piece := event.get("delta", {}).get("text"):
                        yield piece


class ExtractiveLLM:
    """No-model fallback: answers with the most relevant sentences of the top sources,
    each cited. Lets the whole pipeline run with zero setup and makes tests deterministic.
    It reads the numbered sources from the prompt, exactly like a real model would."""

    name = "extractive"
    _SOURCE = re.compile(r"^\[(\d+)\][^\n]*\n(.*?)(?=^\[\d+\]|\Z)", re.S | re.M)
    _WORD = re.compile(r"[a-z0-9]+")

    def __init__(self, max_sentences: int = 2, min_score: float = 0.25) -> None:
        self.max_sentences = max_sentences
        self.min_score = min_score

    def _answer(self, messages: list[Message]) -> str:
        from grounded_rag.retrieval.bm25 import tokenize

        prompt = messages[-1].content
        question = prompt.rsplit("Question:", 1)[-1].strip()
        sentences: list[tuple[int, str, set[str]]] = []
        for n, body in self._SOURCE.findall(prompt.split("Question:")[0]):
            for sent in re.split(r"(?<=[.!?])\s+|\n\s*\n", body.strip()):
                sent = re.sub(r"\s+", " ", sent).strip()
                if sent:
                    sentences.append((int(n), sent, set(tokenize(sent))))
        q = set(tokenize(question))
        if not sentences or not q:
            return "I don't know based on the provided documents."
        # IDF over the retrieved sentences: words that appear everywhere (like the company
        # name) say little, words the question needs but no source has weigh the most.
        total = len(sentences)
        df = {t: sum(t in toks for _, _, toks in sentences) for t in q}
        weight = {t: math.log(1 + total / (df[t] or 0.5)) for t in q}
        norm = sum(weight.values())
        scored = sorted(
            ((sum(weight[t] for t in q & toks) / norm, n, s) for n, s, toks in sentences),
            key=lambda x: -x[0],
        )
        if scored[0][0] < self.min_score:
            return "I don't know based on the provided documents."
        picked = [s for s in scored[: self.max_sentences] if s[0] >= scored[0][0] * 0.6]
        return " ".join(f"{s.rstrip('.')} [{n}]." for _, n, s in picked)

    async def complete(self, messages: list[Message], max_tokens: int = 700) -> str:
        return self._answer(messages)

    async def stream(self, messages: list[Message], max_tokens: int = 700) -> AsyncIterator[str]:
        for word in re.split(r"(\s+)", self._answer(messages)):
            if word:
                yield word


def build_llm(settings: Settings, client: httpx.AsyncClient) -> LLM:
    p = settings.llm_provider
    if p == "ollama":
        return OllamaLLM(client, settings.ollama_url, settings.llm_model or "llama3.2")
    if p == "openai":
        if not settings.openai_api_key:
            raise LLMError("RAG_OPENAI_API_KEY is required for the openai provider")
        return OpenAILLM(
            client,
            settings.openai_base_url,
            settings.openai_api_key,
            settings.llm_model or "gpt-5-mini",
        )
    if p == "anthropic":
        if not settings.anthropic_api_key:
            raise LLMError("RAG_ANTHROPIC_API_KEY is required for the anthropic provider")
        return AnthropicLLM(
            client,
            settings.anthropic_base_url,
            settings.anthropic_api_key,
            settings.llm_model or "claude-haiku-5-5",
        )
    return ExtractiveLLM()
