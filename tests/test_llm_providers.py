import asyncio
import json

import httpx
import pytest

from grounded_rag.generation.llm import (
    AnthropicLLM,
    ExtractiveLLM,
    LLMError,
    Message,
    OllamaLLM,
    OpenAILLM,
)
from grounded_rag.generation.prompt import build_messages
from tests.test_citations import SOURCES

MSGS = [Message("system", "be brief"), Message("user", "hi")]


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def _collect(it):
    return "".join([p async for p in it])


def test_ollama_complete_and_stream():
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert req.url.path == "/api/chat" and body["options"]["temperature"] == 0
        if body["stream"]:
            lines = [{"message": {"content": "Hel"}}, {"message": {"content": "lo"}, "done": True}]
            return httpx.Response(200, text="\n".join(json.dumps(x) for x in lines))
        return httpx.Response(200, json={"message": {"content": "Hello"}})

    llm = OllamaLLM(_client(handler), "http://ollama:11434", "llama3.2")
    assert asyncio.run(llm.complete(MSGS)) == "Hello"
    assert asyncio.run(_collect(llm.stream(MSGS))) == "Hello"


def test_openai_complete_and_stream():
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers["authorization"] == "Bearer sk-test"
        if json.loads(req.content)["stream"]:
            sse = (
                "".join(
                    f"data: {json.dumps({'choices': [{'delta': {'content': t}}]})}\n\n"
                    for t in ["Hel", "lo"]
                )
                + "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Hello"}}]})

    llm = OpenAILLM(_client(handler), "https://api.example/v1", "sk-test", "m")
    assert asyncio.run(llm.complete(MSGS)) == "Hello"
    assert asyncio.run(_collect(llm.stream(MSGS))) == "Hello"


def test_anthropic_moves_system_prompt_and_streams():
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        assert body["system"] == "be brief"
        assert [m["role"] for m in body["messages"]] == ["user"]
        assert req.headers["x-api-key"] == "k"
        if body["stream"]:
            events = [
                {"type": "message_start"},
                {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hel"}},
                {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "lo"}},
                {"type": "message_stop"},
            ]
            sse = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
            return httpx.Response(200, text=sse)
        return httpx.Response(200, json={"content": [{"type": "text", "text": "Hello"}]})

    llm = AnthropicLLM(_client(handler), "https://api.anthropic.example", "k", "m")
    assert asyncio.run(llm.complete(MSGS)) == "Hello"
    assert asyncio.run(_collect(llm.stream(MSGS))) == "Hello"


def test_http_errors_become_llm_errors():
    llm = OpenAILLM(_client(lambda r: httpx.Response(429, text="slow down")), "https://x", "k", "m")
    with pytest.raises(LLMError, match="429"):
        asyncio.run(llm.complete(MSGS))
    with pytest.raises(LLMError, match="429"):
        asyncio.run(_collect(llm.stream(MSGS)))


def test_extractive_cites_the_matching_source():
    msgs = build_messages("How many days of paid time off do employees get?", SOURCES)
    answer = asyncio.run(ExtractiveLLM().complete(msgs))
    assert "28 days" in answer and "[1]" in answer


def test_extractive_abstains_when_nothing_matches():
    msgs = build_messages("What is the CEO's favourite colour?", SOURCES)
    assert "don't know" in asyncio.run(ExtractiveLLM().complete(msgs))
