"""Question -> retrieve -> (abstain?) -> generate -> verify citations -> answer."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from starlette.concurrency import run_in_threadpool

from grounded_rag.gate import InferenceGate
from grounded_rag.generation.citations import (
    CitationVerifier,
    Verification,
    is_abstention,
    render_verified,
)
from grounded_rag.generation.llm import LLM
from grounded_rag.generation.prompt import ABSTAIN, build_messages
from grounded_rag.models import Chunk
from grounded_rag.retrieval.hybrid import HybridRetriever


@dataclass
class AnswerResult:
    answer: str
    abstained: bool
    abstain_reason: str | None
    verification: Verification
    sources: list[Chunk]
    raw_answer: str | None
    model: str
    timings_ms: dict[str, float] = field(default_factory=dict)
    top_relevance: float | None = None  # reranker score of the best passage


class Answerer:
    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLM,
        verifier: CitationVerifier,
        *,
        context_chunks: int = 6,
        min_relevance: float = 0.05,
        drop_unsupported: bool = True,
        max_tokens: int = 700,
        gate: InferenceGate | None = None,
    ) -> None:
        self.gate = gate
        self.retriever = retriever
        self.llm = llm
        self.verifier = verifier
        self.context_chunks = context_chunks
        self.min_relevance = min_relevance
        self.drop_unsupported = drop_unsupported
        self.max_tokens = max_tokens

    async def _retrieve(self, question: str, sources: list[str] | None):
        run = self.gate.run if self.gate else run_in_threadpool
        res = await run(
            self.retriever.retrieve,
            question,
            self.context_chunks,
            sources=sources,
            score_top=True,
        )
        chunks = [h.chunk for h in res.hits]
        top = res.hits[0].rerank_score if res.hits else None
        reason = None
        if not chunks:
            reason = "no matching passages"
        elif top is not None and top < self.min_relevance:
            reason = f"best passage relevance {top:.3f} is below {self.min_relevance}"
        return chunks, reason, res.timings_ms, top

    def _abstain(self, reason: str, chunks: list[Chunk], timings: dict) -> AnswerResult:
        return AnswerResult(
            answer=ABSTAIN,
            abstained=True,
            abstain_reason=reason,
            verification=Verification(claims=[]),
            sources=chunks,
            raw_answer=None,
            model=self.llm.name,
            timings_ms=timings,
        )

    async def _finish(
        self, raw: str, chunks: list[Chunk], timings: dict[str, float]
    ) -> AnswerResult:
        t = time.perf_counter()
        verification = await self.verifier.verify(raw, chunks)
        timings["verify"] = round((time.perf_counter() - t) * 1000, 2)
        if is_abstention(raw):
            return self._abstain("model found no answer in the sources", chunks, timings)
        final = render_verified(verification) if self.drop_unsupported else raw.strip()
        if final == ABSTAIN:
            return AnswerResult(
                answer=ABSTAIN,
                abstained=True,
                abstain_reason="no claim in the model's answer was supported by its citations",
                verification=verification,
                sources=chunks,
                raw_answer=raw,
                model=self.llm.name,
                timings_ms=timings,
            )
        return AnswerResult(
            answer=final,
            abstained=False,
            abstain_reason=None,
            verification=verification,
            sources=chunks,
            raw_answer=raw if final != raw.strip() else None,
            model=self.llm.name,
            timings_ms=timings,
        )

    async def answer(self, question: str, sources: list[str] | None = None) -> AnswerResult:
        t0 = time.perf_counter()
        chunks, reason, rt, top = await self._retrieve(question, sources)
        timings = {"retrieval": rt.get("total", 0.0)}
        if reason:
            result = self._abstain(reason, chunks, timings)
        else:
            t1 = time.perf_counter()
            raw = await self.llm.complete(build_messages(question, chunks), self.max_tokens)
            timings["generation"] = round((time.perf_counter() - t1) * 1000, 2)
            result = await self._finish(raw, chunks, timings)
        result.top_relevance = top
        result.timings_ms["total"] = round((time.perf_counter() - t0) * 1000, 2)
        return result

    async def stream(
        self, question: str, sources: list[str] | None = None
    ) -> AsyncIterator[tuple[str, object]]:
        """Yields (event, data): sources, token*, final. Tokens are unverified until
        the final event, which carries the verified answer and citation checks."""
        t0 = time.perf_counter()
        chunks, reason, rt, top = await self._retrieve(question, sources)
        timings = {"retrieval": rt.get("total", 0.0)}
        yield "sources", chunks
        if reason:
            result = self._abstain(reason, chunks, timings)
            result.top_relevance = top
            yield "final", result
            return
        t1 = time.perf_counter()
        parts: list[str] = []
        async for piece in self.llm.stream(build_messages(question, chunks), self.max_tokens):
            parts.append(piece)
            yield "token", piece
        timings["generation"] = round((time.perf_counter() - t1) * 1000, 2)
        result = await self._finish("".join(parts), chunks, timings)
        result.top_relevance = top
        result.timings_ms["total"] = round((time.perf_counter() - t0) * 1000, 2)
        yield "final", result
