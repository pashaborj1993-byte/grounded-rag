"""Cross-encoder reranking.

The first stage (dense + BM25) is built for recall: it is cheap and casts a wide net.
A cross-encoder reads the query and each candidate *together*, which is much more
accurate but too slow to run over the whole corpus, so it only re-orders the top
``rerank_candidates`` fused hits.
"""

from __future__ import annotations

import math
from typing import Protocol

from grounded_rag.config import Settings
from grounded_rag.retrieval.bm25 import tokenize


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str, threads: int | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name, threads=threads)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        # Raw logits -> 0..1 so scores are comparable across queries (used for thresholds).
        return [1 / (1 + math.exp(-s)) for s in self._model.rerank(query, passages)]


class LexicalReranker:
    """Offline stand-in for tests: fraction of query terms present in the passage."""

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(tokenize(query))
        if not q:
            return [0.0] * len(passages)
        return [len(q & set(tokenize(p))) / len(q) for p in passages]


def build_reranker(settings: Settings) -> Reranker | None:
    if settings.reranker == "none":
        return None
    if settings.reranker == "lexical":
        return LexicalReranker()
    return CrossEncoderReranker(settings.reranker_model, settings.onnx_threads)
