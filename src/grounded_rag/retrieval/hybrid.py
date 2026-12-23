"""Hybrid retrieval: dense + BM25 -> Reciprocal Rank Fusion -> cross-encoder rerank.

Why both retrievers:
- Dense vectors match meaning ("time off" ~ "vacation"), but blur exact tokens such as
  error codes, product names and numbers ("SEV2", "X-Helio-Key", "429").
- BM25 matches exact tokens, but misses paraphrases.

Why RRF: the two retrievers' scores live on different scales (cosine vs. BM25), so
adding them needs fragile tuning. RRF only uses ranks: score = sum(1 / (k + rank)).
It is robust, has one parameter, and is the standard choice for hybrid search.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from grounded_rag.embeddings import Embedder
from grounded_rag.models import Chunk
from grounded_rag.retrieval.bm25 import BM25Encoder
from grounded_rag.retrieval.rerank import Reranker
from grounded_rag.store import VectorStore


@dataclass
class Hit:
    chunk: Chunk
    score: float  # final score: rerank score if reranked, else RRF score
    rrf_score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rerank_score: float | None = None


@dataclass
class RetrievalResult:
    hits: list[Hit]
    timings_ms: dict[str, float] = field(default_factory=dict)
    reranked: bool = False


def rrf_fuse(rankings: dict[str, list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion over several ranked lists of ids (rank 1 = best)."""
    scores: dict[str, float] = {}
    for ranked in rankings.values():
        for rank, cid in enumerate(ranked, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


class HybridRetriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        bm25: BM25Encoder,
        reranker: Reranker | None,
        *,
        candidates_per_retriever: int = 30,
        rerank_candidates: int = 20,
        rrf_k: int = 60,
        skip_on_agreement: bool = False,
    ) -> None:
        self.skip_on_agreement = skip_on_agreement
        self.store = store
        self.embedder = embedder
        self.bm25 = bm25
        self.reranker = reranker
        self.candidates_per_retriever = candidates_per_retriever
        self.rerank_candidates = rerank_candidates
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        mode: str = "hybrid",
        rerank: bool = True,
        sources: list[str] | None = None,
        score_top: bool = False,
    ) -> RetrievalResult:
        """``score_top``: when the adaptive rule skips the reranker, still score the single
        best passage, so the caller can tell a confident match from the best of a bad lot."""
        t: dict[str, float] = {}
        t0 = time.perf_counter()

        dense_vec = self.embedder.embed_query(query) if mode in ("hybrid", "dense") else None
        sparse_vec = self.bm25.encode_query(query) if mode in ("hybrid", "sparse") else None
        t["encode"] = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        dense_hits, sparse_hits = self.store.hybrid_candidates(
            dense_vec, sparse_vec, self.candidates_per_retriever, sources=sources
        )
        t["search"] = (time.perf_counter() - t1) * 1000

        dense_ids = [pid for pid, _ in dense_hits]
        sparse_ids = [pid for pid, _ in sparse_hits]
        fused = rrf_fuse({"dense": dense_ids, "sparse": sparse_ids}, self.rrf_k)
        dense_rank = {pid: i for i, pid in enumerate(dense_ids, start=1)}
        sparse_rank = {pid: i for i, pid in enumerate(sparse_ids, start=1)}
        ordered = sorted(fused, key=lambda pid: fused[pid], reverse=True)

        # Only the passages we may return or rerank need their text.
        will_rerank = rerank and self.reranker is not None
        keep = ordered[: max(top_k, self.rerank_candidates if will_rerank else 0)]
        t2 = time.perf_counter()
        chunks = self.store.fetch(keep)
        t["fetch"] = (time.perf_counter() - t2) * 1000
        hits = [
            Hit(
                chunk=chunks[pid],
                score=fused[pid],
                rrf_score=fused[pid],
                dense_rank=dense_rank.get(pid),
                sparse_rank=sparse_rank.get(pid),
            )
            for pid in keep
            if pid in chunks
        ]

        did_rerank = False
        agree = bool(dense_ids and sparse_ids and dense_ids[0] == sparse_ids[0])
        if rerank and self.skip_on_agreement and agree:
            # Both retrievers independently ranked the same passage first: confident
            # enough to skip the most expensive stage.
            rerank = False
        if rerank and self.reranker is not None and hits:
            did_rerank = True
            t3 = time.perf_counter()
            pool = hits[: self.rerank_candidates]
            scores = self.reranker.score(query, [h.chunk.context_text for h in pool])
            for h, s in zip(pool, scores, strict=True):
                h.rerank_score = s
                h.score = s
            hits = sorted(pool, key=lambda h: h.score, reverse=True)
            t["rerank"] = (time.perf_counter() - t3) * 1000
        elif score_top and self.reranker is not None and hits:
            t3 = time.perf_counter()
            hits[0].rerank_score = self.reranker.score(query, [hits[0].chunk.context_text])[0]
            t["relevance"] = (time.perf_counter() - t3) * 1000

        t["total"] = (time.perf_counter() - t0) * 1000
        return RetrievalResult(
            hits=hits[:top_k],
            timings_ms={k: round(v, 2) for k, v in t.items()},
            reranked=did_rerank,
        )
