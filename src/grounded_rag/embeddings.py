"""Embedding backends.

``FastEmbedEmbedder`` runs ONNX models on CPU (no PyTorch, no GPU, no API key), which
keeps the Docker image small and makes per-instance throughput predictable.
``HashingEmbedder`` is deterministic and dependency-free; tests and offline CI use it.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from grounded_rag.config import Settings


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str, batch_size: int = 64, threads: int | None = None) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name, threads=threads)
        self._batch_size = batch_size
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts, batch_size=self._batch_size)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class HashingEmbedder:
    """Feature-hashed bag of words + bigrams, L2-normalised. Not semantic, but stable."""

    _WORD = re.compile(r"\w+")

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        words = self._WORD.findall(text.lower())
        feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
        v = [0.0] * self.dim
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "big")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "hashing":
        return HashingEmbedder()
    return FastEmbedEmbedder(
        settings.embedding_model, settings.embedding_batch_size, settings.onnx_threads
    )
