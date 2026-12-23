"""Vector stores behind one interface. ``RAG_STORE`` picks one:

- ``qdrant`` (default): a server, dense + BM25 vectors in one collection, scales out.
- ``chroma``: embedded, no Docker or server; one process, for a laptop or a demo.
- ``pinecone``: hosted, dense search only.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from grounded_rag.config import Settings
from grounded_rag.models import Chunk
from grounded_rag.retrieval.bm25 import SparseVec

Ranked = list[tuple[str, float]]  # (point id, score), best first


class VectorStore(Protocol):
    def replace_doc(
        self,
        doc_id: str,
        chunks: Sequence[Chunk],
        dense: Sequence[list[float]],
        sparse: Sequence[SparseVec],
    ) -> bool: ...

    def delete_doc(self, doc_id: str) -> int: ...

    def list_documents(self) -> list[dict]: ...

    def hybrid_candidates(
        self,
        dense: list[float] | None,
        sparse: SparseVec | None,
        limit: int,
        sources: list[str] | None = None,
    ) -> tuple[Ranked, Ranked]: ...

    def fetch(self, point_ids: list[str]) -> dict[str, Chunk]: ...

    def ping(self) -> bool: ...

    def close(self) -> None: ...


def build_store(settings: Settings, dim: int) -> VectorStore:
    if settings.store == "chroma":
        from grounded_rag.store.chroma_store import ChromaStore

        return ChromaStore(settings.chroma_path, settings.collection, dim)
    if settings.store == "pinecone":
        from grounded_rag.store.pinecone_store import PineconeStore

        return PineconeStore.from_settings(settings, dim)
    from grounded_rag.store.qdrant_store import ChunkStore

    return ChunkStore.from_settings(settings, dim)
