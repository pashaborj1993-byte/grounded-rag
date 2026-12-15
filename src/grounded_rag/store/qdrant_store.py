"""Qdrant-backed chunk store.

Vectors are *named* ("dense") so the sparse BM25 vector can be added next to it in the
hybrid-search milestone without changing the point layout.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from grounded_rag.config import Settings
from grounded_rag.models import Chunk

DENSE = "dense"


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class ChunkStore:
    def __init__(self, client: QdrantClient, collection: str, dim: int) -> None:
        self.client = client
        self.collection = collection
        self.dim = dim

    @classmethod
    def from_settings(cls, settings: Settings, dim: int) -> ChunkStore:
        if settings.qdrant_path == ":memory:":
            client = QdrantClient(location=":memory:")
        elif settings.qdrant_path:
            client = QdrantClient(path=settings.qdrant_path)
        else:
            client = QdrantClient(url=settings.qdrant_url, timeout=10)
        store = cls(client, settings.collection, dim)
        store.ensure_collection()
        return store

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                DENSE: models.VectorParams(size=self.dim, distance=models.Distance.COSINE)
            },
            # Small ingest batches should become searchable quickly.
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10_000),
        )
        for field in ("doc_id", "source"):
            self.client.create_payload_index(
                self.collection, field, field_schema=models.PayloadSchemaType.KEYWORD
            )

    def _doc_filter(self, doc_id: str) -> models.Filter:
        return models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
        )

    def count_doc(self, doc_id: str) -> int:
        return self.client.count(self.collection, count_filter=self._doc_filter(doc_id)).count

    def delete_doc(self, doc_id: str) -> int:
        n = self.count_doc(doc_id)
        if n:
            self.client.delete(
                self.collection,
                points_selector=models.FilterSelector(filter=self._doc_filter(doc_id)),
                wait=True,
            )
        return n

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        points = [
            models.PointStruct(id=_point_id(c.chunk_id), vector={DENSE: v}, payload=c.model_dump())
            for c, v in zip(chunks, vectors, strict=True)
        ]
        for i in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[i : i + 256], wait=True)

    def replace_doc(
        self, doc_id: str, chunks: Sequence[Chunk], vectors: Sequence[list[float]]
    ) -> bool:
        """Write the new chunks first, then drop the old ones, so readers never see a
        half-empty document while it is being re-ingested."""
        existed = self.count_doc(doc_id) > 0
        self.upsert(chunks, vectors)
        if existed:
            keep = [_point_id(c.chunk_id) for c in chunks]
            stale = models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))],
                must_not=[models.HasIdCondition(has_id=keep)] if keep else [],
            )
            self.client.delete(
                self.collection, points_selector=models.FilterSelector(filter=stale), wait=True
            )
        return existed

    def dense_search(self, vector: list[float], limit: int = 10) -> list[tuple[Chunk, float]]:
        res = self.client.query_points(
            self.collection, query=vector, using=DENSE, limit=limit, with_payload=True
        )
        return [(Chunk(**p.payload), p.score) for p in res.points]

    def list_documents(self) -> list[dict]:
        """Distinct documents with chunk counts (scrolls payload only; fine for admin use)."""
        docs: dict[str, dict] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection,
                limit=1024,
                offset=offset,
                with_payload=["doc_id", "source", "title"],
                with_vectors=False,
            )
            for p in points:
                d = docs.setdefault(
                    p.payload["doc_id"],
                    {
                        "doc_id": p.payload["doc_id"],
                        "source": p.payload["source"],
                        "title": p.payload["title"],
                        "chunks": 0,
                    },
                )
                d["chunks"] += 1
            if offset is None:
                break
        return sorted(docs.values(), key=lambda d: d["source"])

    def ping(self) -> bool:
        try:
            self.client.get_collection(self.collection)
            return True
        except Exception:
            return False
