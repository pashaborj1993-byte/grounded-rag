"""Qdrant-backed chunk store.

Each point holds two named vectors for the same chunk:
- ``dense``: the embedding (cosine similarity)
- ``bm25``: term-frequency weights; Qdrant applies IDF at query time (``Modifier.IDF``)
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from grounded_rag.config import Settings
from grounded_rag.models import Chunk
from grounded_rag.retrieval.bm25 import SparseVec
from grounded_rag.store.errors import SchemaMismatch

DENSE = "dense"
SPARSE = "bm25"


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
            # gRPC: binary protobuf instead of JSON, noticeably cheaper per query under load.
            client = QdrantClient(
                url=settings.qdrant_url, timeout=10, prefer_grpc=settings.qdrant_grpc
            )
        store = cls(client, settings.collection, dim)
        store.ensure_collection()
        return store

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            self._check_schema()
            return
        try:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    DENSE: models.VectorParams(size=self.dim, distance=models.Distance.COSINE)
                },
                sparse_vectors_config={
                    SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
                # Small ingest batches should become searchable quickly.
                optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10_000),
            )
        except Exception:
            # Several workers or replicas start at once and race to create it: fine if
            # another one won, as long as the schema matches.
            if not self.client.collection_exists(self.collection):
                raise
            self._check_schema()
            return
        for field in ("doc_id", "source"):
            self.client.create_payload_index(
                self.collection, field, field_schema=models.PayloadSchemaType.KEYWORD
            )

    def _check_schema(self) -> None:
        params = self.client.get_collection(self.collection).config.params
        dense = params.vectors.get(DENSE) if isinstance(params.vectors, dict) else None
        if dense is None or dense.size != self.dim or SPARSE not in (params.sparse_vectors or {}):
            raise SchemaMismatch(
                f"Collection {self.collection!r} was built with a different schema or embedding "
                "model. Re-index into a new collection (set RAG_COLLECTION) or delete it."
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

    def upsert(
        self, chunks: Sequence[Chunk], dense: Sequence[list[float]], sparse: Sequence[SparseVec]
    ) -> None:
        if not len(chunks) == len(dense) == len(sparse):
            raise ValueError("chunks, dense and sparse must have the same length")
        points = [
            models.PointStruct(
                id=_point_id(c.chunk_id),
                vector={
                    DENSE: d,
                    SPARSE: models.SparseVector(indices=s.indices, values=s.values),
                },
                payload=c.model_dump(),
            )
            for c, d, s in zip(chunks, dense, sparse, strict=True)
        ]
        for i in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[i : i + 256], wait=True)

    def replace_doc(
        self,
        doc_id: str,
        chunks: Sequence[Chunk],
        dense: Sequence[list[float]],
        sparse: Sequence[SparseVec],
    ) -> bool:
        """Write the new chunks first, then drop the old ones, so readers never see a
        half-empty document while it is being re-ingested."""
        existed = self.count_doc(doc_id) > 0
        self.upsert(chunks, dense, sparse)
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

    def hybrid_candidates(
        self,
        dense: list[float] | None,
        sparse: SparseVec | None,
        limit: int,
        sources: list[str] | None = None,
    ) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        """Run the dense and BM25 searches in one round trip. Returns point ids only:
        payloads (the chunk text) are fetched afterwards for the few hits that need them,
        instead of shipping 2 x ``limit`` full chunks over the wire on every query."""
        flt = None
        if sources:
            flt = models.Filter(
                must=[models.FieldCondition(key="source", match=models.MatchAny(any=sources))]
            )
        requests, kinds = [], []
        if dense is not None:
            requests.append(
                models.QueryRequest(
                    query=dense, using=DENSE, limit=limit, filter=flt, with_payload=False
                )
            )
            kinds.append("dense")
        if sparse is not None and sparse.indices:
            requests.append(
                models.QueryRequest(
                    query=models.SparseVector(indices=sparse.indices, values=sparse.values),
                    using=SPARSE,
                    limit=limit,
                    filter=flt,
                    with_payload=False,
                )
            )
            kinds.append("sparse")
        out: dict[str, list[tuple[str, float]]] = {"dense": [], "sparse": []}
        if requests:
            for kind, res in zip(
                kinds, self.client.query_batch_points(self.collection, requests), strict=True
            ):
                out[kind] = [(str(p.id), p.score) for p in res.points]
        return out["dense"], out["sparse"]

    def fetch(self, point_ids: list[str]) -> dict[str, Chunk]:
        if not point_ids:
            return {}
        points = self.client.retrieve(
            self.collection, ids=point_ids, with_payload=True, with_vectors=False
        )
        return {str(p.id): Chunk(**p.payload) for p in points}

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

    def close(self) -> None:
        self.client.close()

    def ping(self) -> bool:
        try:
            self.client.get_collection(self.collection)
            return True
        except Exception:
            return False
