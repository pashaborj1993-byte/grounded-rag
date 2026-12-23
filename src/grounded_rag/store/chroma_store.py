"""Embedded store: ChromaDB for the dense vectors, plus an in-process BM25 index.

Runs without Docker or a server, so it suits a laptop, a demo or a small single-process
service. Chroma's embedded mode has no BM25, so the term weights are saved next to each
chunk and the index over them is rebuilt in memory at start-up. It scores exactly like
Qdrant's ``Modifier.IDF``. The price: only one process may use the folder at a time.
"""

from __future__ import annotations

import json
import math
import threading
from collections import defaultdict
from collections.abc import Sequence

from grounded_rag.models import Chunk
from grounded_rag.retrieval.bm25 import SparseVec
from grounded_rag.store.errors import SchemaMismatch

_BATCH = 1000


class _BM25Index:
    def __init__(self) -> None:
        self.postings: dict[int, dict[str, float]] = defaultdict(dict)
        self.docs: dict[str, tuple[str, list[int]]] = {}  # chunk id -> (source, term ids)

    def add(self, cid: str, source: str, vec: SparseVec) -> None:
        self.remove(cid)
        self.docs[cid] = (source, vec.indices)
        for term, weight in zip(vec.indices, vec.values, strict=True):
            self.postings[term][cid] = weight

    def remove(self, cid: str) -> None:
        for term in self.docs.pop(cid, ("", []))[1]:
            self.postings[term].pop(cid, None)

    def search(self, query: SparseVec, limit: int, sources: list[str] | None) -> list:
        allowed = set(sources) if sources else None
        scores: dict[str, float] = defaultdict(float)
        for term, q in zip(query.indices, query.values, strict=True):
            hits = self.postings.get(term, {})
            df, n = len(hits), len(self.docs)
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
            for cid, weight in hits.items():
                if allowed is None or self.docs[cid][0] in allowed:
                    scores[cid] += q * idf * weight
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:limit]


class ChromaStore:
    def __init__(self, path: str, collection: str, dim: int) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        quiet = ChromaSettings(anonymized_telemetry=False)
        if path == ":memory:":
            self._client = chromadb.EphemeralClient(settings=quiet)
        else:
            self._client = chromadb.PersistentClient(path=path, settings=quiet)
        self._col = self._client.get_or_create_collection(
            collection,
            embedding_function=None,  # we bring our own vectors
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"dim": dim},
        )
        if (self._col.metadata or {}).get("dim") != dim:
            raise SchemaMismatch(
                f"Chroma collection {collection!r} was built with a different embedding model. "
                "Set RAG_COLLECTION to a new name, or delete the folder."
            )
        self._lock = threading.Lock()
        self._bm25 = _BM25Index()
        for offset in range(0, self._col.count(), _BATCH):
            page = self._col.get(limit=_BATCH, offset=offset, include=["metadatas"])
            for cid, m in zip(page["ids"], page["metadatas"], strict=True):
                self._bm25.add(cid, m["source"], SparseVec(*json.loads(m["bm25"])))

    def _ids(self, doc_id: str) -> list[str]:
        return self._col.get(where={"doc_id": doc_id}, include=[])["ids"]

    def _delete(self, ids: list[str]) -> None:
        for i in range(0, len(ids), _BATCH):
            self._col.delete(ids=ids[i : i + _BATCH])
        for cid in ids:
            self._bm25.remove(cid)

    def replace_doc(
        self,
        doc_id: str,
        chunks: Sequence[Chunk],
        dense: Sequence[list[float]],
        sparse: Sequence[SparseVec],
    ) -> bool:
        """Same order as the Qdrant store: write the new chunks, then drop the stale ones."""
        with self._lock:
            old = self._ids(doc_id)
            rows = list(zip(chunks, dense, sparse, strict=True))
            for i in range(0, len(rows), _BATCH):
                part = rows[i : i + _BATCH]
                self._col.upsert(
                    ids=[c.chunk_id for c, _, _ in part],
                    embeddings=[d for _, d, _ in part],
                    metadatas=[
                        {
                            "doc_id": c.doc_id,
                            "source": c.source,
                            "title": c.title,
                            "chunk": c.model_dump_json(),
                            "bm25": json.dumps([s.indices, s.values]),
                        }
                        for c, _, s in part
                    ],
                )
            for c, _, s in rows:
                self._bm25.add(c.chunk_id, c.source, s)
            new = {c.chunk_id for c in chunks}
            self._delete([cid for cid in old if cid not in new])
            return bool(old)

    def delete_doc(self, doc_id: str) -> int:
        with self._lock:
            ids = self._ids(doc_id)
            self._delete(ids)
            return len(ids)

    def hybrid_candidates(
        self,
        dense: list[float] | None,
        sparse: SparseVec | None,
        limit: int,
        sources: list[str] | None = None,
    ) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        dense_hits: list[tuple[str, float]] = []
        if dense is not None and self._bm25.docs:
            res = self._col.query(
                query_embeddings=[dense],
                n_results=limit,
                where={"source": {"$in": sources}} if sources else None,
                include=["distances"],
            )
            pairs = zip(res["ids"][0], res["distances"][0], strict=True)
            dense_hits = [(cid, 1 - dist) for cid, dist in pairs]
        sparse_hits: list[tuple[str, float]] = []
        if sparse is not None:
            with self._lock:
                sparse_hits = self._bm25.search(sparse, limit, sources)
        return dense_hits, sparse_hits

    def fetch(self, point_ids: list[str]) -> dict[str, Chunk]:
        if not point_ids:
            return {}
        res = self._col.get(ids=point_ids, include=["metadatas"])
        return {
            cid: Chunk.model_validate_json(m["chunk"])
            for cid, m in zip(res["ids"], res["metadatas"], strict=True)
        }

    def list_documents(self) -> list[dict]:
        docs: dict[str, dict] = {}
        for m in self._col.get(include=["metadatas"])["metadatas"]:
            d = docs.setdefault(
                m["doc_id"], {k: m[k] for k in ("doc_id", "source", "title")} | {"chunks": 0}
            )
            d["chunks"] += 1
        return sorted(docs.values(), key=lambda d: d["source"])

    def ping(self) -> bool:
        try:
            self._col.count()
            return True
        except Exception:
            return False

    def close(self) -> None:
        self._client.close()
