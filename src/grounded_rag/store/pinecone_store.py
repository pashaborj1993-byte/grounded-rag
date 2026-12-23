"""Pinecone adapter (hosted, dense search only), over its REST API.

Tested against a fake server that follows Pinecone's published request and response
shapes. It has not been run against a live index.

Differences from the Qdrant store:
- no BM25: Pinecone needs a second index for sparse vectors and does not apply IDF to
  them, so this adapter returns no BM25 candidates and leans on the reranker instead;
- Pinecone is eventually consistent: a new document can take a few seconds to show up.

Create the index first (cosine metric, the dimension of the embedding model).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import httpx

from grounded_rag.config import Settings
from grounded_rag.models import Chunk
from grounded_rag.retrieval.bm25 import SparseVec
from grounded_rag.store.errors import SchemaMismatch

API_VERSION = "2025-10"
_BATCH = 100


class PineconeStore:
    def __init__(self, http: httpx.Client, namespace: str, dim: int) -> None:
        self.http = http
        self.namespace = namespace
        actual = self._post("/describe_index_stats", {}).get("dimension")
        if actual != dim:
            raise SchemaMismatch(
                f"The Pinecone index has dimension {actual}, the embedding model needs {dim}."
            )

    @classmethod
    def from_settings(cls, settings: Settings, dim: int) -> PineconeStore:
        if not (settings.pinecone_api_key and settings.pinecone_index_host):
            raise ValueError("The pinecone store needs RAG_PINECONE_API_KEY and _INDEX_HOST")
        host = settings.pinecone_index_host.removeprefix("https://").rstrip("/")
        http = httpx.Client(
            base_url=f"https://{host}",
            headers={
                "Api-Key": settings.pinecone_api_key,
                "X-Pinecone-Api-Version": API_VERSION,
            },
            timeout=10,
        )
        return cls(http, settings.collection, dim)

    def _post(self, path: str, body: dict) -> dict:
        r = self.http.post(path, json=body)
        if not r.is_success:
            raise RuntimeError(f"Pinecone returned HTTP {r.status_code}: {r.text[:300]}")
        return r.json()

    def _select(self, flt: dict) -> Iterator[tuple[str, dict]]:
        """(id, metadata) of every record that matches, page by page."""
        body = {"namespace": self.namespace, "filter": flt, "limit": _BATCH}
        while True:
            page = self._post("/vectors/fetch_by_metadata", body)
            for pid, v in page.get("vectors", {}).items():
                yield pid, v["metadata"]
            token = (page.get("pagination") or {}).get("next")
            if not token:
                return
            body["paginationToken"] = token

    def _delete(self, ids: list[str]) -> None:
        for i in range(0, len(ids), _BATCH):
            self._post("/vectors/delete", {"namespace": self.namespace, "ids": ids[i : i + _BATCH]})

    def replace_doc(
        self,
        doc_id: str,
        chunks: Sequence[Chunk],
        dense: Sequence[list[float]],
        sparse: Sequence[SparseVec],
    ) -> bool:
        old = [pid for pid, _ in self._select({"doc_id": {"$eq": doc_id}})]
        vectors = [
            {
                "id": c.chunk_id,
                "values": d,
                "metadata": {
                    "doc_id": c.doc_id,
                    "source": c.source,
                    "title": c.title,
                    "position": c.position,
                    "chunks": len(chunks),
                    "chunk": c.model_dump_json(),
                },
            }
            for c, d in zip(chunks, dense, strict=True)
        ]
        for i in range(0, len(vectors), _BATCH):
            self._post(
                "/vectors/upsert",
                {"namespace": self.namespace, "vectors": vectors[i : i + _BATCH]},
            )
        new = {c.chunk_id for c in chunks}
        self._delete([pid for pid in old if pid not in new])
        return bool(old)

    def delete_doc(self, doc_id: str) -> int:
        ids = [pid for pid, _ in self._select({"doc_id": {"$eq": doc_id}})]
        self._delete(ids)
        return len(ids)

    def hybrid_candidates(
        self,
        dense: list[float] | None,
        sparse: SparseVec | None,
        limit: int,
        sources: list[str] | None = None,
    ) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
        if dense is None:
            return [], []
        body = {"namespace": self.namespace, "vector": dense, "topK": limit}
        if sources:
            body["filter"] = {"source": {"$in": sources}}
        return [(m["id"], m["score"]) for m in self._post("/query", body)["matches"]], []

    def fetch(self, point_ids: list[str]) -> dict[str, Chunk]:
        if not point_ids:
            return {}
        r = self.http.get("/vectors/fetch", params={"ids": point_ids, "namespace": self.namespace})
        if not r.is_success:
            raise RuntimeError(f"Pinecone returned HTTP {r.status_code}: {r.text[:300]}")
        return {
            pid: Chunk.model_validate_json(v["metadata"]["chunk"])
            for pid, v in r.json()["vectors"].items()
        }

    def list_documents(self) -> list[dict]:
        # Every document has exactly one first chunk, and it carries the chunk count.
        docs = [
            {k: m[k] for k in ("doc_id", "source", "title")} | {"chunks": int(m["chunks"])}
            for _, m in self._select({"position": {"$eq": 0}})
        ]
        return sorted(docs, key=lambda d: d["source"])

    def ping(self) -> bool:
        try:
            self._post("/describe_index_stats", {})
            return True
        except (httpx.HTTPError, RuntimeError):
            return False

    def close(self) -> None:
        self.http.close()
