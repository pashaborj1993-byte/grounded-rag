"""Every store must behave the same; Pinecone runs against a fake of its REST API."""

import json

import httpx
import pytest

from grounded_rag.config import Settings
from grounded_rag.embeddings import HashingEmbedder
from grounded_rag.ingest.chunker import ChunkerConfig
from grounded_rag.ingest.loaders import load_bytes, load_path
from grounded_rag.ingest.pipeline import Ingestor
from grounded_rag.retrieval.bm25 import BM25Encoder
from grounded_rag.retrieval.hybrid import HybridRetriever
from grounded_rag.retrieval.rerank import LexicalReranker
from grounded_rag.store import build_store
from grounded_rag.store.chroma_store import ChromaStore
from grounded_rag.store.errors import SchemaMismatch
from grounded_rag.store.pinecone_store import API_VERSION, PineconeStore
from tests.conftest import SAMPLE_DOCS

DIM = 384


class FakePinecone:
    """The endpoints the adapter uses, with the documented request and response shapes."""

    def __init__(self) -> None:
        self.rows: dict[str, dict] = {}

    def _match(self, metadata: dict, flt: dict) -> bool:
        ops = {"$eq": lambda have, want: have == want, "$in": lambda have, want: have in want}
        return all(
            ops[op](metadata[key], want) for key, cond in flt.items() for op, want in cond.items()
        )

    def __call__(self, req: httpx.Request) -> httpx.Response:
        assert req.headers["api-key"] == "pc-test"
        assert req.headers["x-pinecone-api-version"] == API_VERSION
        path = req.url.path
        if path == "/vectors/fetch":
            ids = req.url.params.get_list("ids")
            return httpx.Response(200, json={"vectors": {i: self.rows[i] for i in ids}})
        body = json.loads(req.content)
        if path == "/describe_index_stats":
            return httpx.Response(200, json={"dimension": DIM, "totalVectorCount": len(self.rows)})
        assert body["namespace"] == "docs"
        if path == "/vectors/upsert":
            for v in body["vectors"]:
                assert all(isinstance(x, str | int) for x in v["metadata"].values())
                self.rows[v["id"]] = v
            return httpx.Response(200, json={"upsertedCount": len(body["vectors"])})
        if path == "/vectors/delete":
            for i in body["ids"]:
                self.rows.pop(i, None)
            return httpx.Response(200, json={})
        rows = [r for r in self.rows.values() if self._match(r["metadata"], body.get("filter", {}))]
        if path == "/vectors/fetch_by_metadata":
            # Two rows a page, to exercise pagination.
            start = int(body.get("paginationToken", 0))
            page = {"vectors": {r["id"]: r for r in rows[start : start + 2]}}
            if start + 2 < len(rows):
                page["pagination"] = {"next": str(start + 2)}
            return httpx.Response(200, json=page)
        assert path == "/query"
        scored = [
            {
                "id": r["id"],
                "score": sum(a * b for a, b in zip(r["values"], body["vector"], strict=True)),
            }
            for r in rows
        ]
        scored.sort(key=lambda m: -m["score"])
        return httpx.Response(200, json={"matches": scored[: body["topK"]]})


def pinecone(dim: int = DIM) -> PineconeStore:
    http = httpx.Client(
        base_url="https://index.example",
        headers={"Api-Key": "pc-test", "X-Pinecone-Api-Version": API_VERSION},
        transport=httpx.MockTransport(FakePinecone()),
    )
    return PineconeStore(http, "docs", dim)


@pytest.fixture(params=["qdrant", "chroma", "pinecone"])
def store(request, tmp_path):
    if request.param == "pinecone":
        s = pinecone()
    else:
        s = build_store(
            Settings(
                store=request.param,
                qdrant_path=":memory:",
                qdrant_url=None,
                chroma_path=str(tmp_path),
            ),
            DIM,
        )
    yield s
    s.close()


def _ingestor(store) -> Ingestor:
    return Ingestor(store, HashingEmbedder(), ChunkerConfig(), BM25Encoder())


def _retriever(store) -> HybridRetriever:
    return HybridRetriever(store, HashingEmbedder(), BM25Encoder(), LexicalReranker())


def test_ingest_search_filter_list_delete(store):
    ing = _ingestor(store)
    results = [ing.ingest(load_path(p, SAMPLE_DOCS)) for p in sorted(SAMPLE_DOCS.rglob("*.*"))]
    assert store.ping()
    listed = {d["doc_id"]: d["chunks"] for d in store.list_documents()}
    assert listed == {r.doc_id: r.chunks for r in results}

    r = _retriever(store)
    top = r.retrieve("nightly hotel limit in Zurich", 3).hits[0].chunk
    assert top.source == "finance/expense-policy.md" and "Hotels" in top.heading_path
    only = r.retrieve("limit", 10, sources=["product/tracking-api-faq.md"]).hits
    assert only and {h.chunk.source for h in only} == {"product/tracking-api-faq.md"}

    gone = results[0]
    assert store.delete_doc(gone.doc_id) == gone.chunks
    assert store.delete_doc(gone.doc_id) == 0
    left = r.retrieve("on-call SEV1 page", 30).hits
    assert left and all(h.chunk.doc_id != gone.doc_id for h in left)


def test_replacing_a_document_drops_its_old_chunks(store):
    ing = _ingestor(store)
    old = b"# A\n\n## One\n" + b"The old rule applies here. " * 200
    assert ing.ingest(load_bytes(old, "a.md")).replaced is False
    second = ing.ingest(load_bytes(b"# A\n\n## One\nThe new rule applies.", "a.md"))
    assert second.replaced is True
    assert [d["chunks"] for d in store.list_documents()] == [1]
    assert all("old" not in h.chunk.text for h in _retriever(store).retrieve("old rule", 9).hits)


def test_empty_store_returns_nothing(store):
    assert _retriever(store).retrieve("anything", 5).hits == []


def test_chroma_scores_bm25_like_qdrant(tmp_path):
    stores = [
        build_store(Settings(store="qdrant", qdrant_path=":memory:", qdrant_url=None), DIM),
        ChromaStore(str(tmp_path), "docs", DIM),
    ]
    for s in stores:
        for p in sorted(SAMPLE_DOCS.rglob("*.*")):
            _ingestor(s).ingest(load_path(p, SAMPLE_DOCS))
    for q in ["SEV2 acknowledge window", "how are webhooks signed", "paid time off days"]:
        vec = BM25Encoder().encode_query(q)
        qdrant, chroma = (
            [score for _, score in s.hybrid_candidates(None, vec, 10)[1]] for s in stores
        )
        assert qdrant and qdrant == pytest.approx(chroma, abs=2e-3)


def test_chroma_survives_a_restart(tmp_path):
    first = ChromaStore(str(tmp_path), "docs", DIM)
    _ingestor(first).ingest(load_path(SAMPLE_DOCS / "finance" / "expense-policy.md", SAMPLE_DOCS))
    before = _retriever(first).retrieve("hotel limit Zurich", 3, mode="sparse")
    first.close()
    second = ChromaStore(str(tmp_path), "docs", DIM)
    after = _retriever(second).retrieve("hotel limit Zurich", 3, mode="sparse")
    assert [h.chunk for h in after.hits] == [h.chunk for h in before.hits] != []
    with pytest.raises(SchemaMismatch):
        ChromaStore(str(tmp_path), "docs", 768)


def test_pinecone_rejects_wrong_dimension_and_missing_key():
    with pytest.raises(SchemaMismatch, match="384"):
        pinecone(dim=768)
    with pytest.raises(ValueError, match="RAG_PINECONE_API_KEY"):
        build_store(Settings(store="pinecone"), DIM)
