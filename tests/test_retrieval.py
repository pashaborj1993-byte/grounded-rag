import pytest
from qdrant_client import QdrantClient

from grounded_rag.embeddings import HashingEmbedder
from grounded_rag.ingest.chunker import ChunkerConfig
from grounded_rag.ingest.loaders import load_path
from grounded_rag.ingest.pipeline import Ingestor
from grounded_rag.retrieval.bm25 import BM25Encoder, term_id, tokenize
from grounded_rag.retrieval.hybrid import HybridRetriever, rrf_fuse
from grounded_rag.retrieval.rerank import LexicalReranker
from grounded_rag.store.qdrant_store import ChunkStore, SchemaMismatch
from tests.conftest import SAMPLE_DOCS


def test_tokenize_drops_stopwords_and_stems():
    assert tokenize("What are the rate limits for webhooks?") == ["rate", "limit", "webhook"]
    assert tokenize("SEV2 incidents") == ["sev2", "incident"]
    assert tokenize("policies") == ["policy"]


def test_bm25_document_weights_saturate_and_normalise_length():
    enc = BM25Encoder(avg_doc_len=10)
    once = enc.encode_document("hotel")
    many = enc.encode_document("hotel " * 50)
    assert many.values[0] > once.values[0]
    assert many.values[0] < enc.k1 + 1  # saturation ceiling
    short = enc.encode_document("hotel limit")
    long = enc.encode_document("hotel limit " + "filler " * 40)
    i = short.indices.index(term_id("hotel"))
    j = long.indices.index(term_id("hotel"))
    assert short.values[i] > long.values[j]


def test_bm25_query_is_binary():
    q = BM25Encoder().encode_query("limit limit hotel")
    assert sorted(q.values) == [1.0, 1.0]


def test_rrf_rewards_agreement():
    fused = rrf_fuse({"dense": ["a", "b", "c"], "sparse": ["c", "a", "d"]}, k=60)
    assert fused["a"] > fused["c"] > fused["b"] > fused["d"]
    assert set(fused) == {"a", "b", "c", "d"}


@pytest.fixture(scope="module")
def retriever():
    store = ChunkStore(QdrantClient(location=":memory:"), "t", 384)
    store.ensure_collection()
    emb = HashingEmbedder()
    bm25 = BM25Encoder()
    ing = Ingestor(store, emb, ChunkerConfig(), bm25)
    for p in sorted(SAMPLE_DOCS.rglob("*.*")):
        ing.ingest(load_path(p, SAMPLE_DOCS))
    return HybridRetriever(store, emb, bm25, LexicalReranker())


@pytest.mark.parametrize(
    "query,source,heading",
    [
        ("Which header carries the API key?", "product/tracking-api-faq.md", "Authentication"),
        ("SEV2 acknowledge window", "engineering/on-call-runbook.md", "Severity levels"),
        (
            "How long was the route optimiser down?",
            "engineering/postmortem-2026-09-routing-outage.html",
            "Summary",
        ),
        ("hotel limit Zurich", "finance/expense-policy.md", "Travel"),
    ],
)
def test_keyword_queries_find_the_right_section(retriever, query, source, heading):
    top = retriever.retrieve(query, 3).hits[0].chunk
    assert top.source == source
    assert heading in top.heading_path


def test_modes_and_explanations(retriever):
    q = "X-Helio-Signature HMAC"
    sparse = retriever.retrieve(q, 5, mode="sparse", rerank=False)
    assert all(h.dense_rank is None and h.sparse_rank is not None for h in sparse.hits)
    hybrid = retriever.retrieve(q, 5)
    assert hybrid.hits[0].rerank_score is not None
    assert {"encode", "search", "rerank", "total"} <= set(hybrid.timings_ms)
    assert "Webhooks" in hybrid.hits[0].chunk.heading_path


def test_source_filter(retriever):
    res = retriever.retrieve("limit", 10, sources=["finance/expense-policy.md"])
    assert res.hits and {h.chunk.source for h in res.hits} == {"finance/expense-policy.md"}


def test_schema_mismatch_is_detected():
    client = QdrantClient(location=":memory:")
    ChunkStore(client, "c", 384).ensure_collection()
    with pytest.raises(SchemaMismatch):
        ChunkStore(client, "c", 768).ensure_collection()


def test_adaptive_rerank_skips_when_retrievers_agree(retriever):
    retriever.skip_on_agreement = True
    try:
        res = retriever.retrieve("X-Helio-Signature HMAC-SHA256 webhook signing secret", 3)
        top = res.hits[0]
        if top.dense_rank == 1 and top.sparse_rank == 1:
            assert not res.reranked and top.rerank_score is None
        assert "rerank" not in res.timings_ms or res.reranked
    finally:
        retriever.skip_on_agreement = False


def test_concurrent_create_race_is_tolerated(monkeypatch):
    client = QdrantClient(location=":memory:")
    first = ChunkStore(client, "race", 384)
    first.ensure_collection()
    second = ChunkStore(client, "race", 384)
    # Simulate losing the race: the existence check ran before the other worker created it.
    monkeypatch.setattr(client, "collection_exists", lambda name: second._created_check(name))
    calls = iter([False, True])
    second._created_check = lambda name: next(calls)
    second.ensure_collection()
