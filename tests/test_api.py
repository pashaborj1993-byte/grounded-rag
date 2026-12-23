from fastapi.testclient import TestClient

from grounded_rag.api import create_app
from tests.conftest import SAMPLE_DOCS, make_pdf


def _upload(client, *paths):
    files = [("files", (p.name, p.read_bytes())) for p in paths]
    return client.post("/documents", files=files)


def test_health(client):
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/readyz").status_code == 200


def test_ingest_list_search_delete(client):
    paths = sorted(SAMPLE_DOCS.rglob("*.*"))
    r = _upload(client, *paths)
    assert r.status_code == 201, r.text
    results = r.json()
    assert len(results) == len(paths)
    assert all(x["chunks"] > 0 and not x["replaced"] for x in results)

    docs = client.get("/documents").json()
    assert len(docs) == len(paths)

    q = {"query": "nightly hotel limit in London and Paris", "top_k": 3}
    hits = client.post("/search", json=q).json()["hits"]
    assert hits[0]["chunk"]["source"] == "expense-policy.md"
    assert hits[0]["chunk"]["heading_path"] == ["Travel", "Hotels"]

    doc_id = results[0]["doc_id"]
    assert client.delete(f"/documents/{doc_id}").status_code == 200
    assert client.delete(f"/documents/{doc_id}").status_code == 404
    assert len(client.get("/documents").json()) == len(paths) - 1


def test_reingest_replaces_without_duplicates(client):
    path = SAMPLE_DOCS / "finance" / "expense-policy.md"
    first = _upload(client, path).json()[0]
    second = _upload(client, path).json()[0]
    assert second["replaced"] is True
    docs = client.get("/documents").json()
    assert len(docs) == 1 and docs[0]["chunks"] == first["chunks"]


def test_reingest_changed_file_drops_stale_chunks(client):
    client.post("/documents", files=[("files", ("a.md", b"# A\n\n## One\n" + b"old text. " * 60))])
    client.post("/documents", files=[("files", ("a.md", b"# A\n\n## One\nnew text only here."))])
    docs = client.get("/documents").json()
    assert docs[0]["chunks"] == 1
    hit = client.post("/search", json={"query": "old text", "top_k": 5}).json()["hits"]
    assert all("old text" not in h["chunk"]["text"] for h in hit)


def test_pdf_upload(client):
    pdf = make_pdf(["Quarterly revenue grew."])
    r = client.post("/documents", files=[("files", ("r.pdf", pdf))])
    assert r.status_code == 201
    hit = client.post("/search", json={"query": "revenue", "top_k": 1}).json()["hits"][0]
    assert hit["chunk"]["page"] == 1


def test_rejects_bad_uploads(client):
    assert client.post("/documents", files=[("files", ("x.png", b"..."))]).status_code == 415
    assert client.post("/documents", files=[("files", ("x.pdf", b"not a pdf"))]).status_code == 422


def test_preview_does_not_store(client):
    p = SAMPLE_DOCS / "hr" / "employee-handbook.md"
    chunks = client.post("/chunks/preview", files={"file": (p.name, p.read_bytes())}).json()
    assert len(chunks) > 3
    assert client.get("/documents").json() == []


def _ingest_all(client):
    paths = sorted(SAMPLE_DOCS.rglob("*.*"))
    assert _upload(client, *paths).status_code == 201


def test_ask_returns_verified_citations(client):
    _ingest_all(client)
    r = client.post("/ask", json={"question": "What is the nightly hotel limit in Zurich?"})
    body = r.json()
    assert r.status_code == 200, body
    assert not body["abstained"] and body["grounded"]
    assert "250 EUR" in body["answer"]
    assert body["citations"][0]["source"] == "expense-policy.md"
    c = body["citations"][0]
    assert "250 EUR" in c["quote"]
    assert " ".join(c["chunk_text"][c["char_start"] : c["char_end"]].split()) == c["quote"]
    original = (SAMPLE_DOCS / "finance" / "expense-policy.md").read_text().split("\n")
    assert " ".join(original[c["line_start"] - 1 : c["line_end"]]).startswith(c["quote"][:40])
    assert {"retrieval", "generation", "verify", "total"} <= set(body["timings_ms"])


def test_ask_abstains_on_empty_index(client):
    body = client.post("/ask", json={"question": "Anything?"}).json()
    assert body["abstained"] and body["abstain_reason"] == "no matching passages"


def test_ask_abstains_when_documents_do_not_cover_it(client):
    _ingest_all(client)
    body = client.post("/ask", json={"question": "Who won the 1998 football world cup?"}).json()
    assert body["abstained"] and not body["grounded"]


def test_ask_stream_events(client):
    _ingest_all(client)
    with client.stream(
        "POST", "/ask/stream", json={"question": "How long is primary parental leave?"}
    ) as r:
        text = "".join(r.iter_text())
    events = [block.split("\n")[0].removeprefix("event: ") for block in text.strip().split("\n\n")]
    assert events[0] == "sources" and events[-1] == "final" and "token" in events
    final = text.strip().split("\n\n")[-1].split("data: ", 1)[1]
    import json

    assert "20 weeks" in json.loads(final)["answer"]


def test_api_key_protects_data_but_not_health(settings):
    locked = settings.model_copy(update={"api_key": "s3cret"})
    with TestClient(create_app(locked)) as c:
        assert c.get("/healthz").status_code == 200
        assert c.get("/").status_code == 200
        for method, path in [
            ("GET", "/documents"),
            ("DELETE", "/documents/x"),
            ("POST", "/documents"),
            ("POST", "/chunks/preview"),
            ("POST", "/search"),
            ("POST", "/ask"),
            ("POST", "/ask/stream"),
        ]:
            assert c.request(method, path).status_code == 401, path
        assert c.get("/documents", headers={"Authorization": "Bearer nope"}).status_code == 401
        assert c.get("/documents", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_redaction_happens_before_anything_is_stored(settings):
    with TestClient(create_app(settings.model_copy(update={"redact_pii": True}))) as c:
        body = b"# Contact\n\nThe contact for refunds is anna@firma.example, office Zurich."
        c.post("/documents", files=[("files", ("c.md", body))])
        hit = c.post("/search", json={"query": "contact for refunds"}).json()["hits"][0]
        assert "[EMAIL]" in hit["chunk"]["text"] and "anna@" not in str(hit)


def test_ask_scores_relevance_even_when_the_reranker_is_skipped(client):
    _ingest_all(client)
    q = "X-Helio-Signature HMAC-SHA256 webhook signing secret"
    assert client.post("/search", json={"query": q}).json()["hits"][0]["rerank_score"] is None
    assert client.post("/ask", json={"question": q}).json()["top_relevance"] is not None
