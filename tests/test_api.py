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
    assert "250 EUR" in body["citations"][0]["quote"]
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
