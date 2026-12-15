# grounded-rag

Ask questions about a company's internal documents and get answers that cite the exact
passage they came from, with every citation checked before the answer is returned.

> **Status:** milestone 2 of 6 (hybrid search). Answers and citation checks land in the
> next milestones.

## Quick start

```bash
make up        # Qdrant + API on http://localhost:8000 (docs at /docs)
make ingest    # load ./sample_docs (a fictional company's handbook, policies, runbooks)
curl -s localhost:8000/search -H 'content-type: application/json' \
  -d '{"query": "How many days of paid time off do I get?", "top_k": 3}'
```

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/documents` | Upload one or more files (`.md`, `.txt`, `.html`, `.pdf`). Re-uploading a file replaces it. |
| `GET` | `/documents` | List indexed documents with chunk counts. |
| `DELETE` | `/documents/{doc_id}` | Remove a document and its chunks. |
| `POST` | `/chunks/preview` | Show how a file would be chunked, without storing it. |
| `POST` | `/search` | Hybrid retrieval. Options: `mode` (`hybrid`, `dense`, `sparse`), `rerank`, `sources` filter. Returns per-stage ranks and timings. |
| `GET` | `/healthz`, `/readyz` | Liveness, and readiness (vector store reachable). |

## Chunking strategy

Chunk boundaries decide what the retriever can find and how precise a citation can be,
so the chunker follows the document's own structure instead of cutting every N characters:

1. **Never cross a heading.** Each chunk belongs to one section, so its citation is
   `document > heading path > page`.
2. **Pack whole paragraphs** up to 350 tokens.
3. **Split long paragraphs on sentences**, and only fall back to words for a single
   enormous sentence.
4. **Overlap by whole sentences** (about 50 tokens), so a fact on a boundary is in both chunks.
5. **Merge tiny sections** (under 30 tokens) into their neighbour, keeping their heading inline.
6. **Embed with a breadcrumb.** The text that gets embedded starts with
   `Title > Section > Subsection`, so a chunk that says "the limit is 180 EUR" is still
   found by a question about hotels.

Re-ingesting a file writes the new chunks first and then deletes the stale ones, so
searches never see a half-indexed document.

## Retrieval

```
query ─┬─> embed ──> Qdrant dense search (top 30) ──┐
       │                                             ├─> Reciprocal Rank Fusion ─> cross-encoder rerank (top 20) ─> top k
       └─> BM25 ──> Qdrant sparse search (top 30) ───┘
```

- **Dense vectors** (bge-small) match meaning: "vacation days" finds "paid time off".
- **BM25** matches exact tokens that embeddings blur: `SEV2`, `X-Helio-Key`, `429`.
  Term weights are stored as a Qdrant sparse vector and Qdrant applies IDF at query time,
  so BM25 stays correct as documents change, with no vocabulary to keep in sync.
- Both searches go to Qdrant in **one batched round trip**.
- **Reciprocal Rank Fusion** merges the two lists by rank (`1 / (60 + rank)`), so the
  different score scales never need tuning.
- A **cross-encoder** (ms-marco-MiniLM-L-6) reads the query and each candidate together
  and re-orders the top 20. It is the most accurate stage and the most expensive one, so
  it only sees the shortlist.

Every hit reports its `dense_rank`, `sparse_rank`, `rrf_score` and `rerank_score`, and
the response includes a `Server-Timing` header, so you can see why a passage ranked where
it did and where the time went.

## Design choices

- **Qdrant** over ChromaDB: it runs as its own scalable server, supports dense and sparse
  vectors in one collection (needed for hybrid search), and filters on payload efficiently.
- **FastEmbed (ONNX) on CPU** for embeddings: no PyTorch, no GPU, no API key. The model is
  baked into the Docker image, so containers start fast and work offline.
- **Stateless API**: all state lives in Qdrant, so you scale by running more API containers
  behind a load balancer. One uvicorn worker per container.

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
make test lint
```

Tests run fully offline: they use an in-memory Qdrant, a deterministic hashing embedder
and a lexical stand-in for the reranker. CI also builds the Docker image and runs a smoke
test with the real models against a real Qdrant.

## Roadmap

- [x] 1. Ingestion (Markdown, HTML, PDF), structure-aware chunking, Qdrant indexing
- [x] 2. Hybrid retrieval: dense vectors + BM25, Reciprocal Rank Fusion, cross-encoder reranking
- [ ] 3. Grounded answers with verified citations (Ollama, OpenAI, Anthropic), streaming
- [ ] 4. Evaluation set: retrieval recall/MRR, answer faithfulness, citation accuracy in CI
- [ ] 5. Load tests (Locust) with measured latency and throughput
- [ ] 6. Architecture diagram and final docs

## License

MIT
