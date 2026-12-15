# grounded-rag

Ask questions about a company's internal documents and get answers that cite the exact
passage they came from, with every citation checked before the answer is returned.

> **Status:** milestone 1 of 6 (ingestion and chunking). Search is dense-only for now;
> hybrid search, answers and citation checks land in the next milestones.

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
| `POST` | `/search` | Retrieve the best passages for a query. |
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

Tests run fully offline: they use an in-memory Qdrant and a deterministic hashing embedder.

## Roadmap

- [x] 1. Ingestion (Markdown, HTML, PDF), structure-aware chunking, Qdrant indexing
- [ ] 2. Hybrid retrieval: dense vectors + BM25, Reciprocal Rank Fusion, cross-encoder reranking
- [ ] 3. Grounded answers with verified citations (Ollama, OpenAI, Anthropic), streaming
- [ ] 4. Evaluation set: retrieval recall/MRR, answer faithfulness, citation accuracy in CI
- [ ] 5. Load tests (Locust) with measured latency and throughput
- [ ] 6. Architecture diagram and final docs

## License

MIT
