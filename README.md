# grounded-rag

[![CI](https://github.com/pashaborj1993-byte/grounded-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/pashaborj1993-byte/grounded-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Ask questions about a company's internal documents and get answers that cite the exact
passage they came from, with every citation checked before the answer is returned.

- **Hybrid retrieval:** dense vectors + BM25 in Qdrant, Reciprocal Rank Fusion, and a
  cross-encoder reranker that only runs when the two retrievers disagree.
- **Verified citations:** every sentence must cite a source, and every number in it must
  appear in that source. Unsupported sentences are removed; with nothing left, it says
  "I don't know".
- **Any model:** Ollama (local, free), OpenAI or any OpenAI-compatible gateway,
  Anthropic, or a no-model extractive mode that works with zero setup.
- **Measured, not claimed:** a 68-question evaluation set and Locust load tests run in
  CI on every push. [Results below.](#results)
- **Built for load:** stateless API, bounded inference queue with `503 Retry-After`
  shedding, Prometheus `/metrics`, one-command Docker setup.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        F[Markdown / HTML / PDF] --> L[Loaders<br/>keep headings + pages]
        L --> C[Structure-aware chunker<br/>350 tokens, sentence overlap]
        C --> E1[bge-small embeddings]
        C --> B1[BM25 term weights]
    end
    E1 --> Q[(Qdrant<br/>dense + sparse vectors<br/>IDF at query time)]
    B1 --> Q

    subgraph Ask
        U[Question] --> G{Inference gate<br/>bounded queue}
        G -- full --> X[503 + Retry-After]
        G --> E2[embed + BM25 encode]
        E2 --> Q
        Q -- "top 30 ids each, one gRPC round trip" --> R[Reciprocal Rank Fusion]
        R --> A{dense and BM25<br/>agree on #1?}
        A -- no --> RR[Cross-encoder rerank<br/>top 10]
        A -- yes --> T
        RR --> T{Best passage<br/>relevant enough?}
        T -- no --> IDK["I don't know<br/>(no LLM call)"]
        T -- yes --> LLM[LLM: Ollama / OpenAI /<br/>Anthropic / extractive]
        LLM --> V[Citation verifier<br/>numbers + terms per claim]
        V --> OUT[Answer + checked citations<br/>+ quotes + timings]
    end
```

The API keeps no state between requests: all data lives in Qdrant, so you scale by
adding API containers behind a load balancer.

## Quick start

```bash
make up        # Qdrant + API on http://localhost:8000 (docs at /docs)
make ingest    # load ./sample_docs (a fictional company's handbook, policies, runbooks)
make test      # 74 offline tests
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What is the nightly hotel limit in Zurich?"}'
```

`make up` needs no model or API key: answers come from an extractive fallback that
quotes the best sentences. For generated answers, use `make up-ollama` (local, free), or
set `RAG_LLM_PROVIDER=openai` or `anthropic` and the key in `.env` (see `.env.example`).
The `openai` provider also works with any OpenAI-compatible gateway via
`RAG_OPENAI_BASE_URL`.

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/documents` | Upload one or more files (`.md`, `.txt`, `.html`, `.pdf`). Re-uploading a file replaces it. |
| `GET` | `/documents` | List indexed documents with chunk counts. |
| `DELETE` | `/documents/{doc_id}` | Remove a document and its chunks. |
| `POST` | `/chunks/preview` | Show how a file would be chunked, without storing it. |
| `POST` | `/ask` | Answer a question with verified citations (see below). |
| `POST` | `/ask/stream` | Same, as server-sent events: `sources`, `token`s, then the verified `final` answer. |
| `POST` | `/search` | Hybrid retrieval. Options: `mode` (`hybrid`, `dense`, `sparse`), `rerank`, `sources` filter. Returns per-stage ranks and timings. |
| `GET` | `/healthz`, `/readyz` | Liveness, and readiness (vector store reachable). |
| `GET` | `/metrics` | Prometheus: inference slots in use, queue depth, requests shed. |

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
       │                                             ├─> RRF ─> (disagree?) cross-encoder rerank top 10 ─> top k
       └─> BM25 ──> Qdrant sparse search (top 30) ───┘
```

- **Dense vectors** (bge-small) match meaning: "vacation days" finds "paid time off".
- **BM25** matches exact tokens that embeddings blur: `SEV2`, `X-Helio-Key`, `429`.
  Term weights are stored as a Qdrant sparse vector and Qdrant applies IDF at query time,
  so BM25 stays correct as documents change, with no vocabulary to keep in sync.
- Both searches go to Qdrant in **one batched gRPC round trip** and return ids only;
  chunk text is fetched just for the shortlist.
- **Reciprocal Rank Fusion** merges the two lists by rank (`1 / (60 + rank)`), so the
  different score scales never need tuning.
- A **cross-encoder** (ms-marco-MiniLM-L-6) reads the query and each candidate together
  and re-orders the top 10. It is the most accurate stage and by far the most expensive
  (~150 ms on CPU vs ~8 ms for everything else), so it is **adaptive**: when dense and
  BM25 independently put the same passage first, the reranker is skipped. On the eval
  set that skips 88% of reranks for one point of recall@1 (0.98 to 0.97).

Every hit reports its `dense_rank`, `sparse_rank`, `rrf_score` and `rerank_score`, and
the response includes a `Server-Timing` header, so you can see why a passage ranked where
it did and where the time went.

## Answers and citation checks

1. Retrieve the 6 best passages. If the best reranked passage is barely relevant,
   **answer "I don't know" without calling the model** (cheaper, and no chance to
   hallucinate).
2. The model gets numbered sources and must cite one after every factual sentence, or
   reply exactly "I don't know based on the provided documents."
3. Each sentence is checked against the sources it cites:
   - it must cite something, and only sources that exist;
   - **every number in the sentence must appear in the cited passage** (`1,500` and
     `1500` count as the same), which catches the most harmful hallucinations;
   - most of its content words must appear in the cited passage.
   Set `RAG_VERIFIER=llm` to have the model judge each claim instead; if the judge's
   reply can't be parsed, it falls back to the rule-based check, never to "supported".
4. Unsupported sentences are removed from the answer (the original is returned as
   `raw_answer`). If nothing survives, the answer becomes "I don't know".

Example response (trimmed):

```json
{
  "answer": "The nightly hotel limit is 250 EUR in London, Paris, Zurich and New York [1].",
  "grounded": true,
  "citations": [{
    "n": 1,
    "label": "Expense and Travel Policy > Travel > Hotels (finance/expense-policy.md)",
    "quote": "The nightly hotel limit is 180 EUR in most cities and 250 EUR in London, Paris, Zurich and New York."
  }],
  "claims": [{"text": "...", "citations": [1], "supported": true, "reason": "terms and numbers found in source"}],
  "timings_ms": {"retrieval": 41.2, "generation": 812.5, "verify": 0.4, "total": 855.0}
}
```

## Design choices

- **Qdrant** over ChromaDB: it runs as its own scalable server, supports dense and sparse
  vectors in one collection (needed for hybrid search), and filters on payload efficiently.
- **FastEmbed (ONNX) on CPU** for embeddings: no PyTorch, no GPU, no API key. The model is
  baked into the Docker image, so containers start fast and work offline.
- **Stateless API**: all state lives in Qdrant, so you scale by running more API containers
  behind a load balancer.
- **Backpressure instead of meltdown**: model inference runs in a fixed number of slots
  (cores / workers). Up to 256 requests wait for a slot for at most 5 s; beyond that the
  API answers `503` with `Retry-After` at once. Accepted requests keep a bounded latency,
  and the shed rate and queue depth in `/metrics` are the autoscaling signal.
- **One ONNX thread per request**, one request per core: under load this beats several
  multi-threaded inferences fighting over the same cores.
- **Two uvicorn workers per container**, because request handling itself is Python and
  bound to one core per process.

## Results

All numbers come from CI on GitHub's standard runner (4 vCPU, no GPU). Re-run them with
`grounded-rag-eval` and `loadtest/run.sh`.

### Retrieval quality

60 answerable questions over the sample documents. A hit means the right document **and**
the right section.

| Stage | Recall@1 | Recall@5 | MRR | Reranker runs | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| Dense only (bge-small) | 0.90 | 1.00 | 0.94 | - | 8 | 13 |
| BM25 only | 0.93 | 1.00 | 0.96 | - | 0.3 | 0.4 |
| Hybrid (RRF) | 0.93 | 1.00 | 0.96 | - | 8 | 9 |
| Hybrid + rerank top 20 | **0.98** | 1.00 | **0.99** | 100% | 306 | 327 |
| Hybrid + rerank top 10 | **0.98** | 1.00 | **0.99** | 100% | 156 | 215 |
| **Hybrid + adaptive rerank top 10 (default)** | 0.97 | 1.00 | 0.98 | 12% | **8** | 155 |

Latency is one query at a time, retrieval only. Hybrid beats either retriever alone, the
reranker adds 5 points of top-1 accuracy, and the adaptive rule keeps almost all of that
gain for an eighth of the cost.

### Answer quality

68 questions, including 8 the documents do not cover. Generated with the no-model
extractive mode, so these numbers measure the pipeline (retrieval, citation checks,
abstention) rather than an LLM. Plug in a real model with `RAG_LLM_PROVIDER`.

| Metric | Score |
|---|---|
| Correct (answer contains the expected facts) | 0.90 |
| Claims supported by their citations | 1.00 |
| Cites the right document | 0.96 |
| Says "I don't know" when the docs don't cover it | 0.50 |
| Says "I don't know" when the docs do cover it | 0.07 |

The extractive mode says "I don't know" for half of the uncovered questions; with an LLM
the prompt and `RAG_MIN_RELEVANCE` do this job. The eval prints the relevance scores to
calibrate that threshold: covered questions score at least 0.94 (10th percentile), and the
highest uncovered one scores 0.77.

### Load

One API container (2 workers) and Qdrant on one 4-vCPU machine, which also runs the
load generator. Each row is a 60-second run; `/search` and `/ask` traffic mixed 3:1.

| Profile | Concurrent clients | Questions/s | p50 ms | p95 ms | p99 ms | Shed |
|---|---|---|---|---|---|---|
| Adaptive rerank (default) | 10 | 61 | 75 | 445 | 640 | 0% |
| Adaptive rerank (default) | 50 | 58 | 810 | 1,450 | 1,700 | 0% |
| Adaptive rerank (default) | 100 | 57 | 1,700 | 2,600 | 3,150 | 0% |
| No rerank (`RAG_RERANKER=none`) | 10 | 218 | 55 | 69 | 76 | 0% |
| No rerank (`RAG_RERANKER=none`) | 50 | 238 | 305 | 350 | 385 | 0% |
| No rerank (`RAG_RERANKER=none`) | 100 | 238 | 430 | 490 | 530 | 0% |

Server-side compute per question: 16 ms median in both profiles; the reranked minority
takes ~330 ms under load. Everything above that in the table is time spent waiting for a
free core.

How to read this:
- **Closed loop is a stress test.** Each simulated user fires the next question the
  moment the last one returns. 100 such users is roughly the traffic of thousands of
  people who ask a question every minute or two.
- **Throughput is bounded by the reranker on CPU.** Without it, one 4-core instance
  handles about 240 questions a second and stays under 350 ms at p95 with 50 clients
  firing nonstop, for 4 points less top-1 accuracy (0.93 vs 0.97). Choose per deployment
  with `RAG_RERANKER`.
- **Overload is handled, not hidden:** past capacity, requests are shed quickly with
  `503 Retry-After` instead of piling up until everything times out.
- **To serve more**, add API containers (stateless), or put the reranker on a GPU.
- The LLM call is not included: with a hosted model it adds 0.5 to 2 s per answer, and it
  waits on the network, not the CPU, so it doesn't reduce throughput.

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
make test lint
```

Tests run fully offline: they use an in-memory Qdrant, a deterministic hashing embedder
and a lexical stand-in for the reranker. The offline evaluation also runs as a test with
**quality gates** (recall, MRR, correctness, faithfulness, citation accuracy), so a change
that makes answers worse fails CI.

CI jobs: lint + tests (Python 3.11 and 3.12), evaluation with the real models, Docker
build with an end-to-end smoke test against real Qdrant, and the load test.

## Project layout

```
src/grounded_rag/
  ingest/       loaders (md, html, pdf), chunker, ingestion pipeline
  retrieval/    bm25 sparse encoder, hybrid retriever + RRF, cross-encoder reranker
  generation/   LLM providers, prompt, citation verifier, answer pipeline
  store/        Qdrant collection (dense + sparse), batched search
  gate.py       bounded inference queue (backpressure)
  api.py        FastAPI app
  evaluate.py   evaluation runner and quality gates
eval/           68-question evaluation set
loadtest/       Locust scenario, runner and summary
sample_docs/    fictional company documents used by tests, eval and the demo
```

## Roadmap

- [x] 1. Ingestion (Markdown, HTML, PDF), structure-aware chunking, Qdrant indexing
- [x] 2. Hybrid retrieval: dense vectors + BM25, Reciprocal Rank Fusion, cross-encoder reranking
- [x] 3. Grounded answers with verified citations (Ollama, OpenAI, Anthropic), streaming
- [x] 4. Evaluation set: retrieval recall/MRR, answer faithfulness, citation accuracy in CI
- [x] 5. Load tests (Locust) with measured latency and throughput, backpressure
- [x] 6. Architecture diagram and final docs

Ideas for later: a GPU reranker image, a query-result cache, multi-tenant document
filters, and incremental ingestion from S3 or Confluence.

## License

MIT
