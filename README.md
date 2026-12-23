# grounded-rag

[![CI](https://github.com/pashaborj1993-byte/grounded-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/pashaborj1993-byte/grounded-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Ask questions about a company's internal documents and get answers that point to the exact
lines they came from, or an honest "I don't know".

A RAG demo is easy; the hard part is knowing when its answer is wrong. This service checks
every sentence against the passage it cites before returning it, and ships the test sets
that measure how often that check, the retrieval and the refusals fail.

- **Citations you can open:** each one gives the file, the line range and the quote. The
  evaluation opens the original files and confirms the quote is on those lines.
- **A citation checker with a measured blind spot:** it removes sentences with a wrong
  number, a wrong unit, a flipped "not" or no source. [What it misses](#citation-checker)
  is in the table too.
- **Refusals tested on hard cases:** 40 of the 100 questions have no answer in the
  documents, and 32 of those ask about a topic the documents do cover.
- **Hybrid retrieval:** dense vectors + BM25, Reciprocal Rank Fusion, and a cross-encoder
  that only runs when the two retrievers disagree.
- **Runs anywhere:** ChromaDB on a laptop without Docker, or Qdrant with Docker Compose.
  Ollama, OpenAI, Anthropic, or no model at all.

![The demo page: an answer about hotel limits with the cited sentence highlighted in its source passage and line numbers, and a refused off-topic question](docs/demo.png)

## Try it

Without Docker, needs Python 3.11 or newer:

```bash
make demo      # installs, indexes ./sample_docs into ChromaDB, serves http://localhost:8000
```

With Docker, using Qdrant:

```bash
make up        # Qdrant + API on http://localhost:8000 (API docs at /docs)
make ingest    # load ./sample_docs (a fictional company's handbook, policies, runbooks)
```

Then ask on the page, or from the shell:

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What is the nightly hotel limit in Zurich?"}'
```

The first run downloads two small ONNX models (embedding and reranking). Neither way needs
an API key or a language model: answers are then the best matching sentences, quoted. For
written answers use `make up-ollama` (local, free), or set `RAG_LLM_PROVIDER=openai` or
`anthropic` and the key in `.env` (see `.env.example`). `RAG_OPENAI_BASE_URL` points the
`openai` provider at any compatible gateway.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        F[Markdown / HTML / PDF] --> L[Loaders<br/>keep headings, pages, line numbers]
        L --> P[Redact personal data<br/>optional]
        P --> C[Structure-aware chunker<br/>350 tokens, sentence overlap]
        C --> E1[bge-small embeddings]
        C --> B1[BM25 term weights]
    end
    E1 --> Q[(Qdrant or ChromaDB<br/>dense vectors + BM25)]
    B1 --> Q

    subgraph Ask
        U[Question] --> G{Inference gate<br/>bounded queue}
        G -- full --> X[503 + Retry-After]
        G --> E2[embed + BM25 encode]
        E2 --> Q
        Q -- "top 30 ids each" --> R[Reciprocal Rank Fusion]
        R --> A{dense and BM25<br/>agree on #1?}
        A -- no --> RR[Cross-encoder rerank<br/>top 10]
        A -- yes --> T
        RR --> T{Best passage<br/>relevant enough?}
        T -- no --> IDK["I don't know<br/>(no LLM call)"]
        T -- yes --> LLM[LLM: Ollama / OpenAI /<br/>Anthropic / extractive]
        LLM --> V[Citation checker<br/>numbers, units, negation, terms]
        V --> OUT[Answer + quotes<br/>with file and lines]
    end
```

With Qdrant the API keeps no state between requests, so you scale by adding API containers
behind a load balancer. ChromaDB runs inside the API process, so that setup is one process.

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
| `GET` | `/` | Demo page. |
| `GET` | `/healthz`, `/readyz` | Liveness, and readiness (vector store reachable). |
| `GET` | `/metrics` | Prometheus: inference slots in use, queue depth, requests shed. |

Set `RAG_API_KEY` to require `Authorization: Bearer <key>` on every endpoint that reads or
changes documents. Health, metrics and the page itself stay open.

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
  (about 270 ms on CPU for 10 passages, against 6 ms for everything else), so it is **adaptive**: when dense and
  BM25 independently put the same passage first, the reranker is skipped. On the eval
  set that skips 88% of reranks for one point of recall@1 (0.98 to 0.97).

Every hit reports its `dense_rank`, `sparse_rank`, `rrf_score` and `rerank_score`, and
the response includes a `Server-Timing` header, so you can see why a passage ranked where
it did and where the time went.

## Answers and citation checks

1. Retrieve the 6 best passages. If the best one is barely relevant, **answer "I don't
   know" without calling the model** (cheaper, and no chance to hallucinate). When the
   adaptive rule skips the reranker, it still scores that one passage, so this check
   always runs.
2. The model gets numbered sources and must cite one after every factual sentence, or
   reply exactly "I don't know based on the provided documents."
3. Each sentence is checked against the sources it cites:
   - it must cite something, and only sources that exist;
   - every number must appear in the cited passage (`1,500` = `1500`, `three` = `3`);
   - a number must keep its unit: "2 days" is not supported by "2 hours";
   - it must not say the opposite of a sentence it otherwise repeats;
   - most of its content words must appear in the cited passage.

   Set `RAG_VERIFIER=llm` to have the model judge each claim instead; if the judge's
   reply can't be parsed, it falls back to the rules, never to "supported".
4. A correct sentence with a missing or wrong citation is not thrown away: if another
   retrieved passage supports it by the same rules and a closer word match, the sentence
   cites that one instead (`"repaired": true`).
5. Sentences that still have no support are removed (the original is returned as
   `raw_answer`). If nothing survives, the answer becomes "I don't know".
6. Each remaining citation gets the best matching sentence as its quote, with its
   position in the passage and its lines in the original file (page for PDFs).

Example response (trimmed):

```json
{
  "answer": "The nightly hotel limit is 250 EUR in London, Paris, Zurich and New York [1].",
  "grounded": true,
  "citations": [{
    "n": 1,
    "label": "Expense and Travel Policy > Travel > Hotels (finance/expense-policy.md)",
    "quote": "The nightly hotel limit is 180 EUR in most cities and 250 EUR in London, Paris, Zurich and New York.",
    "line_start": 27, "line_end": 28, "char_start": 167, "char_end": 267
  }],
  "claims": [{"text": "...", "citations": [1], "supported": true, "reason": "terms and numbers found in source"}],
  "timings_ms": {"retrieval": 41.2, "generation": 812.5, "verify": 0.4, "total": 855.0}
}
```

## Design choices

- **Qdrant for a service, ChromaDB for a laptop.** Qdrant holds dense and sparse vectors in
  one collection and serves many API replicas. ChromaDB needs no server, but its embedded
  mode has no BM25, so the adapter keeps a BM25 index in memory that scores like Qdrant's.
  Both give the same scores on the offline evaluation.
- **FastEmbed (ONNX) on CPU** for embeddings: no PyTorch, no GPU, no API key. The model is
  baked into the Docker image, so containers start fast and work offline.
- **Backpressure instead of meltdown**: model inference runs in a fixed number of slots
  (cores / workers). Up to 256 requests wait for a slot for at most 5 s; beyond that the
  API answers `503` with `Retry-After` at once. Accepted requests keep a bounded latency,
  and the shed rate and queue depth in `/metrics` are the autoscaling signal.
- **One ONNX thread per request**, one request per core: under load this beats several
  multi-threaded inferences fighting over the same cores.
- **Two uvicorn workers per container**, because request handling itself is Python and
  bound to one core per process.

## Results

The tables are generated from the runs committed in [`eval/results/`](eval/results), which
include every question, answer and quote. A test fails if the README and those files
disagree. All runs used GitHub's standard 4-CPU runner without a GPU
([retrieval and no-model answers](https://github.com/pashaborj1993-byte/grounded-rag/actions/runs/51415489351), [language models](https://github.com/pashaborj1993-byte/grounded-rag/actions/runs/51415489435),
[load](https://github.com/pashaborj1993-byte/grounded-rag/actions/runs/51419017317)).

The documents are six short files about a fictional company, and the questions were written
by the author of the code. That is enough to compare settings and catch regressions, not to
predict scores on your documents.

### Retrieval

The 60 answerable questions. A hit means the right document **and** the right section.

<!-- retrieval:start -->
| Stage | Recall@1 | Recall@5 | MRR | Reranker runs | p50 ms | p95 ms |
| --- | --- | --- | --- | --- | --- | --- |
| Dense only (bge-small) | 0.90 | 1.00 | 0.94 | - | 6 | 8 |
| BM25 only | 0.93 | 1.00 | 0.96 | - | 0.3 | 0.5 |
| Hybrid (RRF) | 0.93 | 1.00 | 0.96 | - | 6 | 7 |
| Hybrid + rerank top 20 | 0.98 | 1.00 | 0.99 | 100% | 492 | 517 |
| Hybrid + rerank top 10 | 0.98 | 1.00 | 0.99 | 100% | 266 | 351 |
| **Hybrid + adaptive rerank top 10 (default)** | 0.97 | 1.00 | 0.98 | 12% | 9 | 265 |
<!-- retrieval:end -->

Latency is one query at a time, retrieval only. The adaptive rule keeps most of the
reranker's gain while running it for one question in eight.

### Answers

100 questions. 60 have an answer in the documents. 32 ask for a missing fact about a topic
the documents do cover ("What is the acknowledgement window for SEV4?"), which is where RAG
systems tend to make things up. 8 are off topic.

<!-- answers:start -->
|  | No model (quotes sentences) | Llama 3.2 3B | Qwen 2.5 3B |
| --- | --- | --- | --- |
| **Correct** (60 questions the documents answer) | 88% | 95% | 93% |
| Refused although the documents have the answer | 7% | 3% | 7% |
| **Refused, topic covered but fact missing** (32) | 53% | 97% | 88% |
| Refused, off topic (8) | 100% | 100% | 100% |
| Answers that cite the right document | 96% | 100% | 100% |
| Quotes found at the cited lines of the original file | 100% | 100% | 100% |
| Sentences: the model's own citation was right | 100% | 86% | 77% |
| Sentences: missing or wrong citation repaired | 0% | 4% | 14% |
| Sentences: removed as unsupported | 0% | 9% | 9% |
| Median time per question | 0.031 s | 8.7 s | 9.4 s |
<!-- answers:end -->

- Without a model, the service quotes the closest sentences, so it often answers a near miss
  with something related. Use a language model if refusals matter.
- "Correct" looks for the expected words, so it also counts a right answer phrased
  differently as wrong ("not allowed" where the document says "not accepted").
- The [first run of the two models](https://github.com/pashaborj1993-byte/grounded-rag/actions/runs/51411844219) showed correct sentences being removed because the model
  had left out the citation. Repairing those raised correct answers from 90% to 95% (Llama)
  and from 78% to 93% (Qwen) with the same refusal rates. That fix was made after seeing
  these questions, so treat the scores as development results.
- `RAG_MIN_RELEVANCE` stays at 0.05: on the half of the questions used for tuning, a higher
  value made both models refuse more questions they could answer.

### Citation checker

60 claims with a known verdict, each checked against the passage it cites, and again with no
citation against every passage of every document. The rules were written with these kinds of
error in mind, so this shows what the rules cover rather than a general error rate.

<!-- checker:start -->
| Claim | Judged correctly | Without a citation |
| --- | --- | --- |
| True, in other words | 24 of 24 | 18 of 24 |
| Wrong number | 6 of 6 | 6 of 6 |
| Wrong number, spelled out | 6 of 6 | 6 of 6 |
| Right number, wrong unit | 6 of 6 | 6 of 6 |
| Opposite meaning | 5 of 6 | 5 of 6 |
| Not in the source | 6 of 6 | 6 of 6 |
| **Two facts of one passage mixed up** | 0 of 6 | 0 of 6 |
<!-- checker:end -->

The last row is the blind spot: "secondary on-call duty pays 350 EUR" passes, because the
passage contains 350 EUR, for primary duty. Rules on words and numbers cannot see that. Set
`RAG_VERIFIER=llm` to have a model judge each claim; that path is unit tested but has no
measured score here.

### Load

One API container (2 workers) and Qdrant on one 4-CPU machine that also runs the load
generator, 60 seconds per row, answers without a language model.

<!-- load:start -->
Adaptive reranking (default):

| Concurrent users | Endpoint | Requests/s | p50 ms | p95 ms | p99 ms | Shed (503) | Server compute p50 / p95 ms |
|---|---|---|---|---|---|---|---|
| 10 | `/search` | 27.6 | 110 | 940 | 1400 | 0.0% | 23 / 680 |
| 10 | `/ask` | 8.3 | 180 | 970 | 1500 | 0.0% | 68 / 850 |
| 50 | `/search` | 25.9 | 1400 | 2600 | 2900 | 0.0% | 23 / 770 |
| 50 | `/ask` | 8.6 | 1300 | 2500 | 2800 | 0.0% | 66 / 710 |
| 100 | `/search` | 25.3 | 2900 | 4400 | 5100 | 0.7% | 23 / 780 |
| 100 | `/ask` | 8.2 | 2900 | 4200 | 4800 | 0.2% | 69 / 710 |

No reranking (`RAG_RERANKER=none`):

| Concurrent users | Endpoint | Requests/s | p50 ms | p95 ms | p99 ms | Shed (503) | Server compute p50 / p95 ms |
|---|---|---|---|---|---|---|---|
| 10 | `/search` | 124.3 | 65 | 97 | 110 | 0.0% | 21 / 27 |
| 10 | `/ask` | 41.6 | 56 | 99 | 110 | 0.0% | 21 / 28 |
| 50 | `/search` | 124.1 | 300 | 340 | 380 | 0.0% | 21 / 28 |
| 50 | `/ask` | 41.3 | 300 | 340 | 380 | 0.0% | 21 / 28 |
| 100 | `/search` | 124.5 | 620 | 740 | 790 | 0.0% | 21 / 28 |
| 100 | `/ask` | 40.1 | 600 | 740 | 790 | 0.0% | 21 / 28 |
<!-- load:end -->

- Every simulated user sends the next question the moment the last one returns, which is far
  harsher than the same number of people typing.
- The reranker on CPU is the bottleneck. Turning it off costs 4 points of recall@1.
- Speed depends on which CPU GitHub assigns: another runner did about 56 questions per second
  where this one did about 35.
- Checking relevance on every `/ask` costs about 10% throughput, measured against the
  previous version [on one machine](eval/results/load/relevance-check-cost.md).
- Past capacity, requests get a quick `503` with `Retry-After` instead of piling up.
- To serve more, add API containers or put the reranker on a GPU.

## What is proven and what is optional

| Part | Status |
|---|---|
| Ingestion, chunking, hybrid search, citations, refusals, API | Tests on every push, plus the runs above |
| Qdrant | Docker smoke test and load test in CI against a real server |
| ChromaDB | Same tests and offline evaluation as Qdrant, on a real embedded database |
| Ollama (Llama 3.2 3B, Qwen 2.5 3B) | All 100 questions answered in CI |
| OpenAI and Anthropic | Adapters included, tested against fake servers, **not run live** |
| Pinecone | Adapter included, tested against a fake of its API, **not run live**; no BM25 |
| LLM as citation judge | Included and unit tested, quality **not measured** |
| Personal-data redaction | Unit tested on fixed formats only, see below |
| Cloud deployment | **None.** Runs locally and in CI |

## Limits

- Each question stands alone: there is no chat memory, so "and in Paris?" will not work.
- English only: the stop words, stemming, number words and default models are English.
- Scanned PDFs need OCR first, and PDF citations give a page, not lines.
- A document can contain a false statement or an instruction aimed at the model. The prompt
  tells the model to ignore instructions in sources, but the checker only confirms that an
  answer matches its source, not that the source is right. Control who can upload.
- One API key opens everything. There are no users, roles or per-document permissions.

## Personal data and GDPR

This is a description of what the software does, not legal advice.

- **Where data goes:** with the default settings, or with Ollama, documents and questions
  stay on your machines. With OpenAI, Anthropic or Pinecone, passages, questions or both go
  to that provider, so you need a processing agreement and a legal basis first.
- **Data minimisation:** `RAG_REDACT_PII=true` replaces e-mail addresses, phone numbers,
  IBANs and card numbers before anything is embedded or stored. It does **not** find names,
  addresses or health data, so redacted documents are still personal data.
- **Erasure:** `DELETE /documents/{doc_id}` removes a document with its text, vectors and
  BM25 entries. Your backups and a provider's logs are outside its reach.
- **Logs:** the service does not log questions or document text itself. Your proxy might.

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
make test lint
```

Tests run fully offline: an embedded Qdrant and ChromaDB, a deterministic hashing embedder and
a lexical stand-in for the reranker. The offline evaluation also runs as a test with
**quality gates** (recall, correct answers, refusals, quote lines, the citation checker), so
a change that makes answers worse fails CI.

CI jobs: lint + tests (Python 3.11 and 3.12), evaluation with the real models, Docker
build with an end-to-end smoke test against real Qdrant, and the load test. The evaluation
with local language models runs on request: start the workflow, or label a pull request
`eval-llm`.

## Project layout

```
src/grounded_rag/
  ingest/       loaders (md, html, pdf), redaction, chunker, pipeline
  retrieval/    bm25 sparse encoder, hybrid retriever + RRF, cross-encoder reranker
  generation/   LLM providers, prompt, citation verifier, answer pipeline
  store/        Qdrant, ChromaDB and Pinecone behind one interface
  gate.py       bounded inference queue (backpressure)
  api.py        FastAPI app
  static/       demo page (one HTML file, no build step)
  evaluate.py   evaluation runner and quality gates
eval/           100 questions, 60 claims with known verdicts, committed results
loadtest/       Locust scenario, runner and summary
sample_docs/    fictional company documents used by tests, eval and the demo
```

## License

MIT
