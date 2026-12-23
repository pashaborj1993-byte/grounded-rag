"""HTTP API.

The service is stateless: every request reads from Qdrant and the in-process models
only, so any number of replicas can run behind a load balancer.

CPU-bound work (parsing, embedding) lives in plain ``def`` endpoints, which FastAPI runs
in its threadpool, so it never blocks the event loop.
"""

import hmac
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import httpx
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from grounded_rag import __version__
from grounded_rag.config import Settings, get_settings
from grounded_rag.embeddings import build_embedder
from grounded_rag.gate import InferenceGate, Overloaded
from grounded_rag.generation.answer import Answerer, AnswerResult
from grounded_rag.generation.citations import CitationVerifier
from grounded_rag.generation.llm import LLMError, build_llm
from grounded_rag.generation.prompt import source_label
from grounded_rag.ingest.chunker import ChunkerConfig, chunk_document
from grounded_rag.ingest.loaders import SUPPORTED_SUFFIXES, UnsupportedFileType, load_bytes
from grounded_rag.ingest.pipeline import Ingestor
from grounded_rag.models import Chunk, IngestResult
from grounded_rag.retrieval.bm25 import BM25Encoder
from grounded_rag.retrieval.hybrid import HybridRetriever
from grounded_rag.retrieval.rerank import build_reranker
from grounded_rag.store import build_store


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(5, ge=1, le=50)
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    rerank: bool = True
    sources: list[str] | None = Field(None, description="Only search these document sources")


class SearchHit(BaseModel):
    score: float
    chunk: Chunk
    rrf_score: float
    dense_rank: int | None
    sparse_rank: int | None
    rerank_score: float | None


class SearchResponse(BaseModel):
    hits: list[SearchHit]
    timings_ms: dict[str, float]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    sources: list[str] | None = Field(None, description="Only search these document sources")


class CitationOut(BaseModel):
    n: int
    source: str
    label: str
    heading_path: list[str]
    page: int | None
    chunk_id: str
    quote: str
    char_start: int = Field(description="The quote is chunk_text[char_start:char_end]")
    char_end: int
    line_start: int | None = Field(None, description="Line in the original file (not for PDF)")
    line_end: int | None = None
    chunk_text: str


class ClaimOut(BaseModel):
    text: str
    citations: list[int]
    supported: bool
    score: float
    reason: str
    repaired: bool = Field(description="The model's citation was missing or wrong and was replaced")


class AskResponse(BaseModel):
    answer: str
    abstained: bool
    abstain_reason: str | None
    grounded: bool
    citations: list[CitationOut]
    claims: list[ClaimOut]
    raw_answer: str | None = Field(
        None, description="Model output before unsupported sentences were removed"
    )
    top_relevance: float | None = Field(
        None, description="Reranker score (0-1) of the best passage; low means weak evidence"
    )
    model: str
    timings_ms: dict[str, float]


def to_response(r: AnswerResult) -> AskResponse:
    v = r.verification
    return AskResponse(
        answer=r.answer,
        abstained=r.abstained,
        abstain_reason=r.abstain_reason,
        grounded=v.grounded and not r.abstained,
        citations=[
            CitationOut(
                n=c.n,
                source=c.chunk.source,
                label=source_label(c.chunk),
                heading_path=c.chunk.heading_path,
                page=c.chunk.page,
                chunk_id=c.chunk.chunk_id,
                quote=c.quote,
                char_start=c.start,
                char_end=c.end,
                line_start=c.lines[0] if c.lines else None,
                line_end=c.lines[1] if c.lines else None,
                chunk_text=c.chunk.text,
            )
            for c in v.citations
        ],
        claims=[
            ClaimOut(
                text=c.text,
                citations=c.citations,
                supported=c.supported,
                score=round(c.score, 3),
                reason=c.reason,
                repaired=c.repaired,
            )
            for c in v.claims
        ],
        raw_answer=r.raw_answer,
        top_relevance=None if r.top_relevance is None else round(r.top_relevance, 4),
        model=r.model,
        timings_ms=r.timings_ms,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        embedder = build_embedder(settings)
        store = build_store(settings, embedder.dim)
        chunker = ChunkerConfig(
            max_tokens=settings.chunk_max_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
            min_tokens=settings.chunk_min_tokens,
        )
        app.state.settings = settings
        app.state.embedder = embedder
        app.state.store = store
        app.state.chunker = chunker
        bm25 = BM25Encoder(avg_doc_len=settings.bm25_avg_doc_len)
        app.state.ingestor = Ingestor(store, embedder, chunker, bm25, settings.redact_pii)
        app.state.retriever = HybridRetriever(
            store,
            embedder,
            bm25,
            build_reranker(settings),
            candidates_per_retriever=settings.candidates_per_retriever,
            rerank_candidates=settings.rerank_candidates,
            rrf_k=settings.rrf_k,
            skip_on_agreement=settings.rerank_skip_on_agreement,
        )
        gate = InferenceGate(
            settings.inference_concurrency,
            settings.inference_max_queue,
            settings.inference_queue_timeout_s,
        )
        app.state.gate = gate
        http = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.llm_timeout_s, connect=5.0),
            limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
        )
        llm = build_llm(settings, http)
        app.state.answerer = Answerer(
            app.state.retriever,
            llm,
            CitationVerifier(
                settings.support_threshold, llm if settings.verifier == "llm" else None
            ),
            context_chunks=settings.context_chunks,
            min_relevance=settings.min_relevance,
            drop_unsupported=settings.drop_unsupported,
            max_tokens=settings.llm_max_tokens,
            gate=gate,
        )
        yield
        await http.aclose()
        store.close()

    app = FastAPI(title="grounded-rag", version=__version__, lifespan=lifespan)

    @app.exception_handler(Overloaded)
    async def overloaded(request: Request, exc: Overloaded):
        from fastapi.responses import JSONResponse

        return JSONResponse(
            {"detail": f"overloaded: {exc}"},
            status_code=503,
            headers={"Retry-After": str(exc.retry_after_s)},
        )

    def require_key(authorization: Annotated[str | None, Header()] = None) -> None:
        """Compared in constant time, so response times do not leak the key."""
        if settings.api_key and not hmac.compare_digest(
            (authorization or "").encode(), f"Bearer {settings.api_key}".encode()
        ):
            raise HTTPException(
                401, "missing or wrong API key", headers={"WWW-Authenticate": "Bearer"}
            )

    protected = [Depends(require_key)]

    def state(request: Request):
        return request.app.state

    State = Annotated[object, Depends(state)]

    async def _read_upload(file: UploadFile, max_mb: int) -> bytes:
        name = file.filename or ""
        if not any(name.lower().endswith(s) for s in SUPPORTED_SUFFIXES):
            raise HTTPException(415, f"{name!r}: supported types are {sorted(SUPPORTED_SUFFIXES)}")
        data = await file.read(max_mb * 1024 * 1024 + 1)
        if len(data) > max_mb * 1024 * 1024:
            raise HTTPException(413, f"{name!r} is larger than {max_mb} MB")
        return data

    @app.get("/", include_in_schema=False)
    def demo_page() -> FileResponse:
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    def readyz(st: State) -> dict:
        if not st.store.ping():
            raise HTTPException(503, "vector store unavailable")
        return {"status": "ready"}

    @app.post(
        "/documents", dependencies=protected, response_model=list[IngestResult], status_code=201
    )
    async def upload_documents(st: State, files: Annotated[list[UploadFile], File()]):
        results = []
        for f in files:
            data = await _read_upload(f, st.settings.max_upload_mb)
            try:
                doc = load_bytes(data, f.filename or "upload")
            except UnsupportedFileType as e:
                raise HTTPException(415, str(e)) from e
            except Exception as e:  # malformed PDF etc.
                raise HTTPException(422, f"Could not parse {f.filename!r}: {e}") from e
            results.append(await run_in_threadpool(st.ingestor.ingest, doc))
        return results

    @app.get("/documents", dependencies=protected)
    def list_documents(st: State) -> list[dict]:
        return st.store.list_documents()

    @app.delete("/documents/{doc_id}", dependencies=protected)
    def delete_document(doc_id: str, st: State) -> dict:
        n = st.store.delete_doc(doc_id)
        if not n:
            raise HTTPException(404, "document not found")
        return {"doc_id": doc_id, "deleted_chunks": n}

    @app.post("/chunks/preview", dependencies=protected, response_model=list[Chunk])
    async def preview_chunks(st: State, file: Annotated[UploadFile, File()]):
        """Show how a file would be chunked, without storing anything."""
        data = await _read_upload(file, st.settings.max_upload_mb)
        try:
            doc = load_bytes(data, file.filename or "upload")
        except Exception as e:
            raise HTTPException(422, f"Could not parse {file.filename!r}: {e}") from e
        return chunk_document(doc, st.chunker)

    @app.get("/metrics")
    def metrics(st: State) -> Response:
        """Prometheus text format: inference queue state for autoscaling and alerts."""
        g = st.gate
        body = (
            f"rag_inference_running {g.running}\n"
            f"rag_inference_waiting {g.waiting}\n"
            f"rag_inference_concurrency {g.concurrency}\n"
            f"rag_inference_rejected_total {g.rejected}\n"
        )
        return Response(body, media_type="text/plain; version=0.0.4")

    @app.post("/search", dependencies=protected, response_model=SearchResponse)
    async def search(req: SearchRequest, st: State, response: Response):
        """Hybrid retrieval. ``mode`` and ``rerank`` exist to compare the stages."""
        res = await st.gate.run(
            st.retriever.retrieve,
            req.query,
            req.top_k,
            mode=req.mode,
            rerank=req.rerank,
            sources=req.sources,
        )
        response.headers["Server-Timing"] = ", ".join(
            f"{k};dur={v}" for k, v in res.timings_ms.items()
        )
        return SearchResponse(
            hits=[
                SearchHit(
                    score=h.score,
                    chunk=h.chunk,
                    rrf_score=h.rrf_score,
                    dense_rank=h.dense_rank,
                    sparse_rank=h.sparse_rank,
                    rerank_score=h.rerank_score,
                )
                for h in res.hits
            ],
            timings_ms=res.timings_ms,
        )

    @app.post("/ask", dependencies=protected, response_model=AskResponse)
    async def ask(req: AskRequest, st: State):
        """Answer a question from the indexed documents, with verified citations."""
        try:
            return to_response(await st.answerer.answer(req.question, req.sources))
        except LLMError as e:
            raise HTTPException(502, str(e)) from e

    @app.post("/ask/stream", dependencies=protected)
    async def ask_stream(req: AskRequest, st: State):
        """Server-sent events: `sources`, then `token`s (unverified), then `final`
        (the verified answer, same shape as /ask)."""

        async def events():
            try:
                async for kind, data in st.answerer.stream(req.question, req.sources):
                    if kind == "sources":
                        payload = [
                            {"n": i, "label": source_label(c)} for i, c in enumerate(data, start=1)
                        ]
                    elif kind == "token":
                        payload = data
                    else:
                        payload = to_response(data).model_dump()
                    yield f"event: {kind}\ndata: {json.dumps(payload)}\n\n"
            except LLMError as e:
                yield f"event: error\ndata: {json.dumps(str(e))}\n\n"

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()
