"""HTTP API.

The service is stateless: every request reads from Qdrant and the in-process models
only, so any number of replicas can run behind a load balancer.

CPU-bound work (parsing, embedding) lives in plain ``def`` endpoints, which FastAPI runs
in its threadpool, so it never blocks the event loop.
"""

from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from grounded_rag import __version__
from grounded_rag.config import Settings, get_settings
from grounded_rag.embeddings import build_embedder
from grounded_rag.ingest.chunker import ChunkerConfig, chunk_document
from grounded_rag.ingest.loaders import SUPPORTED_SUFFIXES, UnsupportedFileType, load_bytes
from grounded_rag.ingest.pipeline import Ingestor
from grounded_rag.models import Chunk, IngestResult
from grounded_rag.retrieval.bm25 import BM25Encoder
from grounded_rag.retrieval.hybrid import HybridRetriever
from grounded_rag.retrieval.rerank import build_reranker
from grounded_rag.store.qdrant_store import ChunkStore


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


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        embedder = build_embedder(settings)
        store = ChunkStore.from_settings(settings, embedder.dim)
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
        app.state.ingestor = Ingestor(store, embedder, chunker, bm25)
        app.state.retriever = HybridRetriever(
            store,
            embedder,
            bm25,
            build_reranker(settings),
            candidates_per_retriever=settings.candidates_per_retriever,
            rerank_candidates=settings.rerank_candidates,
            rrf_k=settings.rrf_k,
        )
        yield
        store.client.close()

    app = FastAPI(title="grounded-rag", version=__version__, lifespan=lifespan)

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

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    def readyz(st: State) -> dict:
        if not st.store.ping():
            raise HTTPException(503, "vector store unavailable")
        return {"status": "ready"}

    @app.post("/documents", response_model=list[IngestResult], status_code=201)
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

    @app.get("/documents")
    def list_documents(st: State) -> list[dict]:
        return st.store.list_documents()

    @app.delete("/documents/{doc_id}")
    def delete_document(doc_id: str, st: State) -> dict:
        n = st.store.delete_doc(doc_id)
        if not n:
            raise HTTPException(404, "document not found")
        return {"doc_id": doc_id, "deleted_chunks": n}

    @app.post("/chunks/preview", response_model=list[Chunk])
    async def preview_chunks(st: State, file: Annotated[UploadFile, File()]):
        """Show how a file would be chunked, without storing anything."""
        data = await _read_upload(file, st.settings.max_upload_mb)
        try:
            doc = load_bytes(data, file.filename or "upload")
        except Exception as e:
            raise HTTPException(422, f"Could not parse {file.filename!r}: {e}") from e
        return chunk_document(doc, st.chunker)

    @app.post("/search", response_model=SearchResponse)
    def search(req: SearchRequest, st: State, response: Response):
        """Hybrid retrieval. ``mode`` and ``rerank`` exist to compare the stages."""
        res = st.retriever.retrieve(
            req.query, req.top_k, mode=req.mode, rerank=req.rerank, sources=req.sources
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

    return app


app = create_app()
