import os
from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration from environment variables (prefix RAG_); the API itself holds no state."""

    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # Vector store (see store/__init__.py)
    store: Literal["qdrant", "chroma", "pinecone"] = "qdrant"
    chroma_path: str = ".chroma"
    pinecone_api_key: str | None = None
    pinecone_index_host: str | None = None
    qdrant_url: str | None = "http://localhost:6333"
    qdrant_grpc: bool = True
    qdrant_path: str | None = None  # set to ":memory:" for tests / local experiments
    collection: str = "docs"

    # Embeddings
    embedder: Literal["fastembed", "hashing"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = 64

    # Retrieval
    reranker: Literal["cross-encoder", "lexical", "none"] = "cross-encoder"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    candidates_per_retriever: int = 30
    rerank_candidates: int = 10
    rerank_max_words: int = 160
    # Skip the cross-encoder when dense and BM25 agree on the top passage.
    rerank_skip_on_agreement: bool = True
    rrf_k: int = 60
    bm25_avg_doc_len: float = 200.0

    # Generation
    # "extractive" needs no model at all, so the stack works with zero setup.
    llm_provider: Literal["ollama", "openai", "anthropic", "extractive"] = "extractive"
    llm_model: str | None = None  # provider default if unset
    llm_timeout_s: float = 60.0
    llm_max_tokens: int = 700
    ollama_url: str = "http://localhost:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str | None = None
    anthropic_base_url: str = "https://api.anthropic.com"
    anthropic_api_key: str | None = None
    context_chunks: int = 6
    # Abstain without calling the LLM when the best reranked passage scores below this.
    min_relevance: float = 0.05

    # Citation verification
    verifier: Literal["heuristic", "llm"] = "heuristic"
    support_threshold: float = 0.5
    drop_unsupported: bool = True

    # Load handling (see gate.py)
    # One model thread per request and one request per core beats several
    # multi-threaded requests fighting over the same cores.
    # Cores are split between uvicorn worker processes (WEB_CONCURRENCY).
    inference_concurrency: int = Field(
        default_factory=lambda: max(
            1, (os.cpu_count() or 2) // int(os.environ.get("WEB_CONCURRENCY", "1"))
        )
    )
    inference_max_queue: int = 256
    inference_queue_timeout_s: float = 5.0
    onnx_threads: int | None = 1  # threads per model call; None = all cores

    # Chunking
    chunk_max_tokens: int = 350
    chunk_overlap_tokens: int = 50
    chunk_min_tokens: int = 30

    # Ingestion
    max_upload_mb: int = 20
    redact_pii: bool = False  # e-mails, phone numbers, IBANs, card numbers (see pii.py)

    # Access: when set, every data endpoint needs "Authorization: Bearer <key>".
    api_key: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()
