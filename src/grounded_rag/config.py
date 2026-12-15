from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration from environment variables (prefix RAG_); the API itself holds no state."""

    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # Vector store
    qdrant_url: str | None = "http://localhost:6333"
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
    rerank_candidates: int = 20
    rrf_k: int = 60
    bm25_avg_doc_len: float = 200.0

    # Chunking
    chunk_max_tokens: int = 350
    chunk_overlap_tokens: int = 50
    chunk_min_tokens: int = 30

    # Ingestion
    max_upload_mb: int = 20


@lru_cache
def get_settings() -> Settings:
    return Settings()
