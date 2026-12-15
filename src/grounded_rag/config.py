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

    # Chunking
    chunk_max_tokens: int = 350
    chunk_overlap_tokens: int = 50
    chunk_min_tokens: int = 30

    # Ingestion
    max_upload_mb: int = 20


@lru_cache
def get_settings() -> Settings:
    return Settings()
