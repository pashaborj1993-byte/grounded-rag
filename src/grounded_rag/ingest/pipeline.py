from __future__ import annotations

from grounded_rag.embeddings import Embedder
from grounded_rag.ingest.chunker import ChunkerConfig, chunk_document
from grounded_rag.models import Document, IngestResult
from grounded_rag.store.qdrant_store import ChunkStore


class Ingestor:
    """Document -> chunks -> embeddings -> store. Re-ingesting a source replaces it."""

    def __init__(self, store: ChunkStore, embedder: Embedder, chunker: ChunkerConfig) -> None:
        self.store = store
        self.embedder = embedder
        self.chunker = chunker

    def ingest(self, doc: Document) -> IngestResult:
        chunks = chunk_document(doc, self.chunker)
        vectors = self.embedder.embed_documents([c.context_text for c in chunks]) if chunks else []
        replaced = self.store.replace_doc(doc.doc_id, chunks, vectors)
        return IngestResult(
            doc_id=doc.doc_id,
            source=doc.source,
            title=doc.title,
            chunks=len(chunks),
            replaced=replaced,
        )
