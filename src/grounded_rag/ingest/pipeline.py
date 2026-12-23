from __future__ import annotations

from grounded_rag.embeddings import Embedder
from grounded_rag.ingest.chunker import ChunkerConfig, chunk_document
from grounded_rag.ingest.pii import redact_document
from grounded_rag.models import Document, IngestResult
from grounded_rag.retrieval.bm25 import BM25Encoder
from grounded_rag.store import VectorStore


class Ingestor:
    """Document -> chunks -> embeddings -> store. Re-ingesting a source replaces it."""

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        chunker: ChunkerConfig,
        bm25: BM25Encoder | None = None,
        redact_pii: bool = False,
    ) -> None:
        self.redact_pii = redact_pii
        self.store = store
        self.embedder = embedder
        self.chunker = chunker
        self.bm25 = bm25 or BM25Encoder()

    def ingest(self, doc: Document) -> IngestResult:
        if self.redact_pii:
            doc = redact_document(doc)
        chunks = chunk_document(doc, self.chunker)
        texts = [c.context_text for c in chunks]
        dense = self.embedder.embed_documents(texts) if chunks else []
        sparse = [self.bm25.encode_document(t) for t in texts]
        replaced = self.store.replace_doc(doc.doc_id, chunks, dense, sparse)
        return IngestResult(
            doc_id=doc.doc_id,
            source=doc.source,
            title=doc.title,
            chunks=len(chunks),
            replaced=replaced,
        )
