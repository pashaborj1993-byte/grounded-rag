"""Bulk-ingest a folder: ``grounded-rag-ingest ./sample_docs``."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from grounded_rag.config import get_settings
from grounded_rag.embeddings import build_embedder
from grounded_rag.ingest.chunker import ChunkerConfig
from grounded_rag.ingest.loaders import SUPPORTED_SUFFIXES, load_path
from grounded_rag.ingest.pipeline import Ingestor
from grounded_rag.retrieval.bm25 import BM25Encoder
from grounded_rag.store import build_store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args(argv)

    settings = get_settings()
    embedder = build_embedder(settings)
    store = build_store(settings, embedder.dim)
    ingestor = Ingestor(
        store,
        embedder,
        ChunkerConfig(
            settings.chunk_max_tokens, settings.chunk_overlap_tokens, settings.chunk_min_tokens
        ),
        BM25Encoder(avg_doc_len=settings.bm25_avg_doc_len),
        settings.redact_pii,
    )

    files = sorted(p for p in args.folder.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
    if not files:
        print(f"No supported files in {args.folder}", file=sys.stderr)
        return 1
    t0, total = time.perf_counter(), 0
    for path in files:
        res = ingestor.ingest(load_path(path, args.folder))
        total += res.chunks
        print(f"{'updated' if res.replaced else 'added  '}  {res.chunks:4d} chunks  {res.source}")
    print(f"\n{len(files)} files, {total} chunks in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
