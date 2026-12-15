"""Offline evaluation: retrieval quality per stage, and answer quality end to end.

    grounded-rag-eval                       # real models (needs model download)
    grounded-rag-eval --offline             # hashing embedder + lexical reranker + extractive
    grounded-rag-eval --offline --gate      # fail (exit 1) if scores drop below thresholds

Everything runs in-process against an in-memory Qdrant, so it needs no running services.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from grounded_rag.config import Settings
from grounded_rag.embeddings import build_embedder
from grounded_rag.generation.answer import Answerer
from grounded_rag.generation.citations import CitationVerifier
from grounded_rag.generation.llm import build_llm
from grounded_rag.ingest.chunker import ChunkerConfig
from grounded_rag.ingest.loaders import SUPPORTED_SUFFIXES, load_path
from grounded_rag.ingest.pipeline import Ingestor
from grounded_rag.retrieval.bm25 import BM25Encoder
from grounded_rag.retrieval.hybrid import HybridRetriever
from grounded_rag.retrieval.rerank import build_reranker
from grounded_rag.store.qdrant_store import ChunkStore

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUESTIONS = ROOT / "eval" / "questions.jsonl"
DEFAULT_DOCS = ROOT / "sample_docs"

# Minimum scores for --gate. CI runs the offline configuration on every push, so these
# are tuned to it: they catch regressions in chunking, BM25, fusion and verification.
GATES = {
    "retrieval.hybrid+adaptive rerank top 10.recall@5": 0.95,
    "retrieval.hybrid+adaptive rerank top 10.mrr": 0.90,
    "answer.correct": 0.85,
    "answer.raw_faithfulness": 0.95,
    "answer.citation_accuracy": 0.90,
    "answer.abstain_unanswerable": 0.45,
}

# (name, mode, rerank, rerank_candidates, skip rerank when dense and BM25 agree)
RETRIEVAL_CONFIGS = [
    ("dense", "dense", False, None, False),
    ("bm25", "sparse", False, None, False),
    ("hybrid", "hybrid", False, None, False),
    ("hybrid+rerank top 20", "hybrid", True, 20, False),
    ("hybrid+rerank top 10", "hybrid", True, 10, False),
    ("hybrid+adaptive rerank top 10", "hybrid", True, 10, True),
]


@dataclass
class Question:
    id: str
    question: str
    answerable: bool
    source: str | None = None
    heading: str | None = None
    must_include: list[str] | None = None


def load_questions(path: Path) -> list[Question]:
    return [Question(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def _norm(text: str) -> str:
    text = text.lower().replace("’", "'")
    return re.sub(r"(?<=\d),(?=\d{3})", "", text)


def contains_all(answer: str, needles: list[str]) -> bool:
    a = _norm(answer)
    return all(_norm(n) in a for n in needles)


def _is_relevant(chunk, q: Question) -> bool:
    """Right document and section. Small sections are merged into a neighbour with their
    heading inlined ("Sick leave: ..."), so an inlined heading counts too."""
    if chunk.source != q.source:
        return False
    return q.heading is None or q.heading in chunk.heading_path or f"{q.heading}:" in chunk.text


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]


def build_pipeline(settings: Settings, docs: Path, http: httpx.AsyncClient):
    embedder = build_embedder(settings)
    store = ChunkStore.from_settings(settings, embedder.dim)
    bm25 = BM25Encoder(avg_doc_len=settings.bm25_avg_doc_len)
    ingestor = Ingestor(
        store,
        embedder,
        ChunkerConfig(
            settings.chunk_max_tokens, settings.chunk_overlap_tokens, settings.chunk_min_tokens
        ),
        bm25,
    )
    n_chunks = 0
    for p in sorted(x for x in docs.rglob("*") if x.suffix.lower() in SUPPORTED_SUFFIXES):
        n_chunks += ingestor.ingest(load_path(p, docs)).chunks
    retriever = HybridRetriever(
        store,
        embedder,
        bm25,
        build_reranker(settings),
        candidates_per_retriever=settings.candidates_per_retriever,
        rerank_candidates=settings.rerank_candidates,
        rrf_k=settings.rrf_k,
        skip_on_agreement=settings.rerank_skip_on_agreement,
    )
    llm = build_llm(settings, http)
    answerer = Answerer(
        retriever,
        llm,
        CitationVerifier(settings.support_threshold, llm if settings.verifier == "llm" else None),
        context_chunks=settings.context_chunks,
        min_relevance=settings.min_relevance,
        drop_unsupported=settings.drop_unsupported,
        max_tokens=settings.llm_max_tokens,
    )
    return retriever, answerer, n_chunks


def eval_retrieval(retriever: HybridRetriever, questions: list[Question]) -> dict:
    answerable = [q for q in questions if q.answerable]
    out = {}
    default_candidates = retriever.rerank_candidates
    default_skip = retriever.skip_on_agreement
    for name, mode, rerank, candidates, skip in RETRIEVAL_CONFIGS:
        retriever.rerank_candidates = candidates or default_candidates
        retriever.skip_on_agreement = skip
        reranked = 0
        r1 = r5 = rr = 0.0
        lat: list[float] = []
        misses = []
        for q in answerable:
            res = retriever.retrieve(q.question, 10, mode=mode, rerank=rerank)
            lat.append(res.timings_ms["total"])
            reranked += res.reranked
            ranks = [i for i, h in enumerate(res.hits, start=1) if _is_relevant(h.chunk, q)]
            first = ranks[0] if ranks else None
            r1 += first == 1
            r5 += first is not None and first <= 5
            rr += 1 / first if first else 0
            if not first or first > 5:
                misses.append(q.id)
        n = len(answerable)
        out[name] = {
            "recall@1": round(r1 / n, 3),
            "recall@5": round(r5 / n, 3),
            "mrr": round(rr / n, 3),
            "p50_ms": round(_pct(lat, 50), 1),
            "p95_ms": round(_pct(lat, 95), 1),
            "reranked": round(reranked / n, 2),
            "misses@5": misses,
        }
    retriever.rerank_candidates = default_candidates
    retriever.skip_on_agreement = default_skip
    return out


async def eval_answers(answerer: Answerer, questions: list[Question]) -> tuple[dict, list]:
    rows = []
    for q in questions:
        r = await answerer.answer(q.question)
        claims = r.verification.claims
        rows.append(
            {
                "id": q.id,
                "question": q.question,
                "answerable": q.answerable,
                "answer": r.answer,
                "abstained": r.abstained,
                "correct": q.answerable
                and not r.abstained
                and contains_all(r.answer, q.must_include or []),
                "cites_expected_source": any(
                    c.chunk.source == q.source for c in r.verification.citations
                ),
                "supported_claims": sum(c.supported for c in claims),
                "claims": len(claims),
                "dropped_claims": sum(not c.supported for c in claims),
                "latency_ms": r.timings_ms.get("total", 0.0),
                "top_relevance": r.top_relevance,
            }
        )
    ans = [x for x in rows if x["answerable"]]
    unans = [x for x in rows if not x["answerable"]]
    answered = [x for x in rows if not x["abstained"]]
    kept = sum(x["supported_claims"] for x in answered)
    total = sum(x["claims"] for x in answered)
    lat = [x["latency_ms"] for x in rows]
    rel_a = [x["top_relevance"] for x in ans if x["top_relevance"] is not None]
    rel_u = [x["top_relevance"] for x in unans if x["top_relevance"] is not None]
    summary = {
        # Calibration aid for RAG_MIN_RELEVANCE: best-passage scores for covered vs.
        # uncovered questions. A good threshold sits between the two.
        "relevance_answerable_p10": round(_pct(rel_a, 10), 4) if rel_a else None,
        "relevance_unanswerable_max": round(max(rel_u), 4) if rel_u else None,
        # The answer contains every expected fact (e.g. "250 EUR").
        "correct": round(sum(x["correct"] for x in ans) / len(ans), 3),
        # Of the claims the model made, the share its citations actually support.
        "raw_faithfulness": round(kept / total, 3) if total else 1.0,
        # Answered questions that cite the right document.
        "citation_accuracy": round(
            sum(x["cites_expected_source"] for x in ans if not x["abstained"])
            / max(1, sum(not x["abstained"] for x in ans)),
            3,
        ),
        "abstain_unanswerable": round(sum(x["abstained"] for x in unans) / max(1, len(unans)), 3),
        "false_abstain": round(sum(x["abstained"] for x in ans) / len(ans), 3),
        "p50_ms": round(_pct(lat, 50), 1),
        "p95_ms": round(_pct(lat, 95), 1),
    }
    return summary, rows


def to_markdown(report: dict) -> str:
    lines = [
        f"### Evaluation ({report['config']})",
        "",
        f"{report['questions']} questions ({report['answerable']} answerable, "
        f"{report['questions'] - report['answerable']} not covered by the documents), "
        f"{report['chunks']} chunks.",
        "",
        "**Retrieval** (a hit = right document and section)",
        "",
        "| Stage | Recall@1 | Recall@5 | MRR | Reranked | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in report["retrieval"].items():
        lines.append(
            f"| {name} | {m['recall@1']:.2f} | {m['recall@5']:.2f} | {m['mrr']:.2f} "
            f"| {m['reranked']:.0%} | {m['p50_ms']} | {m['p95_ms']} |"
        )
    a = report["answer"]
    lines += [
        "",
        "**Answers**",
        "",
        "| Metric | Score |",
        "|---|---|",
        f"| Correct (contains the expected facts) | {a['correct']:.2f} |",
        f"| Claims supported by their citations, before filtering | {a['raw_faithfulness']:.2f} |",
        f"| Cites the right document | {a['citation_accuracy']:.2f} |",
        f"| Says \"I don't know\" when the docs don't cover it | {a['abstain_unanswerable']:.2f} |",
        f'| Says "I don\'t know" when the docs do cover it | {a["false_abstain"]:.2f} |',
        f"| Latency p50 / p95 (ms) | {a['p50_ms']} / {a['p95_ms']} |",
    ]
    if a.get("relevance_unanswerable_max") is not None:
        lines += [
            "",
            f"Best-passage relevance: 10th percentile for covered questions "
            f"{a['relevance_answerable_p10']}, highest for uncovered questions "
            f"{a['relevance_unanswerable_max']} (calibrates `RAG_MIN_RELEVANCE`).",
        ]
    return "\n".join(lines)


def flatten(report: dict) -> dict[str, float]:
    flat = {f"answer.{k}": v for k, v in report["answer"].items()}
    for name, m in report["retrieval"].items():
        for k, v in m.items():
            if isinstance(v, int | float) and not isinstance(v, bool):
                flat[f"retrieval.{name}.{k}"] = v
    return flat


async def run(settings: Settings, questions_path: Path, docs: Path) -> tuple[dict, list]:
    questions = load_questions(questions_path)
    async with httpx.AsyncClient(timeout=settings.llm_timeout_s) as http:
        t0 = time.perf_counter()
        retriever, answerer, n_chunks = build_pipeline(settings, docs, http)
        retrieval = eval_retrieval(retriever, questions)
        answer, rows = await eval_answers(answerer, questions)
    emb = settings.embedding_model if settings.embedder == "fastembed" else "hashing"
    rr = settings.reranker_model if settings.reranker == "cross-encoder" else settings.reranker
    config = f"embedder={emb}, reranker={rr}, llm={answerer.llm.name}"
    report = {
        "config": config,
        "questions": len(questions),
        "answerable": sum(q.answerable for q in questions),
        "chunks": n_chunks,
        "retrieval": retrieval,
        "answer": answer,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    return report, rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    ap.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    ap.add_argument("--offline", action="store_true", help="no model downloads, no LLM")
    ap.add_argument("--gate", action="store_true", help="exit 1 if a score is below its gate")
    ap.add_argument("--out", type=Path, help="write report.json and answers.jsonl here")
    args = ap.parse_args(argv)

    overrides = {"qdrant_path": ":memory:", "qdrant_url": None}
    if args.offline:
        overrides |= {"embedder": "hashing", "reranker": "lexical", "llm_provider": "extractive"}
    settings = Settings(**overrides)

    report, rows = asyncio.run(run(settings, args.questions, args.docs))
    print(to_markdown(report))

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.json").write_text(json.dumps(report, indent=2))
        (args.out / "report.md").write_text(to_markdown(report) + "\n")
        (args.out / "answers.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    if args.gate:
        flat = flatten(report)
        failed = {k: (flat.get(k), v) for k, v in GATES.items() if flat.get(k, 0) < v}
        for k, (got, want) in failed.items():
            print(f"GATE FAILED: {k} = {got} < {want}", file=sys.stderr)
        if failed:
            return 1
        print("\nAll quality gates passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
