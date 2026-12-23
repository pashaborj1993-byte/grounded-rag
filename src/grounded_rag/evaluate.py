"""Offline evaluation: retrieval quality per stage, and answer quality end to end.

    grounded-rag-eval                       # real models (needs model download)
    grounded-rag-eval --offline             # hashing embedder + lexical reranker + extractive
    grounded-rag-eval --offline --gate      # fail (exit 1) if scores drop below thresholds
    grounded-rag-eval --offline --store chroma      # same questions, another vector store
    RAG_LLM_PROVIDER=ollama grounded-rag-eval --answers-only      # a real model answers

Everything runs in-process against an in-memory Qdrant, so it needs no running services.
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import os
import platform
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from grounded_rag.config import Settings
from grounded_rag.embeddings import build_embedder
from grounded_rag.generation.answer import Answerer
from grounded_rag.generation.citations import (
    Citation,
    CitationVerifier,
    find_support,
    heuristic_support,
    normalise_numbers,
)
from grounded_rag.generation.llm import build_llm
from grounded_rag.ingest.chunker import ChunkerConfig, chunk_document
from grounded_rag.ingest.loaders import SUPPORTED_SUFFIXES, load_path
from grounded_rag.ingest.pipeline import Ingestor
from grounded_rag.retrieval.bm25 import BM25Encoder
from grounded_rag.retrieval.hybrid import HybridRetriever
from grounded_rag.retrieval.rerank import build_reranker
from grounded_rag.store import build_store

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUESTIONS = ROOT / "eval" / "questions.jsonl"
DEFAULT_CLAIMS = ROOT / "eval" / "claims.jsonl"
DEFAULT_DOCS = ROOT / "sample_docs"

# Minimum scores for --gate. CI runs the offline configuration on every push, so these
# are tuned to it: they catch regressions in chunking, BM25, fusion and verification.
GATES = {
    "retrieval.hybrid+adaptive rerank top 10.recall@5": 0.95,
    "retrieval.hybrid+adaptive rerank top 10.mrr": 0.90,
    "answer.correct": 0.85,
    "answer.raw_faithfulness": 0.95,
    "answer.citation_accuracy": 0.90,
    "answer.span_accuracy": 1.0,
    "answer.abstain_off_topic": 1.0,
    "answer.abstain_near_miss": 0.30,
    "claims.supported": 1.0,
    "claims.wrong_number": 1.0,
    "claims.wrong_number_word": 1.0,
    "claims.wrong_unit": 1.0,
    "claims.negation": 0.8,
    "claims.invented": 1.0,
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
    # Unanswerable only: "near_miss" asks about a covered topic, "off_topic" does not.
    kind: str | None = None
    # RAG_MIN_RELEVANCE is chosen on "dev" and reported on "test".
    split: str = "test"


def load_questions(path: Path) -> list[Question]:
    return [Question(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def _norm(text: str) -> str:
    return normalise_numbers(text.lower().replace("’", "'"))


def contains_all(answer: str, needles: list[str]) -> bool:
    a = _norm(answer)
    # Whole numbers only: "5" must not match inside "15" or "500".
    return all(re.search(rf"(?<!\w){re.escape(_norm(n))}(?!\d)", a) for n in needles)


def quote_is_at_cited_lines(c: Citation, docs: Path) -> bool:
    """Open the original file and check that the cited lines really contain the quote."""
    if c.lines is None:
        return False
    first, last = c.lines
    path = docs / c.chunk.source
    text = " ".join(path.read_text(encoding="utf-8").split("\n")[first - 1 : last])
    if path.suffix.lower() in {".html", ".htm"}:
        text = html.unescape(re.sub(r"<[^>]*>", " ", text))
    quote = c.quote.removeprefix("- ")
    return "".join(quote.split()) in "".join(text.split())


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
    store = build_store(settings, embedder.dim)
    bm25 = BM25Encoder(avg_doc_len=settings.bm25_avg_doc_len)
    ingestor = Ingestor(
        store,
        embedder,
        ChunkerConfig(
            settings.chunk_max_tokens, settings.chunk_overlap_tokens, settings.chunk_min_tokens
        ),
        bm25,
        settings.redact_pii,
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


def eval_claims(settings: Settings, claims_path: Path, docs: Path) -> dict:
    """Feed the citation checker claims whose verdict is known. True claims are reworded,
    false ones are broken in one specific way each, so the misses are visible by kind."""
    cfg = ChunkerConfig(
        settings.chunk_max_tokens, settings.chunk_overlap_tokens, settings.chunk_min_tokens
    )
    chunks: dict[str, list] = {}
    corpus = [
        c.text
        for p in sorted(x for x in docs.rglob("*") if x.suffix.lower() in SUPPORTED_SUFFIXES)
        for c in chunk_document(load_path(p, docs), cfg)
    ]
    out: dict[str, dict] = {}
    for line in claims_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        source, kind = row["source"], row["kind"]
        if source not in chunks:
            chunks[source] = chunk_document(load_path(docs / source, docs), cfg)
        target = Question("", "", True, source=source, heading=row["heading"])
        passages = [c.text for c in chunks[source] if _is_relevant(c, target)]
        accepted = heuristic_support(row["claim"], passages, settings.support_threshold)[0]
        k = out.setdefault(kind, {"claims": 0, "right": 0, "right_uncited": 0, "wrong": []})
        k["claims"] += 1
        if accepted == (kind == "supported"):
            k["right"] += 1
        else:
            k["wrong"].append(row["id"])
        # The same claim without a citation, against every passage of every document.
        found = find_support(row["claim"], corpus) is not None
        k["right_uncited"] += found == (kind == "supported")
    return out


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


async def eval_answers(
    answerer: Answerer, questions: list[Question], docs: Path
) -> tuple[dict, list]:
    rows = []
    for q in questions:
        r = await answerer.answer(q.question)
        claims = r.verification.claims
        cited = r.verification.citations
        lines_ok = [quote_is_at_cited_lines(c, docs) for c in cited]
        rows.append(
            {
                "id": q.id,
                "question": q.question,
                "answerable": q.answerable,
                "kind": q.kind,
                "split": q.split,
                "abstain_reason": r.abstain_reason,
                "raw_answer": r.raw_answer,
                "citations": [
                    {"source": c.chunk.source, "lines": c.lines, "quote": c.quote} for c in cited
                ],
                "spans": len(lines_ok),
                "spans_ok": sum(lines_ok),
                "quote_has_fact": contains_all(
                    " ".join(c.quote for c in cited), q.must_include or []
                ),
                "answer": r.answer,
                "abstained": r.abstained,
                "correct": q.answerable
                and not r.abstained
                and contains_all(r.answer, q.must_include or []),
                "cites_expected_source": any(c.chunk.source == q.source for c in cited),
                "supported_claims": sum(c.supported and not c.repaired for c in claims),
                "repaired_claims": sum(c.supported and c.repaired for c in claims),
                "claims": len(claims),
                "dropped_claims": sum(not c.supported for c in claims),
                "latency_ms": r.timings_ms.get("total", 0.0),
                "top_relevance": r.top_relevance,
            }
        )
    ans = [x for x in rows if x["answerable"]]
    unans = [x for x in rows if not x["answerable"]]
    total = max(1, sum(x["claims"] for x in rows))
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
        # Of all sentences the model wrote: its own citation supports it, the checker
        # found the right passage instead, or it was removed.
        "raw_faithfulness": round(sum(x["supported_claims"] for x in rows) / total, 3),
        "repaired": round(sum(x["repaired_claims"] for x in rows) / total, 3),
        "removed": round(sum(x["dropped_claims"] for x in rows) / total, 3),
        # Answered questions that cite the right document.
        "citation_accuracy": round(
            sum(x["cites_expected_source"] for x in ans if not x["abstained"])
            / max(1, sum(not x["abstained"] for x in ans)),
            3,
        ),
        # Citations whose quote is found at the cited lines of the original file.
        "span_accuracy": round(
            sum(x["spans_ok"] for x in rows) / max(1, sum(x["spans"] for x in rows)), 3
        ),
        "spans": sum(x["spans"] for x in rows),
        # Answered questions where the quotes alone already contain the expected fact.
        "quote_has_fact": round(
            sum(x["quote_has_fact"] for x in ans if not x["abstained"])
            / max(1, sum(not x["abstained"] for x in ans)),
            3,
        ),
        "abstain_unanswerable": _rate(unans),
        "abstain_off_topic": _rate([x for x in unans if x["kind"] == "off_topic"]),
        "abstain_near_miss": _rate([x for x in unans if x["kind"] == "near_miss"]),
        # The half of the questions that was not used to choose RAG_MIN_RELEVANCE.
        "abstain_unanswerable_test": _rate([x for x in unans if x["split"] == "test"]),
        "false_abstain_test": _rate([x for x in ans if x["split"] == "test"]),
        "false_abstain": round(sum(x["abstained"] for x in ans) / len(ans), 3),
        "p50_ms": round(_pct(lat, 50), 1),
        "p95_ms": round(_pct(lat, 95), 1),
    }
    return summary, rows


def _rate(rows: list[dict]) -> float:
    return round(sum(x["abstained"] for x in rows) / max(1, len(rows)), 3)


def to_markdown(report: dict) -> str:
    lines = [
        f"### Evaluation ({report['config']})",
        "",
        f"{report['questions']} questions ({report['answerable']} answerable, "
        f"{report['questions'] - report['answerable']} not covered by the documents), "
        f"{report['chunks']} chunks.",
        "",
    ]
    if report["retrieval"]:
        lines += [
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
        f"| Sentences the model cited correctly | {a['raw_faithfulness']:.2f} |",
        f"| Sentences whose missing or wrong citation was repaired | {a['repaired']:.2f} |",
        f"| Sentences removed as unsupported | {a['removed']:.2f} |",
        f"| Cites the right document | {a['citation_accuracy']:.2f} |",
        f"| Quote found at the cited lines of the original file ({a['spans']} citations) "
        f"| {a['span_accuracy']:.2f} |",
        f"| The quotes alone contain the expected facts | {a['quote_has_fact']:.2f} |",
        f"| Refuses: question off topic | {a['abstain_off_topic']:.2f} |",
        f"| Refuses: topic covered, fact missing | {a['abstain_near_miss']:.2f} |",
        f"| Refuses although the documents have the answer | {a['false_abstain']:.2f} |",
        f"| Refuses uncovered questions, held-out half | {a['abstain_unanswerable_test']:.2f} |",
        f"| Refuses covered questions, held-out half | {a['false_abstain_test']:.2f} |",
        f"| Latency p50 / p95 (ms) | {a['p50_ms']} / {a['p95_ms']} |",
    ]
    if a.get("relevance_unanswerable_max") is not None:
        lines += [
            "",
            f"Best-passage relevance: 10th percentile for covered questions "
            f"{a['relevance_answerable_p10']}, highest for uncovered questions "
            f"{a['relevance_unanswerable_max']} (calibrates `RAG_MIN_RELEVANCE`).",
        ]
    lines += [
        "",
        "**Citation checker** (claims with a known verdict)",
        "",
        "| Claim | Judged correctly | Same, citation missing |",
        "|---|---|---|",
    ]
    lines += [
        f"| {k} | {v['right']} / {v['claims']} | {v['right_uncited']} / {v['claims']} |"
        for k, v in report["claims"].items()
    ]
    return "\n".join(lines)


def flatten(report: dict) -> dict[str, float]:
    flat = {f"answer.{k}": v for k, v in report["answer"].items()}
    flat |= {f"claims.{k}": v["right"] / v["claims"] for k, v in report["claims"].items()}
    for name, m in report["retrieval"].items():
        for k, v in m.items():
            if isinstance(v, int | float) and not isinstance(v, bool):
                flat[f"retrieval.{name}.{k}"] = v
    return flat


def _cpu_model() -> str:
    try:
        info = Path("/proc/cpuinfo").read_text()
        return re.search(r"model name\s*:\s*(.+)", info).group(1)
    except (OSError, AttributeError):
        return platform.processor() or "unknown CPU"


async def run(
    settings: Settings, questions_path: Path, docs: Path, answers_only: bool = False
) -> tuple[dict, list]:
    questions = load_questions(questions_path)
    async with httpx.AsyncClient(timeout=settings.llm_timeout_s) as http:
        t0 = time.perf_counter()
        retriever, answerer, n_chunks = build_pipeline(settings, docs, http)
        retrieval = {} if answers_only else eval_retrieval(retriever, questions)
        answer, rows = await eval_answers(answerer, questions, docs)
    emb = settings.embedding_model if settings.embedder == "fastembed" else "hashing"
    rr = settings.reranker_model if settings.reranker == "cross-encoder" else settings.reranker
    config = f"store={settings.store}, embedder={emb}, reranker={rr}, llm={answerer.llm.name}"
    report = {
        "config": config,
        "min_relevance": settings.min_relevance,
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "machine": f"{_cpu_model()}, {platform.system()} {platform.machine()}, "
        f"{os.cpu_count()} CPUs, Python {platform.python_version()}",
        "questions": len(questions),
        "answerable": sum(q.answerable for q in questions),
        "chunks": n_chunks,
        "retrieval": retrieval,
        "answer": answer,
        "claims": eval_claims(settings, DEFAULT_CLAIMS, docs) if docs == DEFAULT_DOCS else {},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    return report, rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    ap.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    ap.add_argument("--offline", action="store_true", help="no model downloads, no LLM")
    ap.add_argument("--store", choices=["qdrant", "chroma"], default="qdrant")
    ap.add_argument("--answers-only", action="store_true", help="skip the retrieval table")
    ap.add_argument("--gate", action="store_true", help="exit 1 if a score is below its gate")
    ap.add_argument("--out", type=Path, help="write report.json and answers.jsonl here")
    args = ap.parse_args(argv)

    overrides = {
        "store": args.store,
        "qdrant_path": ":memory:",
        "qdrant_url": None,
        "chroma_path": ":memory:",
    }
    if args.offline:
        overrides |= {"embedder": "hashing", "reranker": "lexical", "llm_provider": "extractive"}
    settings = Settings(**overrides)

    report, rows = asyncio.run(run(settings, args.questions, args.docs, args.answers_only))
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
