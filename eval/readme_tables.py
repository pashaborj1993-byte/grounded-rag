"""Fill the result tables in README.md from the committed runs in eval/results/.

python eval/readme_tables.py            # rewrite the tables
python eval/readme_tables.py --check    # exit 1 if README and results disagree (a test)
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval" / "results"
RUNS = [
    ("No model (quotes sentences)", "extractive"),
    ("Llama 3.2 3B", "llama3.2-3b"),
    ("Qwen 2.5 3B", "qwen2.5-3b"),
]
STAGES = {
    "dense": "Dense only (bge-small)",
    "bm25": "BM25 only",
    "hybrid": "Hybrid (RRF)",
    "hybrid+rerank top 20": "Hybrid + rerank top 20",
    "hybrid+rerank top 10": "Hybrid + rerank top 10",
    "hybrid+adaptive rerank top 10": "**Hybrid + adaptive rerank top 10 (default)**",
}
CLAIMS = {
    "supported": "True, in other words",
    "wrong_number": "Wrong number",
    "wrong_number_word": "Wrong number, spelled out",
    "wrong_unit": "Right number, wrong unit",
    "negation": "Opposite meaning",
    "invented": "Not in the source",
    "swapped_fact": "**Two facts of one passage mixed up**",
}


def row(*cells: object) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def pct(x: float) -> str:
    return f"{x:.0%}"


def tables() -> dict[str, str]:
    reports = {d: json.loads((RESULTS / d / "report.json").read_text()) for _, d in RUNS}
    base = reports["extractive"]

    retrieval = [
        row("Stage", "Recall@1", "Recall@5", "MRR", "Reranker runs", "p50 ms", "p95 ms"),
        row(*["---"] * 7),
    ]
    for key, name in STAGES.items():
        m = base["retrieval"][key]
        runs = pct(m["reranked"]) if m["reranked"] else "-"
        retrieval.append(
            row(
                name,
                *(f"{m[k]:.2f}" for k in ("recall@1", "recall@5", "mrr")),
                runs,
                f"{m['p50_ms']:.0f}" if m["p50_ms"] >= 1 else m["p50_ms"],
                f"{m['p95_ms']:.0f}" if m["p95_ms"] >= 1 else m["p95_ms"],
            )
        )

    answers = [row("", *(n for n, _ in RUNS)), row(*["---"] * (len(RUNS) + 1))]
    for name, key in [
        ("**Correct** (60 questions the documents answer)", "correct"),
        ("Refused although the documents have the answer", "false_abstain"),
        ("**Refused, topic covered but fact missing** (32)", "abstain_near_miss"),
        ("Refused, off topic (8)", "abstain_off_topic"),
        ("Answers that cite the right document", "citation_accuracy"),
        ("Quotes found at the cited lines of the original file", "span_accuracy"),
        ("Sentences: the model's own citation was right", "raw_faithfulness"),
        ("Sentences: missing or wrong citation repaired", "repaired"),
        ("Sentences: removed as unsupported", "removed"),
    ]:
        answers.append(row(name, *(pct(reports[d]["answer"][key]) for _, d in RUNS)))
    seconds = (f"{reports[d]['answer']['p50_ms'] / 1000:.2g} s" for _, d in RUNS)
    answers.append(row("Median time per question", *seconds))

    checker = [row("Claim", "Judged correctly", "Without a citation"), row(*["---"] * 3)]
    for key, name in CLAIMS.items():
        c = base["claims"][key]
        checker.append(
            row(name, f"{c['right']} of {c['claims']}", f"{c['right_uncited']} of {c['claims']}")
        )
    load = [
        f"{title}:\n\n{(RESULTS / 'load' / file).read_text().strip()}"
        for title, file in [
            ("Adaptive reranking (default)", "adaptive.md"),
            ("No reranking (`RAG_RERANKER=none`)", "no-rerank.md"),
        ]
    ]
    return {
        "retrieval": "\n".join(retrieval),
        "answers": "\n".join(answers),
        "checker": "\n".join(checker),
        "load": "\n\n".join(load),
    }


def render(readme: str) -> str:
    for name, body in tables().items():
        block = re.compile(rf"(<!-- {name}:start -->\n).*?(<!-- {name}:end -->)", re.S)
        readme, n = block.subn(lambda m, body=body: f"{m[1]}{body}\n{m[2]}", readme)
        if n != 1:
            raise SystemExit(f"README.md needs exactly one {name} block, found {n}")
    return readme


if __name__ == "__main__":
    path = ROOT / "README.md"
    before = path.read_text()
    after = render(before)
    if "--check" in sys.argv:
        sys.exit(
            "README tables are out of date: run eval/readme_tables.py" if after != before else 0
        )
    path.write_text(after)
