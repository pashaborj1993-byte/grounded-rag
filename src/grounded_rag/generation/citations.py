"""Parse citations out of an answer and check that each cited source supports its claim.

A RAG answer can go wrong in three ways that matter to a reader:
1. A sentence states a fact but cites nothing.
2. A sentence cites a source that does not exist (e.g. [9] when there were 6).
3. A sentence cites a real source that does not say what the sentence claims, most
   often with a wrong number.

The heuristic verifier catches all three without another model call:
- every number in the claim must appear in the cited passage(s) (after normalising
  "1,500" -> "1500"), which catches the most damaging hallucinations;
- enough of the claim's content words must appear in the cited passage(s)
  (stemmed token recall >= threshold).
The optional LLM verifier asks the model to judge each claim against its passages.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from grounded_rag.generation.llm import LLM, Message
from grounded_rag.generation.prompt import ABSTAIN
from grounded_rag.models import Chunk
from grounded_rag.retrieval.bm25 import tokenize

_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(*\-])|\n")
# Blank lines and list items are real breaks; any other newline is just line wrapping.
_SOFT_NEWLINE = re.compile(r"(?<!\n)\n(?!\n|\s*(?:[-*•]|\d+[.)])\s)")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass
class Claim:
    text: str  # sentence without citation markers
    raw: str  # sentence as written, with markers
    citations: list[int]
    supported: bool = False
    score: float = 0.0
    reason: str = ""


@dataclass
class Citation:
    n: int
    chunk: Chunk
    quote: str


@dataclass
class Verification:
    claims: list[Claim]
    citations: list[Citation] = field(default_factory=list)

    @property
    def grounded(self) -> bool:
        return bool(self.claims) and all(c.supported for c in self.claims)


def is_abstention(text: str) -> bool:
    return "don't know based on the provided documents" in text.lower().replace("’", "'")


def parse_claims(answer: str) -> list[Claim]:
    claims = []
    for raw in _SENTENCE.split(_SOFT_NEWLINE.sub(" ", answer.strip())):
        raw = raw.strip()
        if not raw or not re.search(r"\w", raw):
            continue
        nums = [int(n) for m in _MARKER.findall(raw) for n in re.split(r"\s*,\s*", m)]
        text = re.sub(r"\s+([.,;:!?])", r"\1", _MARKER.sub("", raw)).strip()
        if not re.search(r"\w", text):  # a dangling "[2]." fragment: attach to previous
            if claims:
                claims[-1].citations += [n for n in nums if n not in claims[-1].citations]
                claims[-1].raw += " " + raw
            continue
        claims.append(Claim(text=text, raw=raw, citations=list(dict.fromkeys(nums))))
    return claims


def _norm_numbers(text: str) -> set[str]:
    out = set()
    for n in _NUMBER.findall(text):
        n = n.replace(",", "")
        out.add(n[:-2] if n.endswith(".0") else n)
    return out


def best_quote(claim: str, passage: str) -> str:
    q = set(tokenize(claim))
    flat = _SOFT_NEWLINE.sub(" ", passage)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", flat) if s.strip()]
    if not sentences:
        return passage[:200]
    return max(sentences, key=lambda s: len(q & set(tokenize(s))))


def heuristic_support(claim: str, passages: list[str], threshold: float) -> tuple[bool, float, str]:
    joined = "\n".join(passages)
    missing = _norm_numbers(claim) - _norm_numbers(joined)
    if missing:
        return False, 0.0, f"numbers not in source: {', '.join(sorted(missing))}"
    terms = set(tokenize(claim))
    if not terms:
        return True, 1.0, "no content words"
    recall = len(terms & set(tokenize(joined))) / len(terms)
    if recall < threshold:
        return False, recall, f"only {recall:.0%} of the claim's terms are in the source"
    return True, recall, "terms and numbers found in source"


class CitationVerifier:
    def __init__(self, threshold: float = 0.5, llm: LLM | None = None) -> None:
        self.threshold = threshold
        self.llm = llm  # set to use the LLM judge instead of the heuristic

    async def verify(self, answer: str, sources: list[Chunk]) -> Verification:
        claims = parse_claims(answer)
        if is_abstention(answer):
            return Verification(claims=[])

        pending: list[Claim] = []
        for c in claims:
            if not c.citations:
                c.reason = "no citation"
            elif bad := [n for n in c.citations if not 1 <= n <= len(sources)]:
                c.reason = f"cites unknown source {bad}"
            else:
                pending.append(c)

        if self.llm is not None and pending:
            await self._llm_judge(pending, sources)
        else:
            for c in pending:
                passages = [sources[n - 1].text for n in c.citations]
                c.supported, c.score, c.reason = heuristic_support(c.text, passages, self.threshold)

        used: dict[int, Citation] = {}
        for c in claims:
            if not c.supported:
                continue
            for n in c.citations:
                if n not in used:
                    used[n] = Citation(n, sources[n - 1], best_quote(c.text, sources[n - 1].text))
        return Verification(claims=claims, citations=[used[n] for n in sorted(used)])

    async def _llm_judge(self, claims: list[Claim], sources: list[Chunk]) -> None:
        items = [
            {
                "id": i,
                "claim": c.text,
                "sources": {n: sources[n - 1].text for n in c.citations},
            }
            for i, c in enumerate(claims)
        ]
        prompt = (
            "For each item, decide if the cited sources fully support the claim, including "
            "every number. Answer with JSON only: a list of objects "
            '{"id": <id>, "supported": true|false, "reason": "<short>"}.\n\n'
            + json.dumps(items, ensure_ascii=False)
        )
        try:
            text = await self.llm.complete([Message("user", prompt)], max_tokens=600)
            verdicts = {v["id"]: v for v in json.loads(text[text.find("[") : text.rfind("]") + 1])}
        except Exception:  # judge failed: fall back to the heuristic, never to "supported"
            verdicts = {}
        for i, c in enumerate(claims):
            passages = [sources[n - 1].text for n in c.citations]
            h_ok, h_score, h_reason = heuristic_support(c.text, passages, self.threshold)
            if i in verdicts:
                c.supported = bool(verdicts[i].get("supported"))
                c.score = 1.0 if c.supported else 0.0
                c.reason = f"llm judge: {verdicts[i].get('reason', '')}".strip()
            else:
                c.supported, c.score, c.reason = h_ok, h_score, h_reason


def render_verified(v: Verification) -> str:
    """The answer rebuilt from supported claims only (markers kept)."""
    kept = [c.raw for c in v.claims if c.supported]
    return " ".join(kept) if kept else ABSTAIN
