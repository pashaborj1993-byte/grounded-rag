"""Parse citations out of an answer and check that each cited source supports its claim.

A RAG answer can go wrong in three ways that matter to a reader:
1. A sentence states a fact but cites nothing.
2. A sentence cites a source that does not exist (e.g. [9] when there were 6).
3. A sentence cites a real source that does not say what the sentence claims, most
   often with a wrong number.

The heuristic verifier catches all three without another model call:
- every number in the claim must appear in the cited passage(s) (after normalising
  "1,500" -> "1500" and "three" -> "3"), which catches the most damaging hallucinations;
- a number must keep its unit: "30 hours" is not supported by "30 minutes";
- a claim that says the same as a source sentence must not flip its "not";
- enough of the claim's content words must appear in the cited passage(s)
  (stemmed token recall >= threshold).
It cannot catch everything (two facts swapped inside one passage, for example);
``eval/claims.jsonl`` measures what it catches and what it misses.
Small models often write a correct sentence and forget the marker, or cite the passage next
to the right one. Before a sentence is dropped, the checker looks for a retrieved passage
that supports it by the same rules and a stricter term overlap, and cites that one.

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
    repaired: bool = False  # the model's citation was missing or wrong; the checker set it


@dataclass
class Citation:
    n: int
    chunk: Chunk
    quote: str
    start: int  # the quote is chunk.text[start:end], with wrapped lines joined
    end: int
    lines: tuple[int, int] | None  # first and last line in the original file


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


_SMALL = dict(
    zip(
        "two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen".split(),
        range(2, 20),
        strict=True,
    )
)
_TENS = dict(
    zip(
        "twenty thirty forty fifty sixty seventy eighty ninety".split(),
        range(20, 100, 10),
        strict=True,
    )
)
# "one" is left out on purpose: it is a pronoun more often than a quantity.
_NUMBER_WORD = re.compile(
    rf"\b(?:({'|'.join(_TENS)})(?:[- ](one|two|three|four|five|six|seven|eight|nine))?"
    rf"|({'|'.join(_SMALL)}))\b",
    re.I,
)


def normalise_numbers(text: str) -> str:
    """ "twenty-five days, 1,500 EUR" -> "25 days, 1500 EUR"."""

    def digits(m: re.Match) -> str:
        tens, unit, small = (g.lower() if g else None for g in m.groups())
        if small:
            return str(_SMALL[small])
        return str(_TENS[tens] + ({"one": 1} | _SMALL).get(unit, 0))

    return re.sub(r"(?<=\d),(?=\d{3})", "", _NUMBER_WORD.sub(digits, text))


_UNITS = {
    "ms": "millisecond",
    "%": "percent",
    "€": "eur",
    "euro": "eur",
    "$": "usd",
    "dollar": "usd",
}
_KNOWN_UNITS = {"millisecond", "second", "minute", "hour", "day", "week", "month", "year"} | set(
    _UNITS.values()
)
_QUANTITY = re.compile(r"(\d+(?:[.,]\d+)*)[\s-]*([a-z%€$]+)(?:\s+([a-z]+))?(?:\s+([a-z]+))?", re.I)


def _numbers(text: str) -> dict[str, set[str]]:
    """Numbers in ``text`` -> the units they are written with ("three working days" -> day)."""
    text = normalise_numbers(text)
    out: dict[str, set[str]] = {_canonical(n): set() for n in _NUMBER.findall(text)}
    for number, *words in _QUANTITY.findall(text):
        for w in words:
            w = w.lower()
            unit = _UNITS.get(w) or _UNITS.get(w.rstrip("s")) or w.rstrip("s")
            if unit in _KNOWN_UNITS:
                out[_canonical(number)].add(unit)
                break
            if w in {"per", "and", "or", "to", "in", "of", "from", "every", "a"}:
                break
    return out


def _canonical(n: str) -> str:
    n = n.replace(",", "")
    return n[:-2] if n.endswith(".0") else n


_NEGATION = re.compile(r"\b(?:not|never|no|cannot)\b|n't\b", re.I)
_EXCEPTION = re.compile(r"\b(?:except|unless|only|but|without|until)\b", re.I)


def _flips_negation(claim: str, passages: list[str]) -> bool:
    """True if a source sentence says nearly the same thing with the opposite polarity.
    Sentences with an exception clause are skipped: "not reimbursed, except at dinners"
    does support "reimbursed at dinners"."""
    q = set(tokenize(claim))
    negative = bool(_NEGATION.search(claim.replace("’", "'")))
    for p in passages:
        s = p[slice(*best_span(claim, p))]
        terms = set(tokenize(s))
        same = len(q & terms) / max(1, len(q | terms))
        if same >= 0.8 and not _EXCEPTION.search(s + " " + claim):
            return bool(_NEGATION.search(s.replace("’", "'"))) != negative
    return False


def best_span(claim: str, passage: str) -> tuple[int, int]:
    """Where in ``passage`` the sentence that best matches ``claim`` starts and ends."""
    q = set(tokenize(claim))
    flat = _SOFT_NEWLINE.sub(" ", passage)  # one character for one: offsets stay valid
    best, best_score, start = (0, len(passage)), -1, 0
    bounds = [m.span() for m in re.finditer(r"(?<=[.!?])\s+|\n+", flat)]
    for sep_start, sep_end in [*bounds, (len(flat), len(flat))]:
        sentence = flat[start:sep_start]
        if sentence.strip() and (score := len(q & set(tokenize(sentence)))) > best_score:
            lead = len(sentence) - len(sentence.lstrip())
            best, best_score = (start + lead, start + len(sentence.rstrip())), score
        start = sep_end
    return best


def cite(n: int, claim: str, chunk: Chunk) -> Citation:
    start, end = best_span(claim, chunk.text)
    quote = " ".join(chunk.text[start:end].split())
    return Citation(n, chunk, quote, start, end, chunk.source_lines(start, end))


def heuristic_support(claim: str, passages: list[str], threshold: float) -> tuple[bool, float, str]:
    joined = "\n".join(passages)
    said, known = _numbers(claim), _numbers(joined)
    if missing := said.keys() - known.keys():
        return False, 0.0, f"numbers not in source: {', '.join(sorted(missing))}"
    for n, units in said.items():
        if units and known[n] and not units <= known[n]:
            return False, 0.0, f"source gives {n} in {', '.join(sorted(known[n]))}"
    terms = set(tokenize(claim))
    if not terms:
        return True, 1.0, "no content words"
    recall = len(terms & set(tokenize(joined))) / len(terms)
    if recall < threshold:
        return False, recall, f"only {recall:.0%} of the claim's terms are in the source"
    if _flips_negation(claim, passages):
        return False, recall, "source says the opposite"
    return True, recall, "terms and numbers found in source"


# A repaired citation was not the model's own claim about its source, so it has to match
# more closely than a citation the model gave.
REPAIR_THRESHOLD = 0.75


def find_support(claim: str, passages: list[str]) -> int | None:
    """Index of the passage that best supports ``claim``, or None."""
    best, best_score = None, 0.0
    for i, p in enumerate(passages):
        ok, score, _ = heuristic_support(claim, [p], REPAIR_THRESHOLD)
        if ok and tokenize(claim) and score > best_score:
            best, best_score = i, score
    return best


def _repair(c: Claim, sources: list[Chunk]) -> bool:
    i = find_support(c.text, [s.text for s in sources])
    if i is None:
        return False
    c.citations, c.repaired = [i + 1], True
    body = c.text.rstrip()
    end = body[-1] if body[-1] in ".!?" else ""
    c.raw = f"{body[: len(body) - len(end)]} [{i + 1}]{end}"
    return True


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
                continue
            if _repair(c, sources):
                pending.append(c)

        if self.llm is not None and pending:
            await self._llm_judge(pending, sources)
        else:
            for c in pending:
                self._check(c, sources)
                if not c.supported and not c.repaired and _repair(c, sources):
                    self._check(c, sources)
        for c in claims:
            if c.supported and c.repaired:
                c.reason = "citation was missing or wrong, matched to this source"

        used: dict[int, Citation] = {}
        for c in claims:
            if not c.supported:
                continue
            for n in c.citations:
                if n not in used:
                    used[n] = cite(n, c.text, sources[n - 1])
        return Verification(claims=claims, citations=[used[n] for n in sorted(used)])

    def _check(self, c: Claim, sources: list[Chunk]) -> None:
        passages = [sources[n - 1].text for n in c.citations]
        c.supported, c.score, c.reason = heuristic_support(c.text, passages, self.threshold)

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
            if i in verdicts:
                c.supported = bool(verdicts[i].get("supported"))
                c.score = 1.0 if c.supported else 0.0
                c.reason = f"llm judge: {verdicts[i].get('reason', '')}".strip()
            else:
                self._check(c, sources)


def render_verified(v: Verification) -> str:
    """The answer rebuilt from supported claims only (markers kept)."""
    kept = [c.raw for c in v.claims if c.supported]
    return " ".join(kept) if kept else ABSTAIN
