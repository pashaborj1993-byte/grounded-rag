"""Structure-aware chunking.

Strategy, in order of preference:
1. Never cross a heading boundary: each chunk belongs to exactly one section, so its
   citation (document > heading path > page) is precise.
2. Inside a section, pack whole paragraphs up to ``max_tokens``.
3. A paragraph that is too long is split on sentence boundaries; a sentence that is
   still too long is split on words as a last resort.
4. Consecutive chunks of the same section overlap by ~``overlap_tokens`` (whole
   sentences), so facts that straddle a boundary stay retrievable.
5. Tiny sections (< ``min_tokens``) are merged into the following sibling section,
   so a two-line heading does not become a useless standalone chunk.

Token counts are approximated with a word/punctuation regex. That is within ~15% of
BPE tokenizers for English prose and keeps the chunker dependency-free and fast.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from grounded_rag.models import Chunk, Document, Section

_TOKEN = re.compile(r"\w+|[^\w\s]")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")


def count_tokens(text: str) -> int:
    return len(_TOKEN.findall(text))


@dataclass(frozen=True)
class ChunkerConfig:
    max_tokens: int = 350
    overlap_tokens: int = 50
    min_tokens: int = 30

    def __post_init__(self) -> None:
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if not 0 <= self.overlap_tokens < self.max_tokens:
            raise ValueError("overlap_tokens must be >= 0 and < max_tokens")


Span = tuple[int, int]  # character range [start, end) in the section text


def _spans(sep: re.Pattern, text: str, span: Span) -> list[Span]:
    """``sep.split`` on part of ``text``, as trimmed ranges instead of copies. Ranges keep
    the link to the original text, which is what lets a citation name its source lines."""
    out: list[Span] = []
    start = span[0]
    bounds = [m.span() for m in sep.finditer(text, *span)] + [(span[1], span[1])]
    for sep_start, sep_end in bounds:
        piece = text[start:sep_start]
        if piece.strip():
            lead = len(piece) - len(piece.lstrip())
            out.append((start + lead, start + len(piece.rstrip())))
        start = sep_end
    return out


def _split_long(text: str, span: Span, max_tokens: int) -> list[Span]:
    """Split one oversized paragraph into sentence-or-word pieces that each fit."""
    pieces: list[Span] = []
    for sent in _spans(_SENTENCE_SPLIT, text, span):
        if count_tokens(text[slice(*sent)]) <= max_tokens:
            pieces.append(sent)
            continue
        cur: Span | None = None
        used = 0
        for m in re.compile(r"\S+").finditer(text, *sent):
            n = count_tokens(m.group())
            if cur and used + n > max_tokens:
                pieces.append(cur)
                cur = None
            cur, used = ((cur[0], m.end()), used + n) if cur else (m.span(), n)
        if cur:
            pieces.append(cur)
    return pieces


def _units(text: str, max_tokens: int) -> list[Span]:
    """Paragraphs, with oversized ones broken into sentences."""
    units: list[Span] = []
    for para in _spans(_PARAGRAPH_SPLIT, text, (0, len(text))):
        if count_tokens(text[slice(*para)]) <= max_tokens:
            units.append(para)
        else:
            units.extend(_split_long(text, para, max_tokens))
    return units


def _overlap_tail(text: str, span: Span, overlap_tokens: int) -> Span | None:
    """Last whole sentences of ``text[span]`` that fit in ``overlap_tokens``."""
    if overlap_tokens <= 0:
        return None
    start = None
    total = 0
    for sent in reversed(_spans(_SENTENCE_SPLIT, text, span)):
        total += count_tokens(text[slice(*sent)])
        if total > overlap_tokens:
            break
        start = sent[0]
    return None if start is None else (start, span[1])


def _join_lines(sections: list[Section]) -> list[int]:
    """Line numbers for section texts joined by a blank line."""
    if not all(s.lines for s in sections):
        return []
    out: list[int] = []
    for s in sections:
        out += [0, *s.lines] if out else s.lines
    return out


def _merge_tiny_sections(sections: list[Section], min_tokens: int) -> list[Section]:
    merged: list[Section] = []
    carry: Section | None = None
    for sec in sections:
        if carry is not None:
            headed = _with_heading(carry)
            sec = Section(
                heading_path=sec.heading_path
                if len(sec.heading_path) >= len(carry.heading_path)
                else carry.heading_path,
                text=headed.text + "\n\n" + sec.text,
                page=carry.page if carry.page is not None else sec.page,
                lines=_join_lines([headed, sec]),
            )
            carry = None
        if count_tokens(sec.text) < min_tokens:
            carry = sec
            continue
        merged.append(sec)
    if carry is not None:
        if merged:
            last, headed = merged[-1], _with_heading(carry)
            merged[-1] = Section(
                heading_path=last.heading_path,
                text=last.text + "\n\n" + headed.text,
                page=last.page,
                lines=_join_lines([last, headed]),
            )
        else:
            merged.append(carry)
    return merged


def _with_heading(sec: Section) -> Section:
    """When a tiny section is folded into a neighbour, keep its heading, as a paragraph of
    its own so that a quote from the section does not start with it."""
    if not sec.heading_path:
        return sec
    return sec.model_copy(
        update={
            "text": f"{sec.heading_path[-1]}:\n\n{sec.text}",
            "lines": [0, 0, *sec.lines] if sec.lines else [],
        }
    )


def chunk_document(doc: Document, cfg: ChunkerConfig | None = None) -> list[Chunk]:
    cfg = cfg or ChunkerConfig()
    chunks: list[Chunk] = []
    position = 0

    for sec in _merge_tiny_sections(doc.sections, cfg.min_tokens):
        units = _units(sec.text, cfg.max_tokens)
        cur: list[Span] = []
        cur_tokens = 0

        def emit(parts: list[Span], sec: Section = sec) -> None:
            nonlocal position
            if not parts:
                return
            text = "\n\n".join(sec.text[a:b] for a, b in parts)
            lines: list[int] = []
            for a, b in parts if sec.lines else []:
                first, last = sec.text.count("\n", 0, a), sec.text.count("\n", 0, b)
                lines += [0] * bool(lines) + sec.lines[first : last + 1]
            digest = hashlib.sha1(f"{doc.doc_id}:{position}:{text}".encode()).hexdigest()
            chunks.append(
                Chunk(
                    chunk_id=digest[:32],
                    doc_id=doc.doc_id,
                    source=doc.source,
                    title=doc.title,
                    heading_path=sec.heading_path,
                    text=text,
                    page=sec.page,
                    position=position,
                    token_count=count_tokens(text),
                    lines=lines,
                )
            )
            position += 1

        for unit in units:
            n = count_tokens(sec.text[slice(*unit)])
            if cur and cur_tokens + n > cfg.max_tokens:
                emit(cur)
                tail = _overlap_tail(sec.text, cur[-1], cfg.overlap_tokens)
                cur = [tail] if tail else []
                cur_tokens = count_tokens(sec.text[slice(*tail)]) if tail else 0
                # Drop the overlap if it would push the next unit over the limit.
                if cur and cur_tokens + n > cfg.max_tokens:
                    cur, cur_tokens = [], 0
            cur.append(unit)
            cur_tokens += n
        emit(cur)

    return chunks
