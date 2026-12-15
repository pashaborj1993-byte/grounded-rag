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


def _split_long(text: str, max_tokens: int) -> list[str]:
    """Split one oversized paragraph into sentence-or-word pieces that each fit."""
    pieces: list[str] = []
    for sentence in _SENTENCE_SPLIT.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        if count_tokens(sentence) <= max_tokens:
            pieces.append(sentence)
            continue
        words = sentence.split()
        cur: list[str] = []
        for w in words:
            if cur and count_tokens(" ".join([*cur, w])) > max_tokens:
                pieces.append(" ".join(cur))
                cur = []
            cur.append(w)
        if cur:
            pieces.append(" ".join(cur))
    return pieces


def _units(text: str, max_tokens: int) -> list[str]:
    """Paragraphs, with oversized ones broken into sentences."""
    units: list[str] = []
    for para in _PARAGRAPH_SPLIT.split(text):
        para = para.strip()
        if not para:
            continue
        if count_tokens(para) <= max_tokens:
            units.append(para)
        else:
            units.extend(_split_long(para, max_tokens))
    return units


def _overlap_tail(text: str, overlap_tokens: int) -> str:
    """Last whole sentences of ``text`` that fit in ``overlap_tokens``."""
    if overlap_tokens <= 0:
        return ""
    tail: list[str] = []
    total = 0
    for sentence in reversed(_SENTENCE_SPLIT.split(text)):
        n = count_tokens(sentence)
        if total + n > overlap_tokens:
            break
        tail.insert(0, sentence.strip())
        total += n
    return " ".join(tail)


def _merge_tiny_sections(sections: list[Section], min_tokens: int) -> list[Section]:
    merged: list[Section] = []
    carry: Section | None = None
    for sec in sections:
        if carry is not None:
            sec = Section(
                heading_path=sec.heading_path
                if len(sec.heading_path) >= len(carry.heading_path)
                else carry.heading_path,
                text=_with_heading(carry) + "\n\n" + sec.text,
                page=carry.page if carry.page is not None else sec.page,
            )
            carry = None
        if count_tokens(sec.text) < min_tokens:
            carry = sec
            continue
        merged.append(sec)
    if carry is not None:
        if merged:
            last = merged[-1]
            merged[-1] = Section(
                heading_path=last.heading_path,
                text=last.text + "\n\n" + _with_heading(carry),
                page=last.page,
            )
        else:
            merged.append(carry)
    return merged


def _with_heading(sec: Section) -> str:
    """When a tiny section is folded into a neighbour, keep its heading inline."""
    return f"{sec.heading_path[-1]}: {sec.text}" if sec.heading_path else sec.text


def chunk_document(doc: Document, cfg: ChunkerConfig | None = None) -> list[Chunk]:
    cfg = cfg or ChunkerConfig()
    chunks: list[Chunk] = []
    position = 0

    for sec in _merge_tiny_sections(doc.sections, cfg.min_tokens):
        units = _units(sec.text, cfg.max_tokens)
        cur: list[str] = []
        cur_tokens = 0

        def emit(parts: list[str], sec: Section = sec) -> None:
            nonlocal position
            text = "\n\n".join(parts).strip()
            if not text:
                return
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
                )
            )
            position += 1

        for unit in units:
            n = count_tokens(unit)
            if cur and cur_tokens + n > cfg.max_tokens:
                emit(cur)
                tail = _overlap_tail(cur[-1], cfg.overlap_tokens)
                cur, cur_tokens = ([tail], count_tokens(tail)) if tail else ([], 0)
                # Drop the overlap if it would push the next unit over the limit.
                if cur and cur_tokens + n > cfg.max_tokens:
                    cur, cur_tokens = [], 0
            cur.append(unit)
            cur_tokens += n
        emit(cur)

    return chunks
