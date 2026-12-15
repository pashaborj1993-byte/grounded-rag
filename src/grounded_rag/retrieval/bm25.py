"""BM25 as a Qdrant sparse vector.

Classic BM25 scores a document d for query q as

    sum over t in q:  IDF(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avgdl))

The term-frequency part depends only on the document, so we compute it at index time
and store it as the sparse vector's value for that term. The IDF part depends on the
whole corpus, so Qdrant computes it at query time (``Modifier.IDF``), which keeps it
correct as documents are added or removed, with no re-indexing and no shared state in
the API. Query vectors are just 1.0 per unique query term.

Term ids are a stable 31-bit hash of the (lower-cased, lightly stemmed) token, so no
vocabulary has to be stored or synchronised between replicas.
"""

from __future__ import annotations

import re
import zlib
from collections import Counter
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9]+(?:[.'][a-z0-9]+)*")

# Small English stop-word list: words that carry no retrieval signal.
STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from had has have how i if in into is it
    its me my no not of on or our so than that the their them then there these they this to
    was we were what when where which who why will with you your""".split()
)


def _stem(token: str) -> str:
    """Very light suffix stripping (plural / -ing / -ed). Enough to match 'limits' and
    'limit' without the surprises of a full stemmer on product names and numbers."""
    if token.isdigit() or len(token) <= 3:
        return token
    for suffix, min_len in (("ies", 5), ("ing", 6), ("ed", 5), ("es", 5), ("s", 4)):
        if token.endswith(suffix) and len(token) >= min_len:
            if suffix == "ies":
                return token[:-3] + "y"
            if suffix == "es" and not token.endswith(("ses", "xes", "zes", "ches", "shes")):
                return token[:-1]
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    tokens = []
    for raw in _TOKEN.findall(text.lower()):
        raw = raw.replace("'", "")
        if raw in STOPWORDS:
            continue
        tokens.append(_stem(raw))
    return tokens


def term_id(term: str) -> int:
    return zlib.crc32(term.encode("utf-8")) & 0x7FFFFFFF


@dataclass(frozen=True)
class SparseVec:
    indices: list[int]
    values: list[float]


@dataclass(frozen=True)
class BM25Encoder:
    k1: float = 1.2
    b: float = 0.75
    avg_doc_len: float = 200.0  # tokens; close to our chunk size after stop-word removal

    def encode_document(self, text: str) -> SparseVec:
        tokens = tokenize(text)
        if not tokens:
            return SparseVec([], [])
        tf = Counter(term_id(t) for t in tokens)
        norm = self.k1 * (1 - self.b + self.b * len(tokens) / self.avg_doc_len)
        idx = sorted(tf)
        return SparseVec(idx, [tf[i] * (self.k1 + 1) / (tf[i] + norm) for i in idx])

    def encode_query(self, text: str) -> SparseVec:
        idx = sorted({term_id(t) for t in tokenize(text)})
        return SparseVec(idx, [1.0] * len(idx))
