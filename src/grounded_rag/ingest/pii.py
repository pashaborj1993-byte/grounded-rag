"""Optional redaction of personal data before a document is chunked (``RAG_REDACT_PII``).

It runs first in the pipeline, so redacted values never reach the embeddings, the vector
store, or a hosted LLM. It covers identifiers with a fixed shape and, where there is one,
a checksum. It does NOT find names, addresses or health data: that needs a trained
model and a human check, so treat this as one layer and not as anonymisation.
"""

from __future__ import annotations

import re

from grounded_rag.models import Document

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b")
_CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
# International (+41 44 123 45 67) or national with a leading 0 and separators.
_PHONE = re.compile(r"(?<![\w.])(?:\+|00)[1-9]\d{0,2}(?:[ ./-]?\(?\d{1,4}\)?){2,6}\d(?!\w)")
_PHONE_NATIONAL = re.compile(r"(?<![\w.:])0\d{1,3}(?:[ /]\d{2,4}){2,4}(?!\w)")


def _iban_ok(m: re.Match) -> bool:
    s = m.group().replace(" ", "")
    if not 15 <= len(s) <= 34:
        return False
    return int("".join(str(int(c, 36)) for c in s[4:] + s[:4])) % 97 == 1


def _luhn_ok(m: re.Match) -> bool:
    digits = [int(c) for c in m.group() if c.isdigit()][::-1]
    return sum(d if i % 2 == 0 else sum(divmod(2 * d, 10)) for i, d in enumerate(digits)) % 10 == 0


def redact(text: str) -> str:
    text = _EMAIL.sub("[EMAIL]", text)
    text = _IBAN.sub(lambda m: "[IBAN]" if _iban_ok(m) else m.group(), text)
    text = _CARD.sub(lambda m: "[CARD]" if _luhn_ok(m) else m.group(), text)
    text = _PHONE.sub("[PHONE]", text)
    return _PHONE_NATIONAL.sub("[PHONE]", text)


def redact_document(doc: Document) -> Document:
    """Patterns never span lines, so a citation's line numbers stay valid."""
    sections = [
        s.model_copy(
            update={"text": redact(s.text), "heading_path": [redact(h) for h in s.heading_path]}
        )
        for s in doc.sections
    ]
    return doc.model_copy(update={"title": redact(doc.title), "sections": sections})
