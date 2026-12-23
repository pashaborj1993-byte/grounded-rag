import pytest

from grounded_rag.ingest.loaders import load_bytes
from grounded_rag.ingest.pii import redact, redact_document
from tests.conftest import SAMPLE_DOCS


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Write to anna.meier+hr@firma.example.ch today", "Write to [EMAIL] today"),
        ("Call +41 44 668 18 00 or 0044 20 7946 0958.", "Call [PHONE] or [PHONE]."),
        ("Mobile 079 123 45 67", "Mobile [PHONE]"),
        ("IBAN CH93 0076 2011 6238 5295 7 is ours", "IBAN [IBAN] is ours"),
        ("Pay DE89370400440532013000.", "Pay [IBAN]."),
        ("Card 4111 1111 1111 1111 expires", "Card [CARD] expires"),
    ],
)
def test_redacts(text, expected):
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Card 4111 1111 1111 1112",  # fails the card checksum
        "Between 22:00 and 06:00, up to 5,000 EUR on 9 September 2026",
        "Order 20260909, 99.95% uptime, 1,000 requests",
    ],
)
def test_leaves_other_numbers_alone(text):
    assert redact(text) == text


def test_iban_needs_a_valid_checksum():
    assert "[IBAN]" not in redact("Ref CH93 0076 2011 6238 5295 8")


def test_redaction_keeps_the_rest_of_the_sample_documents_and_their_lines():
    for p in SAMPLE_DOCS.rglob("*.*"):
        doc = load_bytes(p.read_bytes(), p.name)
        clean = redact_document(doc)
        for before, after in zip(doc.sections, clean.sections, strict=True):
            assert after.text == before.text.replace("security@heliofreight.example", "[EMAIL]")
            assert after.lines == before.lines
