import asyncio

import pytest

from grounded_rag.generation.citations import (
    CitationVerifier,
    cite,
    heuristic_support,
    parse_claims,
    render_verified,
)
from grounded_rag.generation.llm import Message
from grounded_rag.generation.prompt import ABSTAIN
from grounded_rag.models import Chunk


def _chunk(text: str, n: int = 0) -> Chunk:
    return Chunk(
        chunk_id=f"c{n}",
        doc_id="d",
        source="hr.md",
        title="Handbook",
        heading_path=["Time off"],
        text=text,
        position=n,
        token_count=len(text.split()),
    )


SOURCES = [
    _chunk("Full-time employees receive 28 days of paid time off per calendar year.", 0),
    _chunk("Up to 5 unused days can be carried over. Carried-over days expire on 31 March.", 1),
    _chunk("The annual learning budget is 1,500 EUR for courses, books and conferences.", 2),
]


def verify(answer: str, **kw):
    return asyncio.run(CitationVerifier(**kw).verify(answer, SOURCES))


def test_parse_claims_and_markers():
    claims = parse_claims("You get 28 days [1]. Up to 5 carry over [2][1]. Budget is set [2, 3].")
    assert [c.citations for c in claims] == [[1], [2, 1], [2, 3]]
    assert claims[0].text == "You get 28 days."


def test_dangling_marker_attaches_to_previous_sentence():
    claims = parse_claims("Employees get 28 days. [1]")
    assert len(claims) == 1 and claims[0].citations == [1]


def test_supported_answer():
    v = verify("Full-time employees receive 28 days of paid time off per year [1].")
    assert v.grounded
    assert v.citations[0].n == 1 and "28 days" in v.citations[0].quote


def test_wrong_number_is_caught():
    v = verify("Full-time employees receive 30 days of paid time off per year [1].")
    assert not v.grounded
    assert "30" in v.claims[0].reason


def test_number_formatting_is_normalised():
    ok, _, _ = heuristic_support("The learning budget is 1500 EUR.", [SOURCES[2].text], 0.5)
    assert ok


def test_wrong_source_is_caught():
    v = verify("Full-time employees receive 14 days of paid time off [3].")
    assert not v.claims[0].supported


def test_uncited_and_out_of_range_citations():
    v = verify("Employees get a free company car. Pets are welcome on Fridays [7].")
    assert [c.reason for c in v.claims] == ["no citation", "cites unknown source [7]"]
    assert not any(c.repaired for c in v.claims)
    assert render_verified(v) == ABSTAIN


def test_unsupported_sentences_are_dropped():
    v = verify(
        "Employees receive 28 days of paid time off [1]. "
        "Unused days can be paid out in cash at 150 EUR per day [2]."
    )
    assert [c.supported for c in v.claims] == [True, False]
    assert render_verified(v) == "Employees receive 28 days of paid time off [1]."


def test_abstention_has_no_claims():
    assert verify(ABSTAIN).claims == []


class _Judge:
    name = "judge"

    def __init__(self, reply: str) -> None:
        self.reply = reply

    async def complete(self, messages: list[Message], max_tokens: int = 700) -> str:
        return self.reply


@pytest.mark.parametrize(
    "reply,expected",
    [
        ('[{"id": 0, "supported": false, "reason": "contradicts"}]', False),
        ('Sure! [{"id": 0, "supported": true}]', True),
        ("not json", True),  # falls back to the heuristic, which supports this claim
    ],
)
def test_llm_judge(reply, expected):
    v = asyncio.run(
        CitationVerifier(llm=_Judge(reply)).verify(
            "Full-time employees receive 28 days of paid time off [1].", SOURCES
        )
    )
    assert v.claims[0].supported is expected


def test_wrapped_lines_and_lists():
    claims = parse_claims(
        "Hotels cost 180 EUR in most cities and\n250 EUR in Zurich [1].\n\n"
        "- Item one [2].\n- Item two [3]."
    )
    assert [c.citations for c in claims] == [[1], [2], [3]]
    assert claims[0].text.startswith("Hotels cost 180 EUR in most cities and 250")


@pytest.mark.parametrize(
    "claim,source,ok",
    [
        ("Reviews take 3 days.", "Reviews take three working days.", True),
        ("Reviews take five days.", "Reviews take three working days.", False),
        ("The limit is twenty-five users.", "The limit is 25 users.", True),
        ("Access lasts 2 days.", "Access lasts 2 hours.", False),
        ("The budget is €1500.", "The budget is 1,500 EUR.", True),
        ("SMS codes are accepted.", "SMS codes are not accepted.", False),
        ("SMS codes aren't accepted.", "SMS codes are not accepted.", True),
        (
            "Alcohol is reimbursed at client dinners.",
            "Alcohol is not reimbursed, except at client dinners.",
            True,
        ),
    ],
)
def test_number_words_units_and_negation(claim, source, ok):
    assert heuristic_support(claim, [source], 0.5)[0] is ok


def test_citation_span_points_into_the_passage():
    text = "Intro line.\nHotels cost 180 EUR in most cities and\n250 EUR in Zurich. Book early."
    chunk = _chunk(text).model_copy(update={"lines": [7, 8, 9]})
    c = cite(1, "Hotels cost 250 EUR in Zurich.", chunk)
    assert " ".join(text[c.start : c.end].split()) == c.quote
    assert c.quote == "Hotels cost 180 EUR in most cities and 250 EUR in Zurich."
    assert c.lines == (8, 9)
    assert cite(1, "Book early.", _chunk(text)).lines is None  # no line data, as in a PDF


@pytest.mark.parametrize("marker", ["", " [3]", " [9]"])
def test_missing_or_wrong_citation_is_repaired(marker):
    v = verify(f"Full-time employees receive 28 days of paid time off{marker}.")
    claim = v.claims[0]
    assert claim.supported and claim.repaired and claim.citations == [1]
    assert render_verified(v) == "Full-time employees receive 28 days of paid time off [1]."
    assert [c.n for c in v.citations] == [1]


def test_repair_needs_the_facts_to_match():
    for bad in [
        "Full-time employees receive 30 days of paid time off.",
        "Full-time employees receive 28 weeks of paid time off.",
        "Employees can sell unused days back to the company.",
        "Yes.",
    ]:
        v = verify(bad)
        assert not v.claims[0].supported and v.citations == [], bad
