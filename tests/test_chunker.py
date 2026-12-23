import pytest

from grounded_rag.ingest.chunker import ChunkerConfig, chunk_document, count_tokens
from grounded_rag.ingest.loaders import load_path, parse_markdown
from grounded_rag.models import Document, Section
from tests.conftest import SAMPLE_DOCS


def _doc(*sections: Section) -> Document:
    return Document(doc_id="d1", source="s.md", title="T", sections=list(sections))


def test_small_section_is_one_chunk():
    chunks = chunk_document(_doc(Section(heading_path=["A"], text="word " * 40)))
    assert len(chunks) == 1
    assert chunks[0].heading_path == ["A"]


def test_chunks_respect_max_tokens_and_never_cross_sections():
    para = " ".join(f"Sentence number {i} is here." for i in range(200))
    doc = _doc(Section(heading_path=["A"], text=para), Section(heading_path=["B"], text=para))
    cfg = ChunkerConfig(max_tokens=100, overlap_tokens=20, min_tokens=5)
    chunks = chunk_document(doc, cfg)
    assert all(c.token_count <= cfg.max_tokens for c in chunks)
    assert {tuple(c.heading_path) for c in chunks} == {("A",), ("B",)}
    # Positions are sequential across the document.
    assert [c.position for c in chunks] == list(range(len(chunks)))


def test_consecutive_chunks_overlap():
    text = " ".join(f"Fact {i} is true." for i in range(100))
    chunks = chunk_document(_doc(Section(text=text)), ChunkerConfig(80, 15, 5))
    assert len(chunks) > 1
    for a, b in zip(chunks, chunks[1:], strict=False):
        last_unit = a.text.split("\n\n")[-1]
        assert b.text.startswith(last_unit)


def test_paragraphs_are_not_split_when_they_fit():
    p1, p2 = "Alpha " * 30, "Beta " * 30
    chunks = chunk_document(_doc(Section(text=f"{p1}\n\n{p2}")), ChunkerConfig(50, 0, 5))
    assert [c.text.split()[0] for c in chunks] == ["Alpha", "Beta"]


def test_giant_sentence_is_hard_split():
    chunks = chunk_document(_doc(Section(text="x " * 1000)), ChunkerConfig(100, 0, 5))
    assert all(c.token_count <= 100 for c in chunks)
    assert sum(c.token_count for c in chunks) == 1000


def test_tiny_sections_are_merged_with_heading_kept():
    md = "# T\n\n## Short\nTwo words.\n\n## Long\n" + "Real content here. " * 20
    chunks = chunk_document(parse_markdown(md, "x.md"), ChunkerConfig(350, 50, 30))
    assert len(chunks) == 1
    assert chunks[0].text.startswith("Short:\n\nTwo words.")


def test_context_text_includes_breadcrumb():
    chunk = chunk_document(_doc(Section(heading_path=["Time off", "Sick"], text="x " * 40)))[0]
    assert chunk.context_text.startswith("T > Time off > Sick\n\n")


def test_chunk_ids_are_deterministic():
    doc = _doc(Section(text="y " * 500))
    assert [c.chunk_id for c in chunk_document(doc)] == [c.chunk_id for c in chunk_document(doc)]


@pytest.mark.parametrize("path", sorted(SAMPLE_DOCS.rglob("*.*")), ids=lambda p: p.name)
def test_sample_corpus_chunks_cleanly(path):
    doc = load_path(path, SAMPLE_DOCS)
    chunks = chunk_document(doc)
    assert chunks, f"{path} produced no chunks"
    assert all(count_tokens(c.text) <= 350 for c in chunks)


def test_invalid_config():
    with pytest.raises(ValueError):
        ChunkerConfig(max_tokens=10, overlap_tokens=10)
