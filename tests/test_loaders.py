import pytest

from grounded_rag.ingest.chunker import ChunkerConfig, chunk_document
from grounded_rag.ingest.loaders import (
    UnsupportedFileType,
    load_bytes,
    load_path,
    make_doc_id,
    parse_html,
    parse_markdown,
)
from tests.conftest import SAMPLE_DOCS, make_pdf


def test_markdown_heading_paths():
    md = (
        "# Handbook\n\nIntro text.\n\n## Time off\n\n### Sick leave\nNot deducted."
        "\n\n## Equipment\nLaptops."
    )
    doc = parse_markdown(md, "hr/handbook.md")
    assert doc.title == "Handbook"
    assert [s.heading_path for s in doc.sections] == [[], ["Time off", "Sick leave"], ["Equipment"]]
    assert doc.sections[1].text == "Not deducted."


def test_markdown_ignores_headings_inside_code_fences():
    md = "# T\n\n## Real\n```bash\n# not a heading\necho hi\n```\n"
    doc = parse_markdown(md, "a.md")
    assert len(doc.sections) == 1
    assert "# not a heading" in doc.sections[0].text
    assert doc.sections[0].heading_path == ["Real"]


def test_markdown_title_falls_back_to_filename():
    doc = parse_markdown("Just text.", "docs/expense-policy.md")
    assert doc.title == "Expense Policy"


def test_html_strips_boilerplate_and_keeps_structure():
    html = """<html><head><title>Page</title><script>evil()</script></head><body>
    <nav>menu</nav><h2>Summary</h2><p>Down for 47 minutes.</p>
    <h2>Timeline</h2><ul><li>14:02 page fires</li></ul><footer>foot</footer></body></html>"""
    doc = parse_html(html, "pm.html")
    assert doc.title == "Page"
    assert [s.heading_path for s in doc.sections] == [["Summary"], ["Timeline"]]
    assert "- 14:02 page fires" in doc.sections[1].text
    joined = " ".join(s.text for s in doc.sections)
    assert "menu" not in joined and "evil" not in joined and "foot" not in joined


def test_pdf_keeps_page_numbers():
    doc = load_bytes(make_pdf(["First page text.", "Second page text."]), "report.pdf")
    assert [s.page for s in doc.sections] == [1, 2]
    assert "Second page" in doc.sections[1].text


def test_unsupported_type():
    with pytest.raises(UnsupportedFileType):
        load_bytes(b"x", "image.png")


def test_doc_id_is_stable():
    assert make_doc_id("a/b.md") == make_doc_id("a/b.md") != make_doc_id("a/c.md")


def test_every_chunk_line_maps_to_its_source_line():
    cfgs = [ChunkerConfig(), ChunkerConfig(max_tokens=40, overlap_tokens=12, min_tokens=10)]
    checked = 0
    for path in SAMPLE_DOCS.rglob("*.*"):
        original = path.read_text().split("\n")
        for cfg in cfgs:
            for chunk in chunk_document(load_path(path), cfg):
                lines = chunk.text.split("\n")
                assert len(lines) == len(chunk.lines)
                for line, n in zip(lines, chunk.lines, strict=True):
                    if n and line:
                        text = line if path.suffix == ".md" else line.removeprefix("- ")
                        assert text.strip() in original[n - 1]
                        checked += 1
    assert checked > 200


def test_line_numbers_with_windows_line_endings():
    doc = load_bytes(b"# T\r\n\r\nfirst\r\n\r\n## H\r\nsecond\r\n", "a.md")
    assert [(s.text, s.lines) for s in doc.sections] == [("first", [3]), ("second", [6])]


def test_html_blocks_keep_inline_text_and_lines():
    page = "<body>\n<p>One <b>two</b><br>three\nfour</p>\n<ul>\n<li>five</li>\n</ul></body>"
    sec = load_bytes(page.encode(), "a.html").sections[0]
    assert sec.text == "One two three\nfour\n\n- five"
    assert sec.lines == [2, 3, 0, 5]
