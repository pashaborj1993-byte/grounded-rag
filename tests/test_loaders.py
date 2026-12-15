import pytest

from grounded_rag.ingest.loaders import (
    UnsupportedFileType,
    load_bytes,
    make_doc_id,
    parse_html,
    parse_markdown,
)
from tests.conftest import make_pdf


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
