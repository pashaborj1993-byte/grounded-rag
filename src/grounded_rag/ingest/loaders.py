"""Turn raw files into Documents made of heading-aware Sections.

Each loader keeps the document's own structure (headings, pages) so the chunker can
split along natural boundaries and every chunk can cite where it came from.
"""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from grounded_rag.models import Document, Section

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".html", ".htm", ".pdf"}

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_FENCE = re.compile(r"^\s*(```|~~~)")


class UnsupportedFileType(ValueError):
    pass


def make_doc_id(source: str) -> str:
    """Stable id from the source name, so re-ingesting a file replaces its old chunks."""
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:16]


def load_bytes(data: bytes, source: str) -> Document:
    suffix = Path(source).suffix.lower()
    if suffix in {".md", ".markdown"}:
        return parse_markdown(data.decode("utf-8", errors="replace"), source)
    if suffix == ".txt":
        return parse_text(data.decode("utf-8", errors="replace"), source)
    if suffix in {".html", ".htm"}:
        return parse_html(data.decode("utf-8", errors="replace"), source)
    if suffix == ".pdf":
        return parse_pdf(data, source)
    raise UnsupportedFileType(f"Unsupported file type: {suffix or '(none)'}")


def load_path(path: Path, root: Path | None = None) -> Document:
    source = str(path.relative_to(root)) if root else path.name
    return load_bytes(path.read_bytes(), source)


def _title_from_source(source: str) -> str:
    return Path(source).stem.replace("-", " ").replace("_", " ").strip().title()


def _lines(text: str) -> list[str]:
    """Lines as an editor counts them (str.splitlines also breaks on form feeds etc.)."""
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def _section(body: list[tuple[str, int]], heading_path: list[str]) -> Section | None:
    """Build a section from (line, source line number) pairs, without the blank edges."""
    while body and not body[0][0].strip():
        body = body[1:]
    while body and not body[-1][0].strip():
        body = body[:-1]
    if not body:
        return None
    text = "\n".join(line for line, _ in body)
    return Section(heading_path=heading_path, text=text, lines=[n for _, n in body])


def parse_markdown(text: str, source: str) -> Document:
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []  # (level, heading)
    buf: list[tuple[str, int]] = []
    title: str | None = None
    in_fence = False

    def flush() -> None:
        if sec := _section(buf, [h for _, h in stack]):
            sections.append(sec)
        buf.clear()

    for n, line in enumerate(_lines(text), start=1):
        if _MD_FENCE.match(line):
            in_fence = not in_fence
            buf.append((line, n))
            continue
        m = None if in_fence else _MD_HEADING.match(line)
        if not m:
            buf.append((line, n))
            continue
        flush()
        level, heading = len(m.group(1)), m.group(2).strip()
        if level == 1 and title is None:
            title = heading
            stack.clear()
            continue
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading))
    flush()

    return Document(
        doc_id=make_doc_id(source),
        source=source,
        title=title or _title_from_source(source),
        sections=sections,
    )


def parse_text(text: str, source: str) -> Document:
    sec = _section([(line, n) for n, line in enumerate(_lines(text), start=1)], [])
    return Document(
        doc_id=make_doc_id(source),
        source=source,
        title=_title_from_source(source),
        sections=[sec] if sec else [],
    )


def parse_html(html: str, source: str) -> Document:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()

    title = soup.title.get_text(strip=True) if soup.title else None
    root = soup.body or soup
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[tuple[str, int]] = []

    def flush() -> None:
        if sec := _section(buf, [h for _, h in stack]):
            sections.append(sec)
        buf.clear()

    blocks = root.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "pre", "td"])
    for el in blocks:
        # Skip elements nested in another collected block (e.g. <p> inside <li>).
        if el.find_parent(["p", "li", "pre", "td"]):
            continue
        if el.name and el.name[0] == "h" and el.name[1:].isdigit():
            flush()
            level, heading = int(el.name[1]), el.get_text(" ", strip=True)
            if level == 1 and title is None:
                title = heading
                continue
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
        else:
            # html.parser knows the line each tag starts on; count on from there.
            raw = _lines(el.get_text(" "))
            block = [(" ".join(s.split()), (el.sourceline or 1) + i) for i, s in enumerate(raw)]
            block = [(s, n) for s, n in block if s]
            if block and el.name == "li":
                block[0] = (f"- {block[0][0]}", block[0][1])
            if block:
                buf.extend([*block, ("", 0)])  # a blank line between blocks
    flush()

    return Document(
        doc_id=make_doc_id(source),
        source=source,
        title=title or _title_from_source(source),
        sections=sections,
    )


def parse_pdf(data: bytes, source: str) -> Document:
    reader = PdfReader(io.BytesIO(data))
    sections: list[Section] = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        # Undo hyphenation at line ends and join wrapped lines inside paragraphs.
        text = re.sub(r"-\n(\w)", r"\1", text)
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
        if text:
            sections.append(Section(text=text, page=i))
    meta_title = (reader.metadata.title if reader.metadata else None) or None
    return Document(
        doc_id=make_doc_id(source),
        source=source,
        title=meta_title or _title_from_source(source),
        sections=sections,
    )
