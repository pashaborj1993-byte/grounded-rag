from pydantic import BaseModel, Field


class Section(BaseModel):
    """A contiguous run of text under one heading path, as produced by a loader."""

    heading_path: list[str] = Field(default_factory=list)
    text: str
    page: int | None = None
    # Source line number of each line of ``text`` (0 = not from the file, e.g. a blank
    # joiner). Empty when the format has no lines to point at (PDF).
    lines: list[int] = Field(default_factory=list)


class Document(BaseModel):
    doc_id: str
    source: str
    title: str
    sections: list[Section]


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    source: str
    title: str
    heading_path: list[str]
    text: str
    page: int | None = None
    position: int
    token_count: int
    lines: list[int] = Field(default_factory=list)  # same meaning as Section.lines

    @property
    def context_text(self) -> str:
        """Text used for embedding/BM25: the heading breadcrumb gives the chunk its context."""
        crumb = " > ".join([self.title, *self.heading_path])
        return f"{crumb}\n\n{self.text}"

    def source_lines(self, start: int, end: int) -> tuple[int, int] | None:
        """First and last line in the original file for ``text[start:end]``."""
        first = self.text.count("\n", 0, start)
        last = self.text.count("\n", 0, max(start, end - 1))
        nums = [n for n in self.lines[first : last + 1] if n]
        return (min(nums), max(nums)) if nums else None


class IngestResult(BaseModel):
    doc_id: str
    source: str
    title: str
    chunks: int
    replaced: bool
