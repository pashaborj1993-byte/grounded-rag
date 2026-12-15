from pydantic import BaseModel, Field


class Section(BaseModel):
    """A contiguous run of text under one heading path, as produced by a loader."""

    heading_path: list[str] = Field(default_factory=list)
    text: str
    page: int | None = None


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

    @property
    def context_text(self) -> str:
        """Text used for embedding/BM25: the heading breadcrumb gives the chunk its context."""
        crumb = " > ".join([self.title, *self.heading_path])
        return f"{crumb}\n\n{self.text}"


class IngestResult(BaseModel):
    doc_id: str
    source: str
    title: str
    chunks: int
    replaced: bool
