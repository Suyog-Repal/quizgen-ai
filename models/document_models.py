from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SYLLABUS_DOC_ID = "syllabus"


class PageText(BaseModel):
    page: int  # 1-based
    text: str


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    file_name: str
    source_type: Literal["pdf", "syllabus"] = "pdf"
    page_start: int | None = None
    page_end: int | None = None
    unit: str = ""
    topic: str = ""
    text: str


class ProcessedDocument(BaseModel):
    doc_id: str
    file_name: str
    sha256: str
    size_bytes: int
    page_count: int
    pages: list[PageText] = Field(default_factory=list)
    units: list[str] = Field(default_factory=list)
    chunks: list[Chunk] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    index_status: Literal["pending", "indexed", "failed"] = "pending"
    index_error: str = ""


class SyllabusUnit(BaseModel):
    subject: str
    number: int
    title: str = ""
    topics: list[str]
    subtopics: list[str] = Field(default_factory=list)
    instructions: str = ""

    @property
    def label(self) -> str:
        return f"Unit {self.number}" + (f": {self.title}" if self.title else "")


class SourceRef(BaseModel):
    label: str  # e.g. "S1"
    chunk_id: str
    file_name: str
    page: int | None = None
    unit: str = ""
    topic: str = ""
