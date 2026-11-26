from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel, Field

Knowledge = Literal["auto", "material", "general"]
# material: cites retrieved passages · partial: mixes them with general knowledge · unverified: passages supplied, none cited
# not_found: the material does not cover it · general: no material used · record: answered from the quiz / coding record
# info: a message written by the application itself (no model call)
Grounding = Literal["", "material", "partial", "unverified", "not_found", "general", "record", "info"]


class ChatSource(BaseModel):
    """A cited passage. Every field comes from retrieval metadata, never from the model."""
    label: str
    chunk_id: str
    file_name: str
    page: int | None = None
    page_end: int | None = None
    unit: str = ""
    topic: str = ""
    excerpt: str = ""
    check: Literal["", "match", "weak", "unchecked"] = ""  # wording check of the citing sentence against this passage


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    grounding: Grounding = ""
    sources: list[ChatSource] = Field(default_factory=list)
    notices: list[str] = Field(default_factory=list)  # added by the application (e.g. "your code was not executed")
    provider: str = ""
    model: str = ""
    # follow-up memory: what this answer was about, so "explain that again" reuses the same material and context
    topic_hint: str = ""
    context_kind: Literal["", "quiz", "coding"] = ""
    focus_ref: str = ""
    context_chunk_ids: list[str] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)


class ChatOptions(BaseModel):
    provider: str = ""  # "" = configured default
    knowledge: Knowledge = "auto"
    doc_id: str = ""
    unit: str = ""
    topic: str = ""
    focus: str = "auto"  # auto | none | coding | quiz:<quiz_id> | q:<quiz_id>:<question_id>
