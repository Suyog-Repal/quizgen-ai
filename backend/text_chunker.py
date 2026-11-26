"""Section-aware chunking with overlap. Sizes are in approximate tokens (~4 characters per token)."""
from __future__ import annotations

import re

from models.document_models import Chunk

CHARS_PER_TOKEN = 4
MIN_SECTION_CHARS = 300  # smaller untitled or heading-only sections are merged into the following section of the same unit
HEADING_ONLY_CHARS = 100  # a titled section shorter than this has no real content of its own
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'])")


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def _pieces(block_text: str, page: int, max_chars: int) -> list[tuple[int, str]]:
    """Split a paragraph into sentence-ish pieces, hard-splitting anything longer than max_chars."""
    out: list[tuple[int, str]] = []
    for s in _SENT_RE.split(block_text):
        s = s.strip()
        while len(s) > max_chars:
            cut = s.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 2 else max_chars
            out.append((page, s[:cut].strip()))
            s = s[cut:].strip()
        if s:
            out.append((page, s))
    return out


def chunk_blocks(blocks, doc_id: str, file_name: str, chunk_size: int = 1000, overlap: int = 120,
                 source_type: str = "pdf") -> list[Chunk]:
    """Pack blocks into chunks of ~chunk_size tokens with ~overlap tokens carried between neighbours.

    Chunks never span a unit/topic boundary, so unit/topic metadata and page numbers stay exact.
    """
    max_chars = max(200, chunk_size * CHARS_PER_TOKEN)
    overlap = max(0, min(overlap, chunk_size // 3))
    overlap_chars = overlap * CHARS_PER_TOKEN

    # 1) group consecutive blocks by (unit, topic)
    groups: list[dict] = []
    for b in blocks:
        if groups and groups[-1]["unit"] == b.unit and groups[-1]["topic"] == b.topic:
            groups[-1]["blocks"].append(b)
        else:
            groups.append({"unit": b.unit, "topic": b.topic, "blocks": [b]})

    # 2) merge unit introductions and bare headings forward into the next group of the same unit. A titled section with text of
    #    its own stays separate however short: merging it would file its facts under the next topic's name and page range.
    merged: list[dict] = []
    carry: list = []
    for i, g in enumerate(groups):
        g_blocks = carry + g["blocks"]
        carry = []
        size = sum(len(b.text) for b in g_blocks)
        nxt = groups[i + 1] if i + 1 < len(groups) else None
        no_content = not g["topic"] or sum(len(b.text) for b in g["blocks"]) < HEADING_ONLY_CHARS
        if no_content and size < MIN_SECTION_CHARS and nxt and nxt["unit"] == g["unit"]:
            carry = g_blocks
            continue
        merged.append({"unit": g["unit"], "topic": g["topic"], "blocks": g_blocks})

    # 3) pack each group
    chunks: list[Chunk] = []

    def emit(group, cur):
        text = " ".join(t for _, t in cur).strip()
        if not text:
            return
        pages = [p for p, _ in cur]
        chunks.append(Chunk(
            chunk_id=f"{doc_id}-c{len(chunks):04d}", doc_id=doc_id, file_name=file_name, source_type=source_type,
            page_start=min(pages), page_end=max(pages), unit=group["unit"], topic=group["topic"], text=text))

    for g in merged:
        cur: list[tuple[int, str]] = []
        cur_len = 0
        for b in g["blocks"]:
            for page, piece in _pieces(b.text, b.page, max_chars):
                if cur and cur_len + len(piece) + 1 > max_chars:
                    emit(g, cur)
                    tail: list[tuple[int, str]] = []
                    tail_len = 0
                    for item in reversed(cur):
                        if tail_len + len(item[1]) > overlap_chars:
                            break
                        tail.insert(0, item)
                        tail_len += len(item[1]) + 1
                    if tail_len + len(piece) + 1 > max_chars:
                        tail, tail_len = [], 0
                    cur, cur_len = tail, tail_len
                cur.append((page, piece))
                cur_len += len(piece) + 1
        # drop a trailing chunk that is only overlap already emitted
        if cur:
            emit(g, cur)
    return chunks
