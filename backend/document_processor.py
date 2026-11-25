"""PDF -> cleaned, structure-aware blocks -> ProcessedDocument (extraction + cleaning, no embeddings)."""
from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

import fitz  # PyMuPDF

from config import Settings, settings as default_settings
from models.document_models import Chunk, PageText, ProcessedDocument

log = logging.getLogger(__name__)

MIN_PAGE_CHARS = 20  # fewer chars than this => page treated as blank/image-only


class DocumentError(Exception):
    """Raised with a message that is safe to show to the student."""


@dataclass
class Block:
    page: int
    unit: str
    topic: str
    text: str


_UNIT_RE = re.compile(r"^(unit|module|chapter)\s*[-–—:]?\s*(\d+|[ivxl]+)\b[\s:.\-–—]*(.*)$", re.I)
_TOPIC_RE = re.compile(r"^(\d+(?:\.\d+)+|\d+\.)\s+([A-Za-z][^\n]{2,80})$")
_PAGENUM_RE = re.compile(r"^\s*(page\s*)?\d+(\s*(of|/)\s*\d+)?\s*$", re.I)
_BULLET_RE = re.compile(r"^\s*([•\-\*–▪●]|\(?\d+[.)]|\(?[a-z][.)])\s+")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _norm_for_repeat(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def _clean_line(line: str) -> str:
    line = unicodedata.normalize("NFC", line)
    line = _CTRL_RE.sub("", line).replace(" ", " ").replace("­", "")
    return re.sub(r"[ \t]+", " ", line).strip()


def _page_lines(raw_pages: list[str]) -> list[list[str]]:
    """Clean lines per page and drop repeated headers/footers and bare page numbers."""
    pages = [[_clean_line(l) for l in t.splitlines()] for t in raw_pages]
    pages = [[l for l in p] for p in pages]
    n = len(pages)
    repeated: set[str] = set()
    if n >= 4:
        counts: Counter[str] = Counter()
        for p in pages:
            nonblank = [l for l in p if l]
            edge = {_norm_for_repeat(l) for l in nonblank[:2] + nonblank[-2:]}
            counts.update(edge)
        repeated = {k for k, c in counts.items() if c >= max(3, n * 0.5) and k}
    out = []
    for p in pages:
        nonblank_idx = [i for i, l in enumerate(p) if l]
        edge_idx = set(nonblank_idx[:2] + nonblank_idx[-2:])
        kept = []
        for i, l in enumerate(p):
            if i in edge_idx and l and (_norm_for_repeat(l) in repeated or _PAGENUM_RE.match(l)):
                continue
            kept.append(l)
        out.append(kept)
    return out


def _dehyphenate(lines: list[str]) -> list[str]:
    out: list[str] = []
    for l in lines:
        if out and out[-1].endswith("-") and len(out[-1]) > 2 and out[-1][-2].isalpha() and l[:1].islower():
            out[-1] = out[-1][:-1] + l
        else:
            out.append(l)
    return out


def _is_unit_heading(line: str) -> re.Match | None:
    return _UNIT_RE.match(line) if len(line) <= 100 else None


def _is_topic_heading(line: str) -> re.Match | None:
    if len(line) > 90 or line.endswith((".", ",", ";", ":")) or len(line.split()) > 10:
        return None
    return _TOPIC_RE.match(line)


def _toc_lookup(toc: list[list]) -> dict[int, tuple[str, str]]:
    """page -> (unit, topic) at the start of that page, from the PDF outline (levels 1 and 2)."""
    entries = sorted(((int(p), int(l), str(t).strip()) for l, t, p in toc if p and p > 0), key=lambda e: (e[0], e[1]))
    res: dict[int, tuple[str, str]] = {}
    unit = topic = ""
    last = max((e[0] for e in entries), default=0)
    idx = 0
    for page in range(1, last + 1):
        while idx < len(entries) and entries[idx][0] <= page:
            _, lvl, title = entries[idx]
            if lvl == 1:
                unit, topic = title, ""
            elif lvl == 2:
                topic = title
            idx += 1
        res[page] = (unit, topic)
    return res


def build_blocks(raw_pages: list[str], toc: list[list] | None = None) -> list[Block]:
    """Turn raw page text into paragraph blocks tagged with page, unit and topic."""
    pages = _page_lines(raw_pages)
    toc_map = _toc_lookup(toc or [])
    unit = topic = ""
    blocks: list[Block] = []
    for pno, lines in enumerate(pages, start=1):
        if pno in toc_map:
            unit, topic = toc_map[pno]
        lines = _dehyphenate(lines)
        para: list[str] = []

        def flush():
            if para:
                blocks.append(Block(pno, unit, topic, " ".join(para).strip()))
                para.clear()

        for line in lines:
            if not line:
                flush()
                continue
            um = _is_unit_heading(line)
            tm = None if um else _is_topic_heading(line)
            if um:
                flush()
                unit = f"{um.group(1).title()} {um.group(2).upper() if not um.group(2).isdigit() else um.group(2)}"
                if um.group(3).strip():
                    unit += f": {um.group(3).strip()}"
                topic = ""
                blocks.append(Block(pno, unit, topic, line))
            elif tm:
                flush()
                topic = tm.group(2).strip()
                blocks.append(Block(pno, unit, topic, line))
            elif _BULLET_RE.match(line):
                flush()
                para.append(line)
            else:
                para.append(line)
        flush()
    return [b for b in blocks if b.text]


def process_pdf(data: bytes, file_name: str, cfg: Settings | None = None) -> tuple[ProcessedDocument, list[Block]]:
    """Extract and clean a PDF. Raises DocumentError (student-safe message) when unusable.

    Returns the document and its structured blocks; chunking happens in text_chunker.
    """
    cfg = cfg or default_settings
    if not data:
        raise DocumentError(f"'{file_name}' is empty (0 bytes).")
    if len(data) > cfg.max_pdf_mb * 1024 * 1024:
        raise DocumentError(f"'{file_name}' is larger than the {cfg.max_pdf_mb} MB limit.")
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001 - PyMuPDF raises several types
        log.warning("Cannot open %s: %r", file_name, exc)
        raise DocumentError(f"'{file_name}' could not be read — it may be corrupted or not a valid PDF.") from exc
    try:
        if doc.needs_pass:
            raise DocumentError(f"'{file_name}' is password-protected. Remove the password and upload it again.")
        if doc.page_count == 0:
            raise DocumentError(f"'{file_name}' has no pages.")
        if doc.page_count > cfg.max_pdf_pages:
            raise DocumentError(f"'{file_name}' has {doc.page_count} pages; the limit is {cfg.max_pdf_pages}.")
        raw = [page.get_text("text") for page in doc]
        try:
            toc = doc.get_toc()
        except Exception:  # noqa: BLE001
            toc = []
        page_count = doc.page_count
    finally:
        doc.close()

    blank = [i + 1 for i, t in enumerate(raw) if len(t.strip()) < MIN_PAGE_CHARS]
    if len(blank) == page_count:
        raise DocumentError(
            f"'{file_name}' contains no extractable text. It looks like a scanned/image-only PDF — "
            "OCR is not supported, so please upload a text-based PDF.")

    warnings = []
    if blank:
        shown = ", ".join(map(str, blank[:10])) + ("…" if len(blank) > 10 else "")
        warnings.append(f"{len(blank)} page(s) had no extractable text (pages {shown}) and were skipped.")

    blocks = build_blocks(raw, toc)
    sha = hashlib.sha256(data).hexdigest()
    pages = [PageText(page=i + 1, text="\n".join(b.text for b in blocks if b.page == i + 1)) for i in range(page_count)]
    units: list[str] = []
    for b in blocks:
        if b.unit and b.unit not in units:
            units.append(b.unit)
    document = ProcessedDocument(
        doc_id=sha[:12], file_name=file_name, sha256=sha, size_bytes=len(data), page_count=page_count,
        pages=pages, units=units, warnings=warnings,
    )
    return document, blocks


def chunk_document(document: ProcessedDocument, blocks: list[Block], cfg: Settings | None = None) -> list[Chunk]:
    from backend.text_chunker import chunk_blocks

    cfg = cfg or default_settings
    return chunk_blocks(blocks, document.doc_id, document.file_name, cfg.chunk_size, cfg.chunk_overlap)
