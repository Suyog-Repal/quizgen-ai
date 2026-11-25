"""Manual syllabus entry: validation and conversion into indexable chunks (one per topic)."""
from __future__ import annotations

import re

from models.document_models import SYLLABUS_DOC_ID, Chunk, SyllabusUnit


class SyllabusError(ValueError):
    pass


def parse_list(text: str | None) -> list[str]:
    """Split on newlines/commas/semicolons, strip bullets, drop blanks and case-insensitive duplicates."""
    seen, out = set(), []
    for part in re.split(r"[\n,;]+", text or ""):
        item = re.sub(r"^\s*([-*•]|\d+[.)])\s*", "", part).strip()
        if item and item.lower() not in seen:
            seen.add(item.lower())
            out.append(item)
    return out


def build_unit(subject: str, number, title: str, topics: str, subtopics: str, instructions: str) -> SyllabusUnit:
    subject = (subject or "").strip()
    if not subject:
        raise SyllabusError("Enter a subject name.")
    try:
        num = int(float(number))
    except (TypeError, ValueError):
        raise SyllabusError("Unit number must be a whole number.") from None
    if not 1 <= num <= 99:
        raise SyllabusError("Unit number must be between 1 and 99.")
    topic_list = parse_list(topics)
    if not topic_list:
        raise SyllabusError("Add at least one topic (one per line or comma-separated).")
    if len(topic_list) > 40:
        raise SyllabusError("A unit can have at most 40 topics.")
    return SyllabusUnit(subject=subject[:80], number=num, title=(title or "").strip()[:120], topics=[t[:120] for t in topic_list],
                        subtopics=[s[:120] for s in parse_list(subtopics)], instructions=(instructions or "").strip()[:500])


def upsert_unit(units: list[SyllabusUnit], unit: SyllabusUnit) -> bool:
    """Insert or replace the unit with the same (subject, number). Returns True if replaced."""
    for i, u in enumerate(units):
        if u.subject.lower() == unit.subject.lower() and u.number == unit.number:
            units[i] = unit
            return True
    units.append(unit)
    units.sort(key=lambda u: (u.subject.lower(), u.number))
    return False


def unit_to_chunks(unit: SyllabusUnit) -> list[Chunk]:
    chunks = []
    for i, topic in enumerate(unit.topics):
        parts = [f"Subject: {unit.subject}.", f"{unit.label}.", f"Topic: {topic}."]
        if unit.subtopics:
            parts.append("Related subtopics: " + ", ".join(unit.subtopics) + ".")
        if unit.instructions:
            parts.append(f"Instructions: {unit.instructions}")
        chunks.append(Chunk(
            chunk_id=f"{SYLLABUS_DOC_ID}-{unit.subject.lower().replace(' ', '_')}-u{unit.number}-t{i}",
            doc_id=SYLLABUS_DOC_ID, file_name=f"Syllabus – {unit.subject}", source_type="syllabus",
            unit=unit.label, topic=topic, text=" ".join(parts)))
    return chunks


def syllabus_chunks(units: list[SyllabusUnit]) -> list[Chunk]:
    return [c for u in units for c in unit_to_chunks(u)]
