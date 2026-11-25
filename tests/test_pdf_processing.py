import dataclasses

import fitz
import pytest

from backend.document_processor import DocumentError, chunk_document, process_pdf
from backend.syllabus_processor import SyllabusError, build_unit, parse_list, syllabus_chunks, upsert_unit
from config import load_settings
from conftest import make_pdf


def test_valid_text_pdf_extracts_pages_units_and_topics(sample_pdf):
    doc, blocks = process_pdf(sample_pdf, "notes.pdf")
    assert doc.page_count == 4 and doc.size_bytes == len(sample_pdf)
    assert doc.units == ["Unit 1: Searching", "Unit 2: Sorting"]
    topics = {b.topic for b in blocks}
    assert {"Binary Search", "Linear Search", "Merge Sort", "Quick Sort"} <= topics
    # topic carries across a page boundary (page 2 starts under Unit 1)
    assert {b.unit for b in blocks if b.page == 2} == {"Unit 1: Searching"}


def test_headers_footers_page_numbers_removed_and_hyphenation_fixed(sample_pdf):
    doc, _ = process_pdf(sample_pdf, "notes.pdf")
    text = " ".join(p.text for p in doc.pages)
    assert "Course Notes Header" not in text
    assert "Page 3" not in text
    assert "algorithm detail" in text  # "algo-\nrithm" re-joined


def test_math_and_technical_terms_preserved():
    pdf = make_pdf(["Unit 1: Complexity\nThe running time is O(n log n) and T(n) = 2T(n/2) + n. Use x^2 + y^2 = r^2."])
    doc, _ = process_pdf(pdf, "m.pdf")
    t = doc.pages[0].text
    assert "O(n log n)" in t and "T(n) = 2T(n/2) + n" in t and "x^2 + y^2 = r^2" in t


def test_pdf_outline_used_for_unit_and_topic():
    pdf = make_pdf(["Plain text about arrays and memory layout. " * 5, "More plain text about hashing tables. " * 5],
                   toc=[[1, "Arrays", 1], [2, "Memory Layout", 1], [1, "Hashing", 2]])
    _, blocks = process_pdf(pdf, "toc.pdf")
    assert (blocks[0].unit, blocks[0].topic) == ("Arrays", "Memory Layout")
    assert blocks[-1].unit == "Hashing"


def test_empty_pdf_rejected():
    doc = fitz.open(); doc.new_page()
    with pytest.raises(DocumentError, match="no extractable text"):
        process_pdf(doc.tobytes(), "empty.pdf")


def test_image_only_pdf_rejected_as_scanned():
    doc = fitz.open(); page = doc.new_page()
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 100, 100), False); pix.clear_with(200)
    page.insert_image(fitz.Rect(50, 50, 300, 300), pixmap=pix)
    with pytest.raises(DocumentError, match="scanned|image-only"):
        process_pdf(doc.tobytes(), "scan.pdf")


@pytest.mark.parametrize("data,msg", [(b"", "empty"), (b"not a pdf at all", "corrupted|not a valid")])
def test_corrupt_or_zero_byte_files(data, msg):
    with pytest.raises(DocumentError, match=msg):
        process_pdf(data, "bad.pdf")


def test_password_protected_pdf_rejected():
    doc = fitz.open(); doc.new_page().insert_text((50, 50), "secret " * 20)
    data = doc.tobytes(encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="pw")
    with pytest.raises(DocumentError, match="password"):
        process_pdf(data, "locked.pdf")


def test_size_and_page_limits(sample_pdf):
    cfg = dataclasses.replace(load_settings(), max_pdf_mb=0)
    with pytest.raises(DocumentError, match="larger"):
        process_pdf(sample_pdf, "big.pdf", cfg)
    cfg = dataclasses.replace(load_settings(), max_pdf_pages=2)
    with pytest.raises(DocumentError, match="limit"):
        process_pdf(sample_pdf, "long.pdf", cfg)


def test_partially_blank_pdf_warns():
    pdf = make_pdf(["Real content about trees and graphs. " * 5, ""])
    doc, _ = process_pdf(pdf, "half.pdf")
    assert doc.warnings and "page(s) had no extractable text" in doc.warnings[0]


def test_chunk_document_attaches_metadata(sample_pdf):
    doc, blocks = process_pdf(sample_pdf, "notes.pdf")
    chunks = chunk_document(doc, blocks)
    assert chunks and all(c.doc_id == doc.doc_id and c.file_name == "notes.pdf" and c.page_start for c in chunks)
    assert any(c.topic == "Merge Sort" and c.unit == "Unit 2: Sorting" and c.page_start == 3 for c in chunks)


# ---------------- syllabus ----------------
def test_parse_list_handles_separators_bullets_and_dupes():
    assert parse_list("- Arrays, Stacks;\n2) Queues\narrays") == ["Arrays", "Stacks", "Queues"]


def test_build_unit_validation():
    u = build_unit("DSA", 2, "Trees", "BST, AVL", "rotations", "focus on code")
    assert u.label == "Unit 2: Trees" and u.topics == ["BST", "AVL"]
    for args in [("", 1, "", "a", "", ""), ("S", "x", "", "a", "", ""), ("S", 0, "", "a", "", ""), ("S", 1, "", " , ", "", "")]:
        with pytest.raises(SyllabusError):
            build_unit(*args)


def test_syllabus_upsert_and_chunks():
    units = []
    assert upsert_unit(units, build_unit("DSA", 1, "A", "x, y", "", "")) is False
    assert upsert_unit(units, build_unit("DSA", 1, "A2", "z", "", "")) is True
    assert len(units) == 1 and units[0].title == "A2"
    chunks = syllabus_chunks(units)
    assert len(chunks) == 1 and chunks[0].source_type == "syllabus" and chunks[0].topic == "z"
