"""Tests for pdf_extractor: text extraction and chunking."""

import pytest
from pypdf import PdfWriter, PdfReader
from pdf_extractor import extract_text_from_pdf, chunk_text


def _build_real_pdf(tmp_path, page_texts):
    """Build a proper multi-page PDF using PdfWriter + add_blank_page + insert_text."""
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        # Note: pypdf 3.x doesn't have an easy insert_text; fallback: add to content stream manually
        # Simpler: just write text into a content stream for each page via low-level ops
        # We'll use the same raw PDF builder but fix the multi-page logic.
    # So, just reuse the raw builder with fixed page indexing
    pdf_bytes = _build_raw_pdf(page_texts)
    pdf_path = tmp_path / "test_paper.pdf"
    pdf_path.write_bytes(pdf_bytes)
    return pdf_path


def _build_raw_pdf(page_texts):
    """Build a minimal valid PDF with one text line per page and a correct xref table."""
    objects = []

    n_pages = len(page_texts)
    # Object numbering: 1=Catalog, 2=Pages, then per-page: page+content, finally Font
    font_num = 4 + 2 * n_pages

    page_ids = [3 + 2 * i for i in range(n_pages)]
    objects.append(f"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>\nendobj\n"
    )
    for i, text in enumerate(page_texts):
        pid = 3 + 2 * i
        cid = 4 + 2 * i
        content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(
            f"{pid} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {cid} 0 R /Resources << /Font << /F1 {font_num} 0 R >> >> >>\nendobj\n"
        )
        objects.append(
            f"{cid} 0 obj\n<< /Length {len(content)} >>\nstream\n{content}\nendstream\nendobj\n"
        )
    objects.append(
        f"{font_num} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    header = b"%PDF-1.4\n"
    body_parts = []
    offsets = []
    pos = len(header)
    for obj in objects:
        offsets.append(pos)
        encoded = obj.encode("latin-1")
        body_parts.append(encoded)
        pos += len(encoded)

    xref_pos = pos
    xref = f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    for off in offsets:
        xref += f"{off:010d} 00000 n \n"
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    )
    return header + b"".join(body_parts) + (xref + trailer).encode("latin-1")


def test_extract_text_from_pdf_reads_all_pages(tmp_path):
    pdf_path = _build_real_pdf(tmp_path, ["First page text.", "Second page text."])
    text = extract_text_from_pdf(str(pdf_path))
    assert "First page text." in text
    assert "Second page text." in text


def test_extract_text_from_unreadable_file_raises(tmp_path):
    bad_path = tmp_path / "not_a_pdf.pdf"
    bad_path.write_bytes(b"this is not a pdf")
    with pytest.raises(ValueError, match="Could not extract"):
        extract_text_from_pdf(str(bad_path))


def test_extract_text_from_missing_file_raises():
    with pytest.raises(ValueError, match="Could not extract"):
        extract_text_from_pdf("does_not_exist.pdf")


def test_chunk_text_short_text_returns_single_chunk():
    assert chunk_text("short text", chunk_size=500, overlap=50) == ["short text"]


def test_chunk_text_long_text_produces_overlapping_chunks():
    text = "a" * 1000
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    # windows: [0,500), [450,950), [900,1000)
    assert len(chunks) == 3
    assert all(len(c) <= 500 for c in chunks)
    assert chunks[1].startswith("a" * 10)
    # the last character of the document must be covered
    assert "".join(chunks).endswith("a")
    assert len("".join(chunks)) >= 1000


def test_chunk_text_empty_text_returns_no_chunks():
    assert chunk_text("", chunk_size=500, overlap=50) == []
