"""Tests for pdf_assets: figure/table extraction and asset-intent detection."""

import os

import pymupdf
import pytest

from pdf_assets import (
    context_references_figures,
    context_references_tables,
    detect_figure_intent,
    detect_table_intent,
    extract_figures,
    extract_tables,
)


def _build_pdf_with_figure(tmp_path):
    """A one-page PDF with one embedded image (a blue line on white)."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text(pymupdf.Point(72, 72), "A paper with a plot figure.")
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 140), 1)
    pix.clear_with(255)
    for x in range(20, 180, 4):
        pix.set_pixel(x, 70, (0, 0, 1, 255))
    page.insert_image(pymupdf.Rect(72, 100, 272, 240), pixmap=pix)
    path = tmp_path / "figure.pdf"
    path.write_bytes(doc.tobytes())
    doc.close()
    return path


def _build_pdf_with_table(tmp_path):
    """A one-page PDF with a bordered 3x3 table: header + two data rows."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text(pymupdf.Point(72, 72), "Results summary paper.")
    x0, x1, y0, y1 = 72, 300, 100, 160
    col_x = (150, 225)
    row_y = (120, 140)
    for x in (x0, *col_x, x1):
        page.draw_line(pymupdf.Point(x, y0), pymupdf.Point(x, y1))
    for y in (y0, *row_y, y1):
        page.draw_line(pymupdf.Point(x0, y), pymupdf.Point(x1, y))
    page.insert_text(pymupdf.Point(x0 + 8, 114), "Method", fontsize=9)
    page.insert_text(pymupdf.Point(col_x[0] + 8, 114), "Accuracy", fontsize=9)
    page.insert_text(pymupdf.Point(col_x[1] + 8, 114), "Time (s)", fontsize=9)
    page.insert_text(pymupdf.Point(x0 + 8, 134), "Baseline", fontsize=9)
    page.insert_text(pymupdf.Point(col_x[0] + 8, 134), "0.81", fontsize=9)
    page.insert_text(pymupdf.Point(col_x[1] + 8, 134), "12.4", fontsize=9)
    page.insert_text(pymupdf.Point(x0 + 8, 154), "Ours", fontsize=9)
    page.insert_text(pymupdf.Point(col_x[0] + 8, 154), "0.94", fontsize=9)
    page.insert_text(pymupdf.Point(col_x[1] + 8, 154), "9.1", fontsize=9)
    path = tmp_path / "tables.pdf"
    path.write_bytes(doc.tobytes())
    doc.close()
    return path


# --- extract_figures ---


def test_extract_figures_finds_embedded_image(tmp_path):
    path = _build_pdf_with_figure(tmp_path)
    figures = extract_figures(str(path))
    assert len(figures) == 1
    fig = figures[0]
    assert fig["page"] == 1
    assert fig["width"] >= 100 and fig["height"] >= 100
    assert fig["data"].startswith("data:image/")
    assert ";base64," in fig["data"]


def test_extract_figures_accepts_raw_bytes(tmp_path):
    path = _build_pdf_with_figure(tmp_path)
    figures = extract_figures(path.read_bytes())
    assert len(figures) == 1


def test_extract_figures_text_only_pdf_returns_empty(tmp_path):
    path = _build_pdf_with_table(tmp_path)
    assert extract_figures(str(path)) == []


def test_extract_figures_skips_tiny_images(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 30, 30), 1)
    pix.clear_with(255)
    page.insert_image(pymupdf.Rect(72, 72, 102, 102), pixmap=pix)
    path = tmp_path / "tiny.pdf"
    path.write_bytes(doc.tobytes())
    doc.close()
    assert extract_figures(str(path)) == []


def test_extract_figures_invalid_pdf_raises(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(ValueError, match="Could not open"):
        extract_figures(str(bad))
    with pytest.raises(ValueError, match="Could not open"):
        extract_figures(os.path.join(str(tmp_path), "does_not_exist.pdf"))


# --- extract_tables ---


def test_extract_tables_finds_bordered_table(tmp_path):
    path = _build_pdf_with_table(tmp_path)
    tables = extract_tables(str(path))
    assert len(tables) == 1
    table = tables[0]
    assert table["page"] == 1
    assert table["header"] == ["Method", "Accuracy", "Time (s)"]
    assert table["rows"] == [
        ["Baseline", "0.81", "12.4"],
        ["Ours", "0.94", "9.1"],
    ]
    assert table["source"] == "pymupdf"


def test_extract_tables_accepts_raw_bytes(tmp_path):
    path = _build_pdf_with_table(tmp_path)
    tables = extract_tables(path.read_bytes())
    assert len(tables) == 1


def test_extract_tables_prose_only_pdf_returns_empty(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(pymupdf.Point(72, 72), "Just some prose without any rules.")
    path = tmp_path / "prose.pdf"
    path.write_bytes(doc.tobytes())
    doc.close()
    assert extract_tables(str(path)) == []


def test_extract_tables_uses_reader_when_provided(tmp_path):
    class FakeReader:
        def __init__(self):
            self.calls = []

        def read_table(self, text):
            self.calls.append(text)
            return {"header": ["M", "A", "T"], "rows": [["b", "1", "2"]]}

    path = _build_pdf_with_table(tmp_path)
    reader = FakeReader()
    tables = extract_tables(str(path), table_reader=reader)
    assert len(tables) == 1
    assert tables[0]["header"] == ["M", "A", "T"]
    assert tables[0]["rows"] == [["b", "1", "2"]]
    assert tables[0]["source"] == "llm"
    assert tables[0]["page"] == 1
    assert len(reader.calls) == 1


def test_extract_tables_falls_back_when_reader_fails(tmp_path):
    from table_reader import TableReadError

    class FailingReader:
        def read_table(self, text):
            raise TableReadError("boom")

    path = _build_pdf_with_table(tmp_path)
    tables = extract_tables(str(path), table_reader=FailingReader())
    assert len(tables) == 1
    assert tables[0]["source"] == "pymupdf"
    assert tables[0]["rows"] == [
        ["Baseline", "0.81", "12.4"],
        ["Ours", "0.94", "9.1"],
    ]


def test_extract_tables_falls_back_when_reader_returns_garbage(tmp_path):
    class GarbageReader:
        def read_table(self, text):
            return {"header": "not-a-list", "rows": "junk"}

    path = _build_pdf_with_table(tmp_path)
    tables = extract_tables(str(path), table_reader=GarbageReader())
    assert tables[0]["source"] == "pymupdf"


def test_extract_tables_invalid_pdf_raises(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    with pytest.raises(ValueError, match="Could not open"):
        extract_tables(str(bad))


# --- asset-intent detection ---


def test_detect_table_intent():
    assert detect_table_intent("show me the results tables")
    assert detect_table_intent("what is tabulated in table 2?")
    assert detect_table_intent("TABLES please")
    # "shown in tables" must trigger (past-tense verb) so a borderless
    # results table is not flattened into prose passages.
    assert detect_table_intent("shown in tables")
    assert detect_table_intent("view the tables")
    assert detect_table_intent("where are the results tables")
    assert not detect_table_intent("what is the accuracy?")


def test_detect_figure_intent():
    assert detect_figure_intent("show me the figures")
    assert detect_figure_intent("are there any images?")
    assert detect_figure_intent("show me the plots")
    assert not detect_figure_intent("what is the accuracy?")


# --- prose reference detection (auto-attach) ---


def test_context_references_figures():
    # A prose passage that names a figure must register a figure reference.
    assert context_references_figures("Figure 3 shows the network architecture.")
    assert context_references_figures("As seen in Fig. 2, the model trains faster.")
    assert context_references_figures("The results are plotted in the figure.")
    # Plain prose with no figure wording does not.
    assert not context_references_figures("The model achieved 94% accuracy.")
    assert not context_references_figures("The loss decreased over epochs.")
    assert not context_references_figures("")
    assert not context_references_figures(None)


def test_context_references_tables():
    assert context_references_tables("Results are tabulated in Table 1.")
    assert context_references_tables("As shown in the table, Ours wins.")
    assert context_references_tables("We report accuracy in tabular form.")
    # Prose that only names a figure should not count as a table reference.
    assert not context_references_tables("Figure 3 shows the architecture.")
    assert not context_references_tables("The model achieved 94% accuracy.")
    assert not context_references_tables("")
    assert not context_references_tables(None)
