"""Extract figures and tables from research-paper PDFs, and detect when the
user is asking for them.

Figures: embedded raster images pulled out locally with PyMuPDF (always
available, no API key needed).

Tables: structured detection via PyMuPDF's ``find_tables`` (bordered tables).
When a table reader is supplied (e.g. the free Gemini LLM reader in
``table_reader.py``), the raw page text of each table region is handed to it
for cleaner reconstruction of borderless academic tables; any failure or
garbage falls back to the PyMuPDF cells.
"""

import base64
import re
from pathlib import Path
from typing import Optional, Union

import pymupdf

# Native pixel size below which an embedded image is noise (logos, icons).
_MIN_FIGURE_DIM = 50

# An asset request needs BOTH a request verb and an asset word, so plain
# questions about the paper ("how is image segmentation done?") never trigger
# a table/figure dump.
_REQUEST_VERBS_RE = re.compile(
    r"\b(show|shown|display|list|give|get|see|view|any|there|where|what|which|please)\b",
    re.IGNORECASE,
)
_TABLE_WORDS_RE = re.compile(r"\btables?\b|\btabulat\w*", re.IGNORECASE)
_FIGURE_WORDS_RE = re.compile(
    r"\bfigures?\b|\bimages?\b|\bphotos?\b|\bplots?\b|\bdiagrams?\b|\bcharts?\b",
    re.IGNORECASE,
)


def _open(pdf_source: Union[str, Path, bytes]) -> "pymupdf.Document":
    """Open a PDF from a path or raw bytes; ValueError with "Could not open"."""
    try:
        if isinstance(pdf_source, (bytes, bytearray)):
            return pymupdf.open(stream=bytes(pdf_source))
        return pymupdf.open(str(Path(pdf_source)))
    except Exception as err:
        raise ValueError(f"Could not open PDF: {err}") from err


def _image_mime(ext: str) -> str:
    return {"png": "png", "jpeg": "jpg", "jp2": "jp2", "gif": "gif"}.get(
        ext.lower(), "png"
    )


def extract_figures(pdf_source: Union[str, Path, bytes]) -> list:
    """Return embedded figures as a list of dicts.

    Each figure: {"page", "width", "height", "data"} where "data" is a
    data-URI (base64) so the frontend can show it directly in an <img>.
    """
    doc = _open(pdf_source)
    figures = []
    seen = set()
    try:
        for page in doc:
            for item in page.get_images(full=True):
                xref = item[0]
                if not xref or xref in seen:
                    continue
                seen.add(xref)
                # intrinsic pixel dims are item[2] (width) and item[3] (height)
                if item[2] < _MIN_FIGURE_DIM and item[3] < _MIN_FIGURE_DIM:
                    continue
                img = doc.extract_image(xref)
                figures.append(
                    {
                        "page": page.number + 1,
                        "width": int(item[2]),
                        "height": int(item[3]),
                        "data": f"data:image/{_image_mime(img.get('ext', 'png'))};base64,{base64.b64encode(img['image']).decode('ascii')}",
                    }
                )
    finally:
        doc.close()
    return figures


def _valid_table_dict(parsed) -> bool:
    """True if `parsed` looks like {"header": [..], "rows": [[..], ..]}."""
    if not isinstance(parsed, dict):
        return False
    header, rows = parsed.get("header"), parsed.get("rows")
    if not isinstance(header, list) or not header:
        return False
    if not isinstance(rows, list):
        return False
    ok_cell = lambda cell: isinstance(cell, (str, int, float))
    if not all(isinstance(c, list) and all(ok_cell(v) for v in c) for c in rows):
        return False
    return all(isinstance(c, (str, int, float)) for c in header)


def _pymupdf_table(table, page_number: int) -> dict:
    """Structured rows/columns from PyMuPDF's own table detection."""
    cells = table.extract()
    rows = [
        ["" if cell is None else str(cell).strip() for cell in row]
        for row in cells
    ]
    rows = [row for row in rows if any(cell for cell in row)]
    if not rows:
        return {}
    header = rows[0]
    return {
        "page": page_number,
        "header": header,
        "rows": rows[1:],
        "source": "pymupdf",
    }


def extract_tables(
    pdf_source: Union[str, Path, bytes], table_reader=None
) -> list:
    """Return tables as a list of dicts: {"page","header","rows","source"}.

    `table_reader` (optional) must expose read_table(text) -> dict. When
    given, the raw page text clipped to each table region is sent to it and
    its answer is used when well-formed; otherwise (no reader, reader error,
    or malformed answer) the PyMuPDF cells are used.
    """
    doc = _open(pdf_source)
    tables = []
    try:
        for page in doc:
            page_number = page.number + 1
            try:
                found = page.find_tables()
            except Exception:
                continue
            for table in found.tables:
                structured = None
                if table_reader is not None:
                    region_text = page.get_text("text", clip=table.bbox)
                    try:
                        candidate = table_reader.read_table(region_text)
                        if _valid_table_dict(candidate):
                            structured = {
                                "page": page_number,
                                "header": [str(c) for c in candidate["header"]],
                                "rows": [
                                    [str(c) for c in row] for row in candidate["rows"]
                                ],
                                "source": "llm",
                            }
                    except Exception:
                        structured = None
                if structured is None:
                    structured = _pymupdf_table(table, page_number)
                if structured:
                    tables.append(structured)
    finally:
        doc.close()
    return tables


def detect_table_intent(question: Optional[str]) -> bool:
    """True when the user is asking to see tables from the document."""
    return bool(
        question
        and _REQUEST_VERBS_RE.search(question)
        and _TABLE_WORDS_RE.search(question)
    )


def detect_figure_intent(question: Optional[str]) -> bool:
    """True when the user is asking to see figures/images from the document."""
    return bool(
        question
        and _REQUEST_VERBS_RE.search(question)
        and _FIGURE_WORDS_RE.search(question)
    )


# Reference detection over retrieved prose: used to auto-attach the real
# embedded assets when a normal answer happens to talk about a figure/table,
# so the chat shows them instead of only mentioning them in words.
_TABLE_REFERENCE_RE = re.compile(
    r"\btables?\b|\btabula[rtd]\w*", re.IGNORECASE
)
_FIGURE_REFERENCE_RE = re.compile(
    r"\bfigures?\b|\bfigs?\b|\bimages?\b|\bphotos?\b|\bplots?\b|\bdiagrams?\b",
    re.IGNORECASE,
)


def context_references_tables(context: Optional[str]) -> bool:
    """True when the prose names a table (wording like "Table 1", "tabulated")."""
    return bool(context and _TABLE_REFERENCE_RE.search(context))


def context_references_figures(context: Optional[str]) -> bool:
    """True when the prose names a figure (wording like "Figure 3", "Fig. 2")."""
    return bool(context and _FIGURE_REFERENCE_RE.search(context))
