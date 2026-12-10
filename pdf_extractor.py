"""PDF text extraction and text chunking utilities."""

from typing import Union
from pathlib import Path
from pypdf import PdfReader


def extract_text_from_pdf(pdf_source: Union[str, Path, bytes]) -> str:
    """
    Extract text content from a PDF file path or byte stream.

    :param pdf_source: File path (str/Path) or bytes content of the PDF.
    :return: Full extracted text from all readable pages.
    :raises ValueError: If PDF is missing, unreadable, or invalid.
    """
    try:
        if isinstance(pdf_source, (str, Path)):
            path = Path(pdf_source)
            if not path.is_file():
                raise ValueError(f"Could not extract: file '{pdf_source}' not found.")
            reader = PdfReader(str(path))
        elif isinstance(pdf_source, bytes):
            import io
            reader = PdfReader(io.BytesIO(pdf_source))
        else:
            raise ValueError("Unsupported input type for pdf_source.")

        text_parts = []
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)

        full_text = "\n\n".join(text_parts).strip()
        if not full_text:
            # Note: Empty text inside valid PDF pages or blank scan pages
            pass
        return full_text
    except Exception as err:
        if isinstance(err, ValueError) and "file '" in str(err):
            raise err
        raise ValueError(f"Could not extract text from PDF: {err}") from err


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Split text string into character chunks of chunk_size with overlap.

    :param text: Text string to split.
    :param chunk_size: Maximum character count per chunk.
    :param overlap: Overlap in characters between sequential chunks.
    :return: List of chunk strings.
    """
    if not text or not text.strip():
        return []

    text = text.strip()
    if len(text) <= chunk_size:
        return [text]

    step = chunk_size - overlap
    if step <= 0:
        raise ValueError("chunk_size must be strictly greater than overlap.")

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]
        chunks.append(chunk)
        if end >= len(text):
            break
        start += step

    return chunks
