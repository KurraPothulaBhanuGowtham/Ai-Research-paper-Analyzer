"""RAGAnalyzer: loads PDF papers, indexes chunks, answers questions from context."""

from typing import Any, Optional, Union
from pathlib import Path

from pdf_assets import (
    detect_figure_intent,
    detect_table_intent,
    extract_figures,
    extract_tables,
)
from pdf_extractor import extract_text_from_pdf, chunk_text
from table_reader import create_default_reader
from vector_store import VectorStore


class RAGAnalyzer:
    """
    RAG pipeline for research papers:
      1. load_paper(pdf) -> extract text, chunk, index in a VectorStore, extract figures & tables
      2. answer_question(q) -> retrieve top-k context chunks, or return tables/figures on intent

    `embedder` is an optional duck-typed embedder (see VectorStore) for testing.
    `table_reader` is an optional table-extraction reader (e.g. GeminiTableReader).
    """

    def __init__(
        self,
        chunk_size: int = 500,
        overlap: int = 50,
        top_k: int = 3,
        embedder: Optional[Any] = None,
        table_reader: Optional[Any] = None,
    ):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.top_k = top_k
        self.store = VectorStore(embedder=embedder) if embedder is not None else VectorStore()
        self.filename: Optional[str] = None
        self.table_reader = table_reader if table_reader is not None else create_default_reader()
        self.tables: list[dict] = []
        self.figures: list[dict] = []

    def load_paper(self, pdf_source: Union[str, Path, bytes]) -> dict:
        """
        Extract text from a PDF, chunk it, build the vector index, and extract tables/figures.

        Returns metadata dict: {
            "filename": str,
            "char_count": int,
            "chunk_count": int,
            "table_count": int,
            "figure_count": int,
        }
        Raises ValueError if the PDF is invalid or contains no extractable text.
        """
        text = extract_text_from_pdf(pdf_source)
        if not text:
            raise ValueError("PDF contains no extractable text.")

        chunks = chunk_text(text, chunk_size=self.chunk_size, overlap=self.overlap)
        if not chunks:
            raise ValueError("PDF produced no text chunks.")

        self.store.build_index(chunks)
        self.filename = str(pdf_source) if not isinstance(pdf_source, (bytes, bytearray)) else "uploaded.pdf"

        # Extract structured assets (figures and tables)
        try:
            self.tables = extract_tables(pdf_source, table_reader=self.table_reader)
        except Exception:
            self.tables = []

        try:
            self.figures = extract_figures(pdf_source)
        except Exception:
            self.figures = []

        return {
            "filename": self.filename,
            "char_count": len(text),
            "chunk_count": len(chunks),
            "table_count": len(self.tables),
            "figure_count": len(self.figures),
        }

    def answer_question(self, question: str) -> dict:
        """
        Answer a question using retrieved context or extracted tables/figures.

        Returns:
            {
              "matches_found": bool,
              "context_chunks": list[dict],
              "answer": str,
              "tables": list[dict],   # present if table intent was detected
              "figures": list[dict],  # present if figure intent was detected
            }
        """
        if not self.store.size():
            return {
                "matches_found": False,
                "context_chunks": [],
                "answer": "No document has been loaded. Upload a PDF first.",
            }

        # Check for asset-specific requests first
        is_table_query = detect_table_intent(question)
        is_figure_query = detect_figure_intent(question)

        response: dict[str, Any] = {
            "matches_found": True,
            "context_chunks": [],
            "answer": "",
        }

        if is_table_query:
            response["tables"] = self.tables
            if self.tables:
                response["answer"] = f"Found {len(self.tables)} table(s) in the document:"
            else:
                response["answer"] = "No tables were detected in this document."
            return response

        if is_figure_query:
            response["figures"] = self.figures
            if self.figures:
                response["answer"] = f"Found {len(self.figures)} image/figure(s) in the document:"
            else:
                response["answer"] = "No images or figures were detected in this document."
            return response

        matches = self.store.search(question, top_k=self.top_k)
        if not matches:
            return {
                "matches_found": False,
                "context_chunks": [],
                "answer": "No relevant context found for this question.",
            }

        context = "\n---\n".join(m["text"] for m in matches)
        # Tables and figures are only surfaced when the user explicitly asks
        # for them (detected above via intent); a mere mention in the retrieved
        # context is not a request, so nothing is auto-attached here.
        return {
            "matches_found": True,
            "context_chunks": matches,
            "answer": f"Based on the document, here are the most relevant passages:\n\n{context}",
        }
