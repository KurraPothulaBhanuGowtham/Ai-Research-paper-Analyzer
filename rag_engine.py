"""RAGAnalyzer: loads PDF papers, indexes chunks, answers questions from context."""

from typing import Any, Optional

from pdf_extractor import extract_text_from_pdf, chunk_text
from vector_store import VectorStore


class RAGAnalyzer:
    """
    RAG pipeline for research papers:
      1. load_paper(pdf) -> extract text, chunk, index in a VectorStore
      2. answer_question(q) -> retrieve top-k context chunks, synthesize an answer

    `embedder` is an optional duck-typed embedder (see VectorStore) for testing.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        overlap: int = 50,
        top_k: int = 3,
        embedder: Optional[Any] = None,
    ):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.top_k = top_k
        self.store = VectorStore(embedder=embedder) if embedder is not None else VectorStore()
        self.filename: Optional[str] = None

    def load_paper(self, pdf_source: str) -> dict:
        """
        Extract text from a PDF, chunk it, and build the vector index.

        Returns metadata dict: {"filename": str, "char_count": int, "chunk_count": int}
        Raises ValueError if the PDF is invalid or contains no extractable text.
        """
        text = extract_text_from_pdf(pdf_source)
        if not text:
            raise ValueError("PDF contains no extractable text.")

        chunks = chunk_text(text, chunk_size=self.chunk_size, overlap=self.overlap)
        if not chunks:
            raise ValueError("PDF produced no text chunks.")

        self.store.build_index(chunks)
        self.filename = pdf_source

        return {
            "filename": pdf_source,
            "char_count": len(text),
            "chunk_count": len(chunks),
        }

    def answer_question(self, question: str) -> dict:
        """
        Answer a question using only retrieved context from the loaded paper.

        Returns:
            {
              "matches_found": bool,
              "context_chunks": list[dict],   # top-k matches from the vector store
              "answer": str,                  # synthesized context-based answer
            }
        """
        if not self.store.size():
            return {
                "matches_found": False,
                "context_chunks": [],
                "answer": "No document has been loaded. Upload a PDF first.",
            }

        matches = self.store.search(question, top_k=self.top_k)
        if not matches:
            return {
                "matches_found": False,
                "context_chunks": [],
                "answer": "No relevant context found for this question.",
            }

        context = "\n---\n".join(m["text"] for m in matches)
        return {
            "matches_found": True,
            "context_chunks": matches,
            "answer": f"Based on the document, here are the most relevant passages:\n\n{context}",
        }
