"""Tests for rag_engine.RAGAnalyzer (load paper + answer question)."""

from tests.test_vector_store import FakeEmbedder
from tests.test_pdf_extractor import _build_real_pdf

from rag_engine import RAGAnalyzer


def _make_analyzer():
    return RAGAnalyzer(embedder=FakeEmbedder())


def test_load_paper_returns_metadata(tmp_path):
    analyzer = _make_analyzer()
    pdf_path = _build_real_pdf(tmp_path, ["aaa apple", "bbb banana", "ccc cherry"])
    meta = analyzer.load_paper(str(pdf_path))
    assert meta["filename"].endswith(".pdf")
    assert meta["chunk_count"] >= 1
    assert meta["char_count"] > 0


def test_load_paper_with_bad_pdf_raises(tmp_path):
    analyzer = _make_analyzer()
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a real pdf")
    try:
        analyzer.load_paper(str(bad))
        raise AssertionError("load_paper should have raised ValueError")
    except ValueError:
        pass


def test_load_paper_empty_text_raises(tmp_path):
    """A valid PDF with no extractable text should error, not index nothing."""
    analyzer = _make_analyzer()
    blank_pdf = _build_real_pdf(tmp_path, [""])
    try:
        analyzer.load_paper(str(blank_pdf))
        raise AssertionError("load_paper should have raised ValueError")
    except ValueError:
        pass


def test_answer_question_without_document_gives_default_message():
    analyzer = _make_analyzer()
    result = analyzer.answer_question("what is RAG?")
    assert result["matches_found"] is False
    assert result["context_chunks"] == []
    assert "no document" in result["answer"].lower()


def test_answer_question_returns_ranked_context(tmp_path):
    analyzer = _make_analyzer()
    pdf_path = _build_real_pdf(
        tmp_path, ["aaa apple pie recipe", "bbb banana smoothie", "ccc cherry blossom"]
    )
    analyzer.load_paper(str(pdf_path))
    result = analyzer.answer_question("apple")
    assert result["matches_found"] is True
    assert len(result["context_chunks"]) >= 1
    # Most relevant chunk (apple one) ranks first
    assert "apple" in result["context_chunks"][0]["text"]
    assert "pie" in result["answer"].lower() or "apple" in result["answer"].lower()
