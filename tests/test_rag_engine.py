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


def test_load_paper_extracts_assets(tmp_path):
    from tests.test_pdf_assets import _build_pdf_with_table, _build_pdf_with_figure

    analyzer = _make_analyzer()
    table_pdf = _build_pdf_with_table(tmp_path)
    meta = analyzer.load_paper(str(table_pdf))
    assert meta["table_count"] == 1
    assert meta["figure_count"] == 0
    assert len(analyzer.tables) == 1
    assert analyzer.tables[0]["header"] == ["Method", "Accuracy", "Time (s)"]

    analyzer2 = _make_analyzer()
    fig_pdf = _build_pdf_with_figure(tmp_path)
    meta2 = analyzer2.load_paper(str(fig_pdf))
    assert meta2["figure_count"] == 1
    assert len(analyzer2.figures) == 1


def test_answer_question_returns_tables_on_table_intent(tmp_path):
    from tests.test_pdf_assets import _build_pdf_with_table

    analyzer = _make_analyzer()
    table_pdf = _build_pdf_with_table(tmp_path)
    analyzer.load_paper(str(table_pdf))

    res = analyzer.answer_question("show me the tables")
    assert "tables" in res
    assert len(res["tables"]) == 1
    assert res["tables"][0]["header"] == ["Method", "Accuracy", "Time (s)"]


def test_answer_question_returns_figures_on_figure_intent(tmp_path):
    from tests.test_pdf_assets import _build_pdf_with_figure

    analyzer = _make_analyzer()
    fig_pdf = _build_pdf_with_figure(tmp_path)
    analyzer.load_paper(str(fig_pdf))

    res = analyzer.answer_question("show me the figures from the paper")
    assert "figures" in res
    assert len(res["figures"]) == 1
    assert res["figures"][0]["data"].startswith("data:image/")


def test_answer_question_plain_query_does_not_attach_assets(tmp_path):
    from tests.test_pdf_assets import _build_pdf_with_table

    analyzer = _make_analyzer()
    table_pdf = _build_pdf_with_table(tmp_path)
    analyzer.load_paper(str(table_pdf))

    res = analyzer.answer_question("what is the accuracy of baseline?")
    assert res.get("tables") is None or res.get("tables") == []
    assert res.get("figures") is None or res.get("figures") == []


def test_answer_question_does_not_attach_assets_on_plain_reference(tmp_path):
    """A plain question whose retrieved context merely mentions a table or
    figure must NOT attach the assets. Assets are only shown when the user
    explicitly asks for them ('show me the tables/figures')."""
    path = _build_real_pdf(
        tmp_path,
        ["Figure 3 shows the network architecture. Results are tabulated in Table 1."],
    )
    analyzer = _make_analyzer()
    analyzer.load_paper(str(path))

    # Give the analyzer the extracted assets it would have had on a real PDF.
    analyzer.tables = [
        {"page": 1, "header": ["Method", "Accuracy"], "rows": [["Ours", "0.94"]], "source": "pymupdf"}
    ]
    analyzer.figures = [
        {"page": 1, "width": 100, "height": 80, "data": "data:image/png;base64,AAAA"}
    ]

    # A plain question (NOT an explicit "show me the tables" request) whose
    # retrieved context mentions a figure and a table.
    res = analyzer.answer_question("what does the paper say about its results?")

    assert res["matches_found"] is True
    assert res.get("context_chunks"), "retrieved passages must still be returned"
    # No asset auto-attach: a mention in the context is not a request.
    assert res.get("tables") in (None, [])
    assert res.get("figures") in (None, [])


def test_answer_question_does_not_attach_when_context_silent(tmp_path):
    """No table/figure wording in the context means nothing is attached."""
    path = _build_real_pdf(tmp_path, ["The model converged after ten epochs with low loss."])
    analyzer = _make_analyzer()
    analyzer.load_paper(str(path))
    analyzer.tables = [
        {"page": 1, "header": ["h"], "rows": [["r"]], "source": "pymupdf"}
    ]
    analyzer.figures = [{"page": 1, "data": "data:image/png;base64,AAAA"}]

    res = analyzer.answer_question("how did the model converge?")
    # Context has no table/figure reference -> nothing auto-attached.
    assert res.get("tables") in (None, [])
    assert res.get("figures") in (None, [])
    assert res.get("context_chunks"), "the prose answer still returns passages"

