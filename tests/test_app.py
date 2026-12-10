"""Integration tests for the Flask API (app.py) using a fake embedder."""

import io

import pytest

from app import create_app
from tests.test_pdf_extractor import _build_real_pdf
from tests.test_vector_store import FakeEmbedder


@pytest.fixture
def client(tmp_path):
    app = create_app(embedder=FakeEmbedder())
    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture
def good_pdf(tmp_path):
    return _build_real_pdf(tmp_path, ["aaa apple", "bbb banana", "ccc cherry"])


@pytest.fixture
def bad_pdf(tmp_path):
    path = tmp_path / "bad.pdf"
    path.write_bytes(b"not a pdf")
    return path


def test_root_serves_html_ui(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"AI Research Paper Analyzer" in resp.data


def test_status_without_document(client):
    resp = client.get("/api/status")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["loaded"] is False


def test_status_with_document(client, good_pdf):
    with open(good_pdf, "rb") as f:
        client.post(
            "/api/upload",
            data={"file": (f, "paper.pdf")},
            content_type="multipart/form-data",
        )
    data = client.get("/api/status").get_json()
    assert data["loaded"] is True
    assert data["filename"] == "paper.pdf"
    assert data["chunk_count"] >= 1


def test_upload_valid_pdf(client, good_pdf):
    with open(good_pdf, "rb") as f:
        resp = client.post(
            "/api/upload",
            data={"file": (f, "paper.pdf")},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["success"] is True
    assert body["chunk_count"] >= 1


def test_upload_without_file_returns_400(client):
    resp = client.post("/api/upload", content_type="multipart/form-data")
    assert resp.status_code == 400
    assert "file" in resp.get_json()["error"]


def test_upload_invalid_pdf_returns_400(client, bad_pdf):
    with open(bad_pdf, "rb") as f:
        resp = client.post(
            "/api/upload",
            data={"file": (f, "bad.pdf")},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 400
    assert resp.get_json()["success"] is False


def test_query_without_document_returns_400(client):
    resp = client.post("/api/query", json={"question": "anything?"})
    assert resp.status_code == 400


def test_query_after_upload_returns_context(client, good_pdf):
    with open(good_pdf, "rb") as f:
        client.post(
            "/api/upload",
            data={"file": (f, "paper.pdf")},
            content_type="multipart/form-data",
        )
    resp = client.post("/api/query", json={"question": "apple"})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["matches_found"] is True
    assert len(body["context_chunks"]) >= 1


def test_query_missing_question_field_returns_400(client, good_pdf):
    with open(good_pdf, "rb") as f:
        client.post(
            "/api/upload",
            data={"file": (f, "paper.pdf")},
            content_type="multipart/form-data",
        )
    resp = client.post("/api/query", json={"not_a_question": "x"})
    assert resp.status_code == 400


def test_query_with_json_array_body_returns_400(client, good_pdf):
    """A JSON body that is not an object is invalid for /api/query -> 400, not 500."""
    with open(good_pdf, "rb") as f:
        client.post(
            "/api/upload",
            data={"file": (f, "paper.pdf")},
            content_type="multipart/form-data",
        )
    resp = client.post("/api/query", data="[1, 2, 3]", content_type="application/json")
    assert resp.status_code == 400
    assert resp.get_json()["success"] is False


def test_create_app_caps_upload_body_size():
    """create_app must reject unbounded request bodies by default."""
    app = create_app(embedder=FakeEmbedder())
    assert app.config["MAX_CONTENT_LENGTH"] == 50 * 1024 * 1024


def test_upload_oversized_returns_413(good_pdf):
    """An upload above MAX_CONTENT_LENGTH is rejected before parsing (413)."""
    app = create_app(embedder=FakeEmbedder())
    app.config["MAX_CONTENT_LENGTH"] = 10
    client = app.test_client()
    with open(good_pdf, "rb") as f:
        resp = client.post(
            "/api/upload",
            data={"file": (f, "paper.pdf")},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 413
