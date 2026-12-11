"""Integration tests for the Flask API (app.py) using a fake embedder.

The `client` fixture is a *signed-in* user, so the API happy-path tests
exercise auth end to end. The `anon_client` fixture is a logged-out client
for the gating tests.
"""

import io

import pytest

from app import create_app
from store import Database
from tests.test_pdf_extractor import _build_real_pdf
from tests.test_vector_store import FakeEmbedder


def _sign_in(client, username):
    client.post("/api/signup", json={"username": username, "password": "hunter2"})
    resp = client.post("/api/login", json={"username": username, "password": "hunter2"})
    assert resp.status_code == 200, resp.get_json()


@pytest.fixture
def db():
    database = Database(":memory:")
    yield database
    database.close()


@pytest.fixture
def app(db):
    return create_app(embedder=FakeEmbedder(), db=db)


@pytest.fixture
def client(app):
    app.config["TESTING"] = True
    c = app.test_client()
    _sign_in(c, "tester")
    return c


@pytest.fixture
def anon_client(app):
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


# ---------- auth ----------

def test_signup_creates_user_and_requires_password(app):
    c = app.test_client()
    resp = c.post("/api/signup", json={"username": "ada", "password": "hunter2"})
    assert resp.status_code == 200
    assert resp.get_json()["success"] is True
    # Weak/short password is rejected.
    resp = c.post("/api/signup", json={"username": "weak", "password": "a"})
    assert resp.status_code == 400
    assert resp.get_json()["success"] is False
    # Missing username rejected.
    resp = c.post("/api/signup", json={"username": "", "password": "hunter2"})
    assert resp.status_code == 400


def test_signup_duplicate_username_rejected(app):
    c = app.test_client()
    assert c.post("/api/signup", json={"username": "ada", "password": "hunter2"}).status_code == 200
    resp = c.post("/api/signup", json={"username": "ada", "password": "other"})
    assert resp.status_code == 409
    assert resp.get_json()["success"] is False


def test_login_correct_password(app):
    c = app.test_client()
    c.post("/api/signup", json={"username": "ada", "password": "hunter2"})
    resp = c.post("/api/login", json={"username": "ada", "password": "hunter2"})
    assert resp.status_code == 200
    assert resp.get_json()["success"] is True


def test_login_wrong_password_rejected(app):
    c = app.test_client()
    c.post("/api/signup", json={"username": "ada", "password": "hunter2"})
    resp = c.post("/api/login", json={"username": "ada", "password": "wrong"})
    assert resp.status_code == 401
    assert resp.get_json()["success"] is False


def test_login_unknown_user_rejected(app):
    c = app.test_client()
    resp = c.post("/api/login", json={"username": "ghost", "password": "hunter2"})
    assert resp.status_code == 401


def test_logout_clears_session(app):
    c = app.test_client()
    _sign_in(c, "ada")
    # Logged in -> /api/status works.
    assert c.get("/api/status").status_code == 200
    assert c.post("/api/logout").status_code == 200
    # Now logged out -> gated.
    assert c.get("/api/status").status_code == 401


def test_login_and_signup_pages_render(app):
    c = app.test_client()
    assert c.get("/login").status_code == 200
    assert c.get("/signup").status_code == 200


def test_root_redirects_when_logged_out(anon_client):
    resp = anon_client.get("/")
    assert resp.status_code == 302
    assert "/login" in resp.headers["Location"]


# ---------- gating ----------

@pytest.mark.parametrize("path", [
    "/api/status",
    "/api/papers",
])
def test_api_routes_gated_when_logged_out(anon_client, path):
    assert anon_client.get(path).status_code == 401


def test_upload_gated_when_logged_out(anon_client):
    assert anon_client.post(
        "/api/upload", content_type="multipart/form-data"
    ).status_code == 401


def test_query_gated_when_logged_out(anon_client):
    assert anon_client.post("/api/query", json={"question": "x"}).status_code == 401


# ---------- happy path (signed in) ----------

def test_root_serves_html_ui(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"AI Research Paper Analyzer" in resp.data


def test_status_without_document(client):
    data = client.get("/api/status").get_json()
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


def test_query_missing_question_field_returns_400(client):
    resp = client.post("/api/query", json={"not_a_question": "x"})
    assert resp.status_code == 400


def test_query_with_json_array_body_returns_400(client):
    resp = client.post("/api/query", data="[1, 2, 3]", content_type="application/json")
    assert resp.status_code == 400
    assert resp.get_json()["success"] is False


def test_create_app_caps_upload_body_size(db):
    app = create_app(embedder=FakeEmbedder(), db=db)
    assert app.config["MAX_CONTENT_LENGTH"] == 50 * 1024 * 1024


def test_upload_oversized_returns_413(db, good_pdf):
    app = create_app(embedder=FakeEmbedder(), db=db)
    app.config["TESTING"] = True
    client = app.test_client()
    _sign_in(client, "tester")
    # Cap set AFTER signing in: the sign-in JSON must not itself trip the cap,
    # only the (larger) upload body should exceed it.
    app.config["MAX_CONTENT_LENGTH"] = 10
    with open(good_pdf, "rb") as f:
        resp = client.post(
            "/api/upload",
            data={"file": (f, "paper.pdf")},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 413


@pytest.fixture
def table_pdf(tmp_path):
    from tests.test_pdf_assets import _build_pdf_with_table

    return _build_pdf_with_table(tmp_path)


def test_upload_reports_asset_counts(client, table_pdf):
    with open(table_pdf, "rb") as f:
        body = client.post(
            "/api/upload",
            data={"file": (f, "tables.pdf")},
            content_type="multipart/form-data",
        ).get_json()
    assert body["success"] is True
    assert body["table_count"] == 1
    assert body["figure_count"] == 0


def test_query_table_intent_returns_tables(client, table_pdf):
    with open(table_pdf, "rb") as f:
        client.post(
            "/api/upload",
            data={"file": (f, "tables.pdf")},
            content_type="multipart/form-data",
        )
    body = client.post("/api/query", json={"question": "show me the tables"}).get_json()
    assert body["success"] is True
    assert len(body["tables"]) == 1
    assert body["tables"][0]["header"] == ["Method", "Accuracy", "Time (s)"]


def test_status_includes_asset_counts(client, table_pdf):
    with open(table_pdf, "rb") as f:
        client.post(
            "/api/upload",
            data={"file": (f, "tables.pdf")},
            content_type="multipart/form-data",
        )
    data = client.get("/api/status").get_json()
    assert data["table_count"] == 1
    assert data["figure_count"] == 0


# ---------- per-user library / history ----------

def test_upload_stores_paper_in_library(client, good_pdf):
    with open(good_pdf, "rb") as f:
        client.post(
            "/api/upload",
            data={"file": (f, "attention.pdf")},
            content_type="multipart/form-data",
        )
    papers = client.get("/api/papers").get_json()["papers"]
    assert len(papers) == 1
    assert papers[0]["filename"] == "attention.pdf"
    assert "data" not in papers[0]  # no raw bytes in the listing


def test_papers_isolated_per_user(tmp_path, good_pdf):
    db = Database(":memory:")
    app = create_app(embedder=FakeEmbedder(), db=db)
    app.config["TESTING"] = True
    ada, grace = app.test_client(), app.test_client()
    _sign_in(ada, "ada")
    _sign_in(grace, "grace")

    with open(good_pdf, "rb") as f:
        assert ada.post(
            "/api/upload",
            data={"file": (f, "mine.pdf")},
            content_type="multipart/form-data",
        ).get_json()["success"] is True

    assert len(ada.get("/api/papers").get_json()["papers"]) == 1
    assert grace.get("/api/papers").get_json()["papers"] == []


def test_activate_paper_loads_it_and_sets_status(client, good_pdf):
    with open(good_pdf, "rb") as f:
        up = client.post(
            "/api/upload",
            data={"file": (f, "reloaded.pdf")},
            content_type="multipart/form-data",
        ).get_json()
    pid = client.get("/api/papers").get_json()["papers"][0]["id"]

    resp = client.get(f"/api/papers/{pid}")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["success"] is True
    assert body["filename"] == "reloaded.pdf"
    # Activating a paper makes it queryable again.
    status = client.get("/api/status").get_json()
    assert status["loaded"] is True
    assert status["filename"] == "reloaded.pdf"
    assert client.post("/api/query", json={"question": "apple"}).get_json()[
        "matches_found"
    ] is True


def test_activate_missing_paper_returns_404(client):
    assert client.get("/api/papers/999999").status_code == 404


def test_activate_paper_returns_metadata(client, good_pdf):
    """Open must hand the frontend the paper's live counts, not just a filename.

    /api/status lacks char_count, so this richer Open response is the only
    way the desk can refresh the character count when re-activating a paper.
    """
    with open(good_pdf, "rb") as f:
        client.post(
            "/api/upload",
            data={"file": (f, "with-meta.pdf")},
            content_type="multipart/form-data",
        )
    pid = client.get("/api/papers").get_json()["papers"][0]["id"]

    body = client.get(f"/api/papers/{pid}").get_json()
    assert body["success"] is True
    assert body["paper_id"] == pid
    assert body["filename"] == "with-meta.pdf"
    assert body["char_count"] > 0
    assert body["chunk_count"] > 0
    # keys present even when the value is 0 (a text-only PDF has no assets)
    assert "table_count" in body
    assert "figure_count" in body


def test_activate_corrupt_paper_returns_400(client, db):
    """A stored paper whose bytes can't be indexed must 400, not crash the server."""
    user_id = db.get_user_by_username("tester")["id"]
    pid = db.add_paper(
        user_id,
        "corrupt.pdf",
        b"not a real pdf",
        {"char_count": 0, "chunk_count": 0, "table_count": 0, "figure_count": 0},
    )
    resp = client.get(f"/api/papers/{pid}")
    assert resp.status_code == 400
    body = resp.get_json()
    assert body["success"] is False
    assert body.get("error")


def test_delete_paper_removes_it(client, good_pdf):
    with open(good_pdf, "rb") as f:
        client.post(
            "/api/upload",
            data={"file": (f, "gone.pdf")},
            content_type="multipart/form-data",
        )
    pid = client.get("/api/papers").get_json()["papers"][0]["id"]
    assert client.delete(f"/api/papers/{pid}").status_code == 200
    assert client.get("/api/papers").get_json()["papers"] == []
    # Second delete -> 404.
    assert client.delete(f"/api/papers/{pid}").status_code == 404


def test_cannot_access_another_users_paper(tmp_path, good_pdf):
    db = Database(":memory:")
    app = create_app(embedder=FakeEmbedder(), db=db)
    app.config["TESTING"] = True
    ada, grace = app.test_client(), app.test_client()
    _sign_in(ada, "ada")
    _sign_in(grace, "grace")

    with open(good_pdf, "rb") as f:
        ada.post(
            "/api/upload",
            data={"file": (f, "secret.pdf")},
            content_type="multipart/form-data",
        )
    pid = ada.get("/api/papers").get_json()["papers"][0]["id"]

    # Grace cannot read or delete Ada's paper.
    assert grace.get(f"/api/papers/{pid}").status_code == 404
    assert grace.delete(f"/api/papers/{pid}").status_code == 404
    assert len(ada.get("/api/papers").get_json()["papers"]) == 1


# ---------- lightweight model self-test ----------

def test_selftest_reports_model_ok(client):
    resp = client.get("/api/selftest")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["success"] is True
    assert body["ok"] is True
    assert body["dims"] == FakeEmbedder.dim


def test_selftest_gated_when_logged_out(anon_client):
    assert anon_client.get("/api/selftest").status_code == 401
