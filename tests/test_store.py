"""Tests for store.Database (users + per-user paper persistence)."""

import pytest

from store import Database


@pytest.fixture
def db():
    database = Database(":memory:")
    yield database
    database.close()


def test_database_falls_back_to_writable_temp_when_path_unusable(tmp_path):
    """Serverless runtimes (Vercel) expose a read-only / no-data path.

    Pointing the store at a directory that does not exist makes
    sqlite3 refuse to open the file; the store must then fall back to a
    writable temp file so users and papers can still be created, rather
    than crashing the whole app at import time.
    """
    db = Database(str(tmp_path / "does_not_exist" / "data.db"))
    user_id = db.create_user("vercel", "hash")
    assert user_id >= 1
    assert db.get_user_by_username("vercel")["username"] == "vercel"


def test_create_user_returns_id_and_exists(db):
    uid = db.create_user("ada", "hashed")
    assert isinstance(uid, int) and uid >= 1
    assert db.user_exists("ada") is True
    assert db.user_exists("grace") is False


def test_duplicate_username_rejected(db):
    db.create_user("ada", "h1")
    with pytest.raises(Exception):
        db.create_user("ada", "h2")


def test_get_user_by_username_round_trips(db):
    uid = db.create_user("ada", "sekrit-hash")
    user = db.get_user_by_username("ada")
    assert user is not None
    assert user["id"] == uid
    assert user["username"] == "ada"
    assert user["password_hash"] == "sekrit-hash"
    assert db.get_user_by_username("nobody") is None


def test_get_user_by_id(db):
    uid = db.create_user("ada", "h")
    assert db.get_user(uid)["username"] == "ada"
    assert db.get_user(999999) is None


def test_add_and_list_papers_round_trip(db):
    uid = db.create_user("ada", "h")
    pid = db.add_paper(
        uid,
        "attention.pdf",
        b"%PDF-1.4 fake bytes",
        {
            "char_count": 1200,
            "chunk_count": 3,
            "table_count": 1,
            "figure_count": 2,
        },
    )
    rows = db.list_papers(uid)
    assert len(rows) == 1
    row = rows[0]
    assert row["id"] == pid
    assert row["filename"] == "attention.pdf"
    assert row["char_count"] == 1200
    assert row["chunk_count"] == 3
    assert row["table_count"] == 1
    assert row["figure_count"] == 2
    # The listing must NOT drag the large data blob around.
    assert "data" not in row


def test_add_paper_defaults_missing_counts_to_zero(db):
    uid = db.create_user("ada", "h")
    pid = db.add_paper(uid, "plain.pdf", b"data", {})
    row = db.list_papers(uid)[0]
    assert row["char_count"] == 0
    assert row["chunk_count"] == 0
    assert row["table_count"] == 0
    assert row["figure_count"] == 0


def test_get_paper_returns_bytes_only_for_its_owner(db):
    ada = db.create_user("ada", "h")
    grace = db.create_user("grace", "h")
    pid = db.add_paper(ada, "mine.pdf", b"%PDF secret", {"char_count": 5})

    own = db.get_paper(pid, ada)
    assert own["data"] == b"%PDF secret"
    assert own["filename"] == "mine.pdf"

    # Another user cannot read it.
    assert db.get_paper(pid, grace) is None
    # Nobody's paper id that doesn't exist.
    assert db.get_paper(pid, ada + 1000000) is None


def test_list_papers_isolated_per_user_and_newest_first(db):
    ada = db.create_user("ada", "h")
    grace = db.create_user("grace", "h")
    a1 = db.add_paper(ada, "one.pdf", b"1", {})
    db.add_paper(grace, "grace.pdf", b"g", {})
    a2 = db.add_paper(ada, "two.pdf", b"2", {})

    ada_rows = db.list_papers(ada)
    assert [r["id"] for r in ada_rows] == [a2, a1]  # newest first
    assert [r["id"] for r in db.list_papers(grace)] == [
        db.list_papers(grace)[0]["id"]
    ]
    assert [r["filename"] for r in db.list_papers(grace)] == ["grace.pdf"]


def test_delete_paper_removes_only_its_own(db):
    ada = db.create_user("ada", "h")
    grace = db.create_user("grace", "h")
    p = db.add_paper(ada, "x.pdf", b"x", {})

    # Grace deleting ada's paper does nothing.
    assert db.delete_paper(p, grace) is False
    assert len(db.list_papers(ada)) == 1

    # Ada deleting her own works.
    assert db.delete_paper(p, ada) is True
    assert db.list_papers(ada) == []
    # Second delete finds nothing.
    assert db.delete_paper(p, ada) is False
