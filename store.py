"""SQLite persistence for users and their uploaded papers.

Kept dependency-free (stdlib sqlite3) so the app has nothing new to install.
One Database instance owns a single connection (check_same_thread=False,
guarded by a lock) so it also works against an in-memory DB in tests.
"""

import os
import sqlite3
import tempfile
import threading
from datetime import datetime, timezone
from typing import Optional


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Users + per-user paper store backed by one SQLite file (or :memory:)."""

    def __init__(self, path: str = "data.db"):
        self.path = str(path)
        self._lock = threading.RLock()
        # A shared, cross-thread connection keeps :memory: working in tests and
        # is safe here because every access is serialized by self._lock.
        #
        # Serverless hosts (Vercel) run with a read-only filesystem, so the
        # on-disk path can be unusable. In that case open a temp file that the
        # process can actually write to, so users/papers still persist for the
        # life of the (warm) container. The temp file is tracked so close()
        # can delete it; if the process dies it is cleaned up by the OS.
        self._temp_file = None
        try:
            self._conn = sqlite3.connect(self.path, check_same_thread=False)
        except sqlite3.OperationalError:
            self._temp_file = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
            self.path = self._temp_file.name
            self._temp_file.close()
            self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS papers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    filename TEXT NOT NULL,
                    data BLOB NOT NULL,
                    char_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    table_count INTEGER NOT NULL,
                    figure_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
        if self._temp_file:
            try:
                os.unlink(self._temp_file)
            except OSError:
                pass
            self._temp_file = None

    # ---------- users ----------

    def create_user(self, username: str, password_hash: str) -> int:
        """Insert a new user; returns the new row id. Raises on duplicate."""
        cur = self._exec(
            "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
            (username, password_hash, _now()),
        )
        return int(cur.lastrowid)

    def user_exists(self, username: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM users WHERE username = ?", (username,)
            ).fetchone()
        return row is not None

    def get_user_by_username(self, username: str) -> Optional[dict]:
        """Return {"id","username","password_hash"} or None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT id, username, password_hash FROM users WHERE username = ?",
                (username,),
            ).fetchone()
        if row is None:
            return None
        return {"id": row[0], "username": row[1], "password_hash": row[2]}

    def get_user(self, user_id: int) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, username FROM users WHERE id = ?", (user_id,)
            ).fetchone()
        if row is None:
            return None
        return {"id": row[0], "username": row[1]}

    # ---------- papers ----------

    def add_paper(
        self,
        user_id: int,
        filename: str,
        data: bytes,
        meta: dict,
    ) -> int:
        """Store an uploaded PDF for a user; returns the new paper id.

        `meta` may provide char/chunk/table/figure counts; missing keys default to 0.
        """
        cur = self._exec(
            """
            INSERT INTO papers (
                user_id, filename, data,
                char_count, chunk_count, table_count, figure_count, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                filename,
                data,
                int(meta.get("char_count", 0)),
                int(meta.get("chunk_count", 0)),
                int(meta.get("table_count", 0)),
                int(meta.get("figure_count", 0)),
                _now(),
            ),
        )
        return int(cur.lastrowid)

    def list_papers(self, user_id: int) -> list[dict]:
        """All of a user's papers, newest first, without the (large) data column."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, filename, char_count, chunk_count,
                       table_count, figure_count, created_at
                FROM papers
                WHERE user_id = ?
                ORDER BY id DESC
                """,
                (user_id,),
            ).fetchall()
        return [
            {
                "id": r[0],
                "filename": r[1],
                "char_count": r[2],
                "chunk_count": r[3],
                "table_count": r[4],
                "figure_count": r[5],
                "created_at": r[6],
            }
            for r in rows
        ]

    def get_paper(self, paper_id: int, user_id: int) -> Optional[dict]:
        """One of a user's papers including its raw bytes, or None."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT id, filename, data, char_count, chunk_count,
                       table_count, figure_count, created_at
                FROM papers
                WHERE id = ? AND user_id = ?
                """,
                (paper_id, user_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row[0],
            "filename": row[1],
            "data": row[2],
            "char_count": row[3],
            "chunk_count": row[4],
            "table_count": row[5],
            "figure_count": row[6],
            "created_at": row[7],
        }

    def delete_paper(self, paper_id: int, user_id: int) -> bool:
        """Remove one of a user's papers; True if a row was removed."""
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM papers WHERE id = ? AND user_id = ?",
                (paper_id, user_id),
            )
            self._conn.commit()
        return cur.rowcount > 0

    # ---------- internal ----------

    def _exec(self, sql: str, params: tuple) -> "sqlite3.Cursor":
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur
