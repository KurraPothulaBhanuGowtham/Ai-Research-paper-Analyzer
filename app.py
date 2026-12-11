"""Flask application: AI Research Paper Analyzer API and web UI.

Adds session auth (signup/login/logout), a per-user document library, and a
lightweight model self-test on top of the RAG pipeline. Each user's uploads
are isolated in the database and each logged-in user gets their own
RAGAnalyzer, all sharing one embedder so the model is loaded once.
"""

import os
import tempfile
from functools import wraps
from typing import Any, Optional

from flask import Flask, jsonify, render_template, request, redirect, url_for, session
from werkzeug.security import generate_password_hash, check_password_hash

from rag_engine import RAGAnalyzer
from store import Database
from table_reader import load_env_file, create_default_reader
from vector_store import EMBED_DIM

MIN_PASSWORD_LENGTH = 6


def create_app(
    embedder: Optional[Any] = None,
    db: Optional[Database] = None,
) -> Flask:
    """
    Build the Flask app.

    :param embedder: optional custom embedder injected for testing;
                     defaults to the SentenceTransformer model.
    :param db: optional Database (e.g. an in-memory SQLite for tests);
               defaults to the shared "data.db" file.
    """
    load_env_file()
    # On serverless hosts the default Hugging Face cache dir may be read-only.
    # If we land in a non-writable temp dir (Vercel's /tmp is writable), route
    # the model download there so import can't crash on a missing cache.
    _hf_cache = tempfile.gettempdir()
    os.environ.setdefault("HF_HOME", _hf_cache)
    os.environ.setdefault("TRANSFORMERS_CACHE", _hf_cache)
    app = Flask(__name__)
    app.secret_key = os.environ.get("SECRET_KEY") or "winter-micro-dev-secret"
    # Reject unbounded request bodies: uploads are read into memory, so a
    # multi-GB "PDF" would otherwise exhaust RAM before pypdf rejects it.
    # 413 is returned by Flask for bodies above this cap.
    app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB

    database = db if db is not None else Database("data.db")
    app.config["DB"] = database

    # One shared embedder + table reader; every user's RAGAnalyzer reuses them
    # so the (heavy) model is loaded only once, not per user.
    if embedder is None:
        from sentence_transformers import SentenceTransformer
        from vector_store import EMBED_MODEL

        embedder = SentenceTransformer(EMBED_MODEL)
    table_reader = create_default_reader()
    dims = getattr(embedder, "dim", EMBED_DIM)
    model_name = getattr(embedder, "model_name", EMBED_DIM_NAME)

    analyzers: dict[int, RAGAnalyzer] = {}

    def get_analyzer(user_id: int) -> RAGAnalyzer:
        analyzer = analyzers.get(user_id)
        if analyzer is None:
            analyzer = RAGAnalyzer(embedder=embedder, table_reader=table_reader)
            analyzers[user_id] = analyzer
        return analyzer

    def api_login_required(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if session.get("user_id") is None:
                return jsonify({"success": False, "error": "Not authenticated."}), 401
            return fn(*args, **kwargs)

        return wrapper

    # ---------- auth ----------

    @app.route("/api/signup", methods=["POST"])
    def signup():
        data = request.get_json(silent=True) or {}
        username = (data.get("username") or "").strip()
        password = data.get("password") or ""
        if not username:
            return jsonify({"success": False, "error": "Username is required."}), 400
        # Duplicate is checked before password validity: a taken username is
        # 409 regardless of the password, which keeps the 409/400 split clean.
        if database.user_exists(username):
            return jsonify({"success": False, "error": "That username is already taken."}), 409
        if len(password) < MIN_PASSWORD_LENGTH:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": f"Password must be at least {MIN_PASSWORD_LENGTH} characters.",
                    }
                ),
                400,
            )
        database.create_user(username, generate_password_hash(password))
        return jsonify({"success": True}), 200

    @app.route("/api/login", methods=["POST"])
    def login():
        data = request.get_json(silent=True) or {}
        username = (data.get("username") or "").strip()
        password = data.get("password") or ""
        user = database.get_user_by_username(username)
        if user is None or not check_password_hash(user["password_hash"], password):
            return jsonify({"success": False, "error": "Invalid username or password."}), 401
        session["user_id"] = user["id"]
        session["username"] = user["username"]
        return jsonify({"success": True}), 200

    @app.route("/api/logout", methods=["POST"])
    def logout():
        session.clear()
        return jsonify({"success": True}), 200

    @app.route("/login")
    def login_page():
        return render_template("login.html")

    @app.route("/signup")
    def signup_page():
        return render_template("signup.html")

    # ---------- gated API ----------

    @app.route("/")
    def index():
        if session.get("user_id") is None:
            return redirect(url_for("login_page"))
        return render_template("index.html")

    @app.route("/api/status")
    @api_login_required
    def status():
        analyzer = get_analyzer(session["user_id"])
        loaded = analyzer.store.size() > 0
        return jsonify(
            {
                "loaded": loaded,
                "filename": analyzer.filename if loaded else None,
                "chunk_count": analyzer.store.size() if loaded else 0,
                "table_count": len(analyzer.tables),
                "figure_count": len(analyzer.figures),
            }
        )

    @app.route("/api/upload", methods=["POST"])
    @api_login_required
    def upload():
        user_id = session["user_id"]
        upload_file = request.files.get("file")
        if upload_file is None or not upload_file.filename:
            return jsonify({"success": False, "error": "No file provided."}), 400

        raw = upload_file.stream.read()
        analyzer = get_analyzer(user_id)
        try:
            metadata = analyzer.load_paper(raw)
            # The filename is not recoverable from raw bytes; use the uploaded name.
            metadata["filename"] = upload_file.filename
            analyzer.filename = upload_file.filename
        except ValueError as err:
            return jsonify({"success": False, "error": str(err)}), 400

        # Persist for the user's library/history so it can be re-activated or
        # deleted later. Only successful uploads are stored.
        paper_id = database.add_paper(user_id, upload_file.filename, raw, metadata)
        return jsonify({"success": True, "paper_id": paper_id, **metadata})

    @app.route("/api/query", methods=["POST"])
    @api_login_required
    def query():
        payload = request.get_json(silent=True)
        # A JSON body that is not an object (array, string, number, null) is
        # invalid for this endpoint; treat it like a missing payload -> 400.
        if not isinstance(payload, dict):
            payload = {}
        question = payload.get("question")
        if not question or not isinstance(question, str):
            return jsonify({"success": False, "error": "'question' field is required."}), 400

        analyzer = get_analyzer(session["user_id"])
        if not analyzer.store.size():
            return jsonify({"success": False, "error": "No document loaded yet."}), 400

        result = analyzer.answer_question(question)
        return jsonify({"success": True, **result})

    @app.route("/api/papers")
    @api_login_required
    def list_papers():
        papers = database.list_papers(session["user_id"])
        return jsonify({"papers": papers})

    @app.route("/api/papers/<int:paper_id>")
    @api_login_required
    def activate_paper(paper_id):
        paper = database.get_paper(paper_id, session["user_id"])
        if paper is None:
            return jsonify({"success": False, "error": "Paper not found."}), 404
        analyzer = get_analyzer(session["user_id"])
        try:
            analyzer.load_paper(paper["data"])
        except ValueError as err:
            return jsonify({"success": False, "error": str(err)}), 400
        analyzer.filename = paper["filename"]
        # Hand the frontend this paper's live counts so the document panel can
        # refresh on Open. /api/status has no char_count, so this is the only
        # path that updates it.
        return jsonify({
            "success": True,
            "paper_id": paper_id,
            "filename": paper["filename"],
            "char_count": paper["char_count"],
            "chunk_count": paper["chunk_count"],
            "table_count": paper["table_count"],
            "figure_count": paper["figure_count"],
        })

    @app.route("/api/papers/<int:paper_id>", methods=["DELETE"])
    @api_login_required
    def delete_paper(paper_id):
        if not database.delete_paper(paper_id, session["user_id"]):
            return jsonify({"success": False, "error": "Paper not found."}), 404
        return jsonify({"success": True})

    @app.route("/api/selftest")
    @api_login_required
    def selftest():
        try:
            out = embedder.encode(["self test probe"])
            ok = len(out[0]) == dims
        except Exception as err:  # surface any model/pipeline error to the UI
            return jsonify({"success": True, "ok": False, "dims": dims, "error": str(err)}), 200
        return jsonify({"success": True, "ok": ok, "dims": dims, "model": model_name}), 200

    return app


EMBED_DIM_NAME = "all-MiniLM-L6-v2"

# Top-level instance so serverless platforms (Vercel) can import `app:app`.
# Built once at import time; the local CLI below reuses it instead of a second
# app (a second create_app() would load the model a second time).
app = create_app()

if __name__ == "__main__":
    # use_reloader=False prevents Flask from spawning a second process, which
    # on Windows triggers WinError 1455 (pagefile exhausted) when both try to
    # map PyTorch's large DLLs into memory simultaneously.
    # $PORT is what PaaS hosts (Render) inject; 5000 is the local default.
    app.run(debug=True, use_reloader=False, port=int(os.environ.get("PORT", 5000)))
