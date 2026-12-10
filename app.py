"""Flask application: AI Research Paper Analyzer API and web UI."""

from typing import Any, Optional

from flask import Flask, jsonify, render_template, request

from rag_engine import RAGAnalyzer


def create_app(embedder: Optional[Any] = None) -> Flask:
    """
    Build the Flask app.

    :param embedder: optional custom embedder injected for testing;
                     defaults to the SentenceTransformer model.
    """
    app = Flask(__name__)
    analyzer = RAGAnalyzer(embedder=embedder)
    app.config["ANALYZER"] = analyzer
    # Reject unbounded request bodies: uploads are read into memory, so a
    # multi-GB "PDF" would otherwise exhaust RAM before pypdf rejects it.
    # 413 is returned by Flask for bodies above this cap.
    app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/status")
    def status():
        analyzer = app.config["ANALYZER"]
        loaded = analyzer.store.size() > 0
        return jsonify(
            {
                "loaded": loaded,
                "filename": analyzer.filename if loaded else None,
                "chunk_count": analyzer.store.size() if loaded else 0,
            }
        )

    @app.route("/api/upload", methods=["POST"])
    def upload():
        upload_file = request.files.get("file")
        if upload_file is None or not upload_file.filename:
            return jsonify({"success": False, "error": "No file provided."}), 400

        try:
            analyzer = app.config["ANALYZER"]
            metadata = analyzer.load_paper(upload_file.stream.read())
            # The filename is not recoverable from raw bytes; use the uploaded name.
            metadata["filename"] = upload_file.filename
            analyzer.filename = upload_file.filename
        except ValueError as err:
            return jsonify({"success": False, "error": str(err)}), 400

        return jsonify({"success": True, **metadata})

    @app.route("/api/query", methods=["POST"])
    def query():
        payload = request.get_json(silent=True)
        # A JSON body that is not an object (array, string, number, null) is
        # invalid for this endpoint; treat it like a missing payload -> 400.
        if not isinstance(payload, dict):
            payload = {}
        question = payload.get("question")
        if not question or not isinstance(question, str):
            return jsonify({"success": False, "error": "'question' field is required."}), 400

        analyzer = app.config["ANALYZER"]
        if not analyzer.store.size():
            return jsonify({"success": False, "error": "No document loaded yet."}), 400

        result = analyzer.answer_question(question)
        return jsonify({"success": True, **result})

    return app


if __name__ == "__main__":
    create_app().run(debug=True, port=5000)
