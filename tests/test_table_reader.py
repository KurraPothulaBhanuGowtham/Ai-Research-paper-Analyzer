"""Tests for table_reader: .env loading + default reader construction."""

import os
from pathlib import Path

from table_reader import (
    GeminiTableReader,
    create_default_reader,
    load_env_file,
)


def test_load_env_file_sets_missing_var(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=abc123\n")

    load_env_file(env_file)

    assert os.environ.get("GEMINI_API_KEY") == "abc123"


def test_load_env_file_keeps_existing_env_var(tmp_path, monkeypatch):
    """A variable already in the environment wins over the .env file."""
    monkeypatch.setenv("GEMINI_API_KEY", "existing")
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=from-file\n")

    load_env_file(env_file)

    assert os.environ["GEMINI_API_KEY"] == "existing"


def test_load_env_file_parses_comments_blanks_and_quotes(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OTHER_TEST_VAR", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# a comment line\n"
        "\n"
        'GEMINI_API_KEY="quoted key"\n'
        "OTHER_TEST_VAR=plain\n"
    )

    load_env_file(env_file)

    assert os.environ.get("GEMINI_API_KEY") == "quoted key"
    assert os.environ.get("OTHER_TEST_VAR") == "plain"


def test_load_env_file_missing_file_is_noop(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    load_env_file(tmp_path / "does-not-exist")

    assert os.environ.get("GEMINI_API_KEY") is None


def test_create_default_reader_uses_env_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert create_default_reader() is None

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    reader = create_default_reader()
    assert isinstance(reader, GeminiTableReader)
    assert reader.api_key == "k"


def test_env_file_makes_reader_appear(tmp_path, monkeypatch):
    """load_env_file + create_default_reader: the full .env path."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=from-dotenv\n")

    load_env_file(env_file)

    reader = create_default_reader()
    assert isinstance(reader, GeminiTableReader)
    assert reader.api_key == "from-dotenv"
