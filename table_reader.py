"""Pluggable table readers: turn raw page text around a table into clean rows.

The default reader uses Google Gemini's free API (key from aistudio.google.com).
``create_default_reader()`` returns None when no key is configured, in which
case callers fall back to pure PyMuPDF cell extraction — so the app works
with no key at all.

To use a different provider (Groq, Mistral, OpenRouter), write a class with a
``read_table(text) -> dict`` method and pass it to ``extract_tables`` — the
rest of the pipeline never changes.
"""

import json
import os
from pathlib import Path
from typing import Optional, Union

import requests

GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
GEMINI_DEFAULT_MODEL = "gemini-2.0-flash"
GEMINI_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)

_TABLE_PROMPT = """\
You are a data-extraction tool. The text below is the region of one table \
copied from a research paper. It may be jumbled: numbers and cell values are \
often flattened onto single lines.

Reconstruct the table and respond with ONLY this JSON object:
{
  "header": [column titles, in order],
  "rows": [one list of cell values per data row]
}

Rules:
- Every cell is a string. Preserve numbers, units and subscripts exactly as written.
- Empty cells are the empty string "".
- Do not invent cells that are not in the text.
"""


class TableReadError(Exception):
    """Raised when a table reader cannot produce structured rows/columns."""


class GeminiTableReader:
    """Reads a table's page text via Gemini's free tier (REST API, no SDK)."""

    def __init__(self, api_key, model=GEMINI_DEFAULT_MODEL, timeout=60):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def read_table(self, text):
        """Return {"header": [...], "rows": [[...]]} or raise TableReadError."""
        url = GEMINI_ENDPOINT.format(model=self.model)
        payload = {
            "contents": [
                {"parts": [{"text": _TABLE_PROMPT + "\n\nTable region text:\n" + text}]}
            ],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        response = requests.post(
            url,
            params={"key": self.api_key},
            json=payload,
            timeout=self.timeout,
        )
        if response.status_code != 200:
            raise TableReadError(
                f"Gemini API error {response.status_code}: {response.text[:200]}"
            )
        data = response.json()
        try:
            raw = data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as err:
            raise TableReadError("Unexpected shape in Gemini response.") from err
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, ValueError) as err:
            raise TableReadError("Gemini did not return valid JSON.") from err


def load_env_file(path: Optional[Union[str, Path]] = None) -> dict:
    """
    Load KEY=VALUE pairs from a .env file into os.environ.

    - Ignores blank lines and comments starting with '#'.
    - Strips surrounding quotes (' or ") from values.
    - Does NOT overwrite variables already present in os.environ.
    - Missing files are silently ignored (key remains optional).

    :param path: path to .env file (defaults to Path(".env") in cwd).
    :return: dict of variables that were newly added to os.environ.
    """
    target = Path(path) if path is not None else Path(".env")
    if not target.is_file():
        return {}

    loaded = {}
    try:
        content = target.read_text(encoding="utf-8")
    except OSError:
        return {}

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and (
            (val.startswith('"') and val.endswith('"'))
            or (val.startswith("'") and val.endswith("'"))
        ):
            val = val[1:-1]
        if key not in os.environ:
            os.environ[key] = val
            loaded[key] = val

    return loaded


def create_default_reader():
    """Gemini reader if GEMINI_API_KEY is set, else None (PyMuPDF-only mode)."""
    load_env_file()
    key = os.environ.get(GEMINI_API_KEY_ENV, "").strip()
    return GeminiTableReader(key) if key else None
