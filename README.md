# AI Research Paper Analyzer

A full-stack RAG (Retrieval-Augmented Generation) web app for scientific PDFs. Upload a
research paper, then ask it natural-language questions — the app extracts the text and
tables, embeds the chunks, retrieves the most relevant ones, and assembles a grounded
answer with source citations. Includes multi-user accounts: every user gets an isolated
document library and their own index.

## How it works

```
PDF upload
  └─ pypdf / PyMuPDF text + table + figure extraction
       └─ sliding-window chunking (500-char chunks, 50-overlap)
            └─ Sentence Transformers embedding (all-MiniLM-L6-v2, 384-dim)
                 └─ FAISS flat L2 vector store
                      └─ top-k retrieval on each question
                           └─ LLM answer with citations (Gemini, optional)

Auth & data: SQLite (users + per-user paper blobs), Flask signed session cookies.
Tables: PyMuPDF cell extraction by default; optional Gemini API polishing via .env.
```

## Requirements

- Python 3.10+ (3.12 recommended)

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Enable AI table reading — free key from https://aistudio.google.com
copy .env.example .env   # (Windows)   |   cp .env.example .env   # (macOS/Linux)
# edit .env and set GEMINI_API_KEY — without it the app still works,
# tables are read by pure PyMuPDF extraction.

# 3. Run
python app.py
```

Open **http://localhost:5000**, sign up, upload a PDF (e.g. `sample_paper.pdf`
included in this repo), and ask questions.

> First run downloads the embedding model (~90 MB) from Hugging Face — it is cached
> after that. The model needs ~1.5 GB of RAM to load, so run it on a machine with
> at least 2 GB free memory.

## Tests

```bash
pytest
```

The suite (90+ tests) covers the PDF extractor, chunker, vector store, table reader,
RAG engine, SQLite store, and the Flask API (auth, upload, query, paper library) —
with a fake embedder, so no model download or GPU is needed.

## Project layout

| File | Purpose |
|---|---|
| `app.py` | Flask app: REST API + web UI, per-user RAG indexes, auth |
| `rag_engine.py` | RAG pipeline: chunking, embedding, retrieval, answer assembly |
| `vector_store.py` | FAISS vector store + Sentence Transformer embedder |
| `pdf_extractor.py` | Text/table/figure extraction from PDFs |
| `table_reader.py` | Table reading: PyMuPDF cells, optional Gemini polish |
| `pdf_assets.py` | Deterministic sample-PDF generator for tests |
| `store.py` | SQLite persistence: users and per-user paper library |
| `static/`, `templates/` | Frontend (vanilla HTML/CSS/JS) |
| `tests/` | pytest suite |

## API

All `/api/*` endpoints require a logged-in session (cookie via `/api/login`).

| Endpoint | Method | Description |
|---|---|---|
| `/api/signup` | POST | `{"username","password"}` → create account |
| `/api/login` | POST | `{"username","password"}` → sets session cookie |
| `/api/logout` | POST | Clears the session |
| `/api/status` | GET | Currently loaded paper + counts |
| `/api/upload` | POST | multipart `file` → extract + index a PDF |
| `/api/query` | POST | `{"question"}` → RAG answer with sources |
| `/api/papers` | GET | List your stored papers |
| `/api/papers/<id>` | GET | Re-open a stored paper into the index |
| `/api/papers/<id>` | DELETE | Remove a stored paper |
| `/api/selftest` | GET | Embedder self-check (dims, model name) |

## Deployment notes

- **Render** (recommended): `render.yaml` blueprint included — long-lived process, so
  the DB, index, and model cache persist. Use `python app.py` as the start command;
  the service needs **≥ 1 GB RAM** (the model doesn't fit in a 512 MB instance).
- **Serverless (e.g. Vercel)**: the code is hardened for read-only filesystems
  (temp-file SQLite fallback, temp-dir model cache), but a ~90 MB embedding model with
  cold starts makes serverless a poor fit — expect slow or failed imports.
- Set `SECRET_KEY` in the environment in production (falling back to a dev secret
  locally).
