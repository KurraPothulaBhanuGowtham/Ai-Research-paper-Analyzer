# AI Research Paper Analyzer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a modular RAG-based AI Research Paper Analyzer in Python and HTML using `pypdf`, `sentence-transformers`, `faiss-cpu`, and `Flask`.

**Architecture:** Python modules handle PDF extraction, chunking, embedding/indexing via FAISS, and RAG context retrieval. A Flask HTTP API exposes upload and query endpoints, serving a simple HTML/JS frontend interface.

**Tech Stack:** Python 3.10+, pypdf, sentence-transformers (`all-MiniLM-L6-v2`), faiss-cpu, Flask, HTML5/CSS3/Vanilla JS, pytest.

**Spec:** Inline design approved by user (Flask backend, pypdf text extraction, sentence-transformers, FAISS vector search, Vanilla HTML/JS frontend).

## Global Constraints

- Python dependencies pinned in `requirements.txt`.
- Vector embeddings dimension: 384 (`all-MiniLM-L6-v2`).
- Modular structure with dedicated test files using `pytest`.

## Review Focus

- Empty or unreadable PDF uploaded -> `pdf_extractor.py` returns clear error / empty list without crashing.
- Multi-page document text chunking -> preserves text context with overlaps.
- Vector store query when empty -> returns safe default empty result.
- Concurrent or re-uploaded documents -> vector index resets or handles new documents properly.
- Invalid HTTP request body -> Flask API returns HTTP 400 with helpful JSON error message.

---

### Task 1: Setup Environment & PDF Text Extractor

**Files:**
- Create: `requirements.txt`
- Create: `pdf_extractor.py`
- Test: `tests/test_pdf_extractor.py`

**Interfaces:**
- Produces: `extract_text_from_pdf(pdf_file) -> str`, `chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]`

- [ ] **Step 1: Create `requirements.txt`**

List dependencies: `pypdf`, `sentence-transformers`, `faiss-cpu`, `flask`, `pytest`.

- [ ] **Step 2: Write failing tests for PDF text extraction and chunking**

Create `tests/test_pdf_extractor.py` with tests for extracting text from a generated test PDF and chunking long strings.

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_pdf_extractor.py -v`
Expected: FAIL (modules not created)

- [ ] **Step 4: Implement `pdf_extractor.py`**

Implement `extract_text_from_pdf` using `pypdf.PdfReader` and `chunk_text` with character sliding window and overlap.

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/test_pdf_extractor.py -v`
Expected: PASS

---

### Task 2: Vector Store Implementation (`vector_store.py`)

**Files:**
- Create: `vector_store.py`
- Test: `tests/test_vector_store.py`

**Interfaces:**
- Consumes: text chunks from Task 1
- Produces: `VectorStore` class with `build_index(chunks: list[str]) -> None`, `search(query: str, top_k: int = 3) -> list[dict]`

- [ ] **Step 1: Write failing tests for `VectorStore`**

Create `tests/test_vector_store.py` testing embedding initialization, indexing chunks, and searching similar vectors.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_vector_store.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `VectorStore` in `vector_store.py`**

Use `SentenceTransformer('all-MiniLM-L6-v2')` and `faiss.IndexFlatL2`. Support `build_index` and `search` with similarity scoring.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_vector_store.py -v`
Expected: PASS

---

### Task 3: RAG Retrieval Engine (`rag_engine.py`)

**Files:**
- Create: `rag_engine.py`
- Test: `tests/test_rag_engine.py`

**Interfaces:**
- Consumes: `pdf_extractor` and `VectorStore`
- Produces: `RAGAnalyzer` class with `load_paper(pdf_file) -> dict`, `answer_question(query: str) -> dict`

- [ ] **Step 1: Write failing tests for `RAGAnalyzer`**

Create `tests/test_rag_engine.py` testing paper loading, chunking, indexing, and generating context-based responses for queries.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_rag_engine.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `RAGAnalyzer` in `rag_engine.py`**

Combine PDF extraction, chunking, indexing into `VectorStore`, and context synthesis into standard query response structure with relevant source chunks.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_rag_engine.py -v`
Expected: PASS

---

### Task 4: Flask Web API Server (`app.py`)

**Files:**
- Create: `app.py`
- Test: `tests/test_app.py`

**Interfaces:**
- Consumes: `RAGAnalyzer`
- Produces: Flask app with `/api/upload` (POST), `/api/query` (POST), `/api/status` (GET), and `/` (HTML UI)

- [ ] **Step 1: Write failing integration tests for Flask API**

Create `tests/test_app.py` using Flask test client to test `/api/upload` with a test PDF file and `/api/query` with JSON payloads.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_app.py -v`
Expected: FAIL

- [ ] **Step 3: Implement Flask API endpoints in `app.py`**

Implement upload handler, error responses, JSON query parsing, and HTML route.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_app.py -v`
Expected: PASS

---

### Task 5: Web UI Frontend (HTML/CSS/JS)

**Files:**
- Create: `templates/index.html`
- Create: `static/style.css`
- Create: `static/app.js`

**Interfaces:**
- Consumes: Flask API endpoints (`/api/upload`, `/api/query`, `/api/status`)

- [ ] **Step 1: Create responsive UI template (`templates/index.html`)**

Clean UI layout featuring title, file drag-and-drop upload zone, processing status indicator, chat/query message box, and context chunk inspector.

- [ ] **Step 2: Create visual styles (`static/style.css`)**

Modern dark/light responsive layout styles, clear action buttons, status tags, and chat bubble styles.

- [ ] **Step 3: Implement frontend JavaScript logic (`static/app.js`)**

Handle file selection/drag-drop upload, display extraction metadata, render query answers and source context chunks.

- [ ] **Step 4: End-to-end verification**

Run Flask server and test full pipeline end-to-end with sample PDF upload and query.
