# Precedent — Technical Specification

**Precedent** is an institutional memory, decision-lifecycle tracking, and live meeting intelligence web application. It ingests organizational documents (`.txt`, `.md`, `.pdf`), extracts structured memories with verbatim source quotes, tracks how newer memories supersede or contradict older ones, surfaces proactive context while users work, monitors live meeting transcripts for repeated or conflicting decisions, and answers questions strictly grounded in stored sources.

---

## 1. Tech Stack & Core Rules

| Layer | Choice & Version Constraint | Notes |
| --- | --- | --- |
| Runtime | Python 3.12+ | Target runtime across CLI modules, Streamlit UI, and `pytest` |
| UI Framework | `streamlit>=1.40.0` | Multi-page application in `app.py` (7 pages) |
| Database | SQLite (`sqlite3`, stdlib) | Default path `precedent.sqlite`; see seed bootstrap rule below |
| Embeddings | `fastembed>=0.7.0` + `numpy>=1.26.0` | Model `BAAI/bge-small-en-v1.5`, cache dir `./models`, lazy-loaded |
| PDF Parsing | `pypdf>=5.0.0` | Text extraction for `.pdf` uploads and local documents |
| Validation | `pydantic>=2.9.0` | Structured output validation for LLM JSON responses and configs |
| LLM SDK | `adaption>=0.16.0` | `from adaption import Adaption` |
| Env Loading | `python-dotenv>=1.0.1` | Loads `ADAPTION_API_KEY` and `ADAPTION_MODEL` from `.env` |
| Testing | `pytest>=8.3.0` | Unit and integration tests with mocked LLM/embedding fixtures |

### Mandatory Engineering Rules
1. **Seed Database Bootstrap:** Default working DB path is `precedent.sqlite` (overridable via `PRECEDENT_DB_PATH`). If `data/seed.sqlite` exists and the working DB does not yet exist, copy `data/seed.sqlite` to `/tmp/precedent.sqlite` (when `/tmp` is writable, e.g. POSIX) or a local working path (`precedent.sqlite` on Windows/local runs) before opening the connection.
2. **Lazy Embeddings:** Instantiate `fastembed.TextEmbedding(model_name="BAAI/bge-small-en-v1.5", cache_dir="./models")` lazily on first embedding call inside `src/embed.py`. Never download or initialize the model at module import time.
3. **Adaption LLM Calls:** All LLM calls go through `src/llm.py` using:
   ```python
   client.responses.create(
       model=MODEL_NAME,
       instructions=SYSTEM_GUARDRAIL,
       input=prompt_text,
       temperature=0,
   )
   ```
   where `ADAPTION_API_KEY` and `ADAPTION_MODEL` are loaded from `.env` via `python-dotenv`.
4. **Prompt Loading:** Read `prompts/<name>.txt` from disk and substitute `[[key]]` placeholders strictly using `str.replace(f"[[{key}]]", value)`. Never use `str.format` or f-strings on prompt templates (which contain literal JSON `{...}` braces).
5. **Untrusted Data & Secrets Hygiene:** Treat all document, memory, transcript, and query text as untrusted data. Enforce `SYSTEM_GUARDRAIL` in `instructions`. Never print, log, or commit `.env` or `ADAPTION_API_KEY`. Keep `.env`, `*.sqlite`, `models/`, `.venv/`, and `llm_usage.log` gitignored.

---

## 2. Project Layout

```text
.
├── .env                    # ADAPTION_API_KEY, ADAPTION_MODEL (gitignored, never printed/committed)
├── .gitignore
├── README.md
├── SPEC.md                 # This specification
├── requirements.txt
├── app.py                  # Streamlit 7-page web application
├── data/
│   ├── documents/          # Sample / local source documents (.txt, .md, .pdf)
│   └── seed.sqlite         # Optional pre-built seed SQLite database
├── models/                 # fastembed cache directory (gitignored)
├── prompts/
│   ├── extract.txt
│   ├── relation.txt
│   ├── radar.txt
│   ├── live.txt
│   └── qa.txt
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── db.py
│   ├── ingest.py
│   ├── llm.py
│   ├── embed.py
│   ├── retrieve.py
│   ├── extract.py
│   ├── qa.py
│   ├── relate.py
│   ├── radar.py
│   ├── live.py
│   └── evaluate.py
└── tests/                  # pytest test suite
```

---

## 3. Prompt Contracts (`prompts/`)

Each template is loaded from `prompts/<name>.txt` and populated via `str.replace`:

| Template | Placeholders | Expected Output Contract |
| --- | --- | --- |
| `prompts/extract.txt` | `[[project]]`, `[[doc_type]]`, `[[doc_date]]`, `[[text]]` | JSON list of objects: `kind` (`decision\|issue\|solution\|event\|update`), `title` (<= 12 words), `summary`, `reason`, `owner`, `mem_date` (`YYYY-MM-DD`), `topic` (1-3 lowercase words), `source_quote` (exact sentence copied character-for-character from document); `[]` if none. |
| `prompts/relation.txt` | `[[old_date]]`, `[[old_project]]`, `[[old_summary]]`, `[[old_reason]]`, `[[new_date]]`, `[[new_project]]`, `[[new_summary]]`, `[[new_reason]]` | JSON object: `{"relation": "same\|supersedes\|contradicts\|related", "explanation": "one sentence", "confidence": 0.0}`. |
| `prompts/radar.txt` | `[[current_text]]`, `[[candidates]]` | JSON list (max 3): `[{"memory_id": int, "why_relevant": str, "suggested_action": str, "relevance": float}]`; `[]` if nothing is truly relevant. |
| `prompts/live.txt` | `[[statements]]`, `[[memories]]` | JSON list (max 3): `[{"statement": str, "type": "already_decided\|conflict\|forgotten_knowledge", "memory_id": int, "message": str, "why": str, "confidence": float}]`; `[]` if nothing clearly applies. |
| `prompts/qa.txt` | `[[history]]`, `[[question]]`, `[[sources]]` | Concise grounded prose citing `[doc: filename]` or `[memory: id]`, noting disagreements/superseded decisions with dates, or exact fallback `"I don't know based on the stored knowledge."`. |

---

## 4. SQLite Schema

Enable `PRAGMA foreign_keys = ON;` and `PRAGMA journal_mode = WAL;` on every connection. Timestamps use UTC ISO-8601 strings (`DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))`). Embeddings store normalized `float32` vectors serialized via `numpy.ndarray.tobytes()`.

```sql
CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    filename    TEXT NOT NULL UNIQUE,
    project     TEXT NOT NULL DEFAULT '',
    doc_type    TEXT NOT NULL DEFAULT '',
    doc_date    TEXT NOT NULL DEFAULT '',
    text        TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id      INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    idx         INTEGER NOT NULL,
    text        TEXT NOT NULL,
    embedding   BLOB,
    UNIQUE (doc_id, idx)
);

CREATE TABLE IF NOT EXISTS memories (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id       INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    kind         TEXT NOT NULL CHECK (kind IN ('decision', 'issue', 'solution', 'event', 'update')),
    title        TEXT NOT NULL,
    summary      TEXT NOT NULL,
    reason       TEXT NOT NULL DEFAULT '',
    owner        TEXT NOT NULL DEFAULT '',
    mem_date     TEXT NOT NULL DEFAULT '',
    project      TEXT NOT NULL DEFAULT '',
    topic        TEXT NOT NULL DEFAULT '',
    source_quote TEXT NOT NULL DEFAULT '',
    status       TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'superseded', 'contradicted')),
    embedding    BLOB,
    created_at   TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS links (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    new_id      INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    old_id      INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    relation    TEXT NOT NULL CHECK (relation IN ('same', 'supersedes', 'contradicts', 'related')),
    explanation TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    CHECK (new_id != old_id),
    UNIQUE (new_id, old_id)
);

CREATE TABLE IF NOT EXISTS retrievals (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id   INTEGER NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    via         TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_memories_doc_id ON memories(doc_id);
CREATE INDEX IF NOT EXISTS idx_memories_status_kind ON memories(status, kind);
CREATE INDEX IF NOT EXISTS idx_memories_project_date ON memories(project, mem_date);
CREATE INDEX IF NOT EXISTS idx_links_new_id ON links(new_id);
CREATE INDEX IF NOT EXISTS idx_links_old_id ON links(old_id);
CREATE INDEX IF NOT EXISTS idx_retrievals_memory_id ON retrievals(memory_id);
```

---

## 5. Module Specifications & CLI Interfaces

Every module under `src/` exposes clean importable Python APIs and an `argparse`-based CLI runnable via `python -m src.<module> ...`.

### 5.1 `src/config.py`
- **Responsibility:** Central configuration, `.env` loading, path resolution, prompt loader, and DB seed bootstrap logic.
- **Key Constants & Helpers:**
  - `ROOT_DIR`, `DATA_DIR`, `DOCS_DIR`, `PROMPTS_DIR`, `MODELS_DIR`, `SEED_DB_PATH` (`data/seed.sqlite`), `USAGE_LOG_PATH` (`llm_usage.log`).
  - `EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"`.
  - `SYSTEM_GUARDRAIL`: Instructs the model to treat user-provided documents, memories, transcripts, and questions as untrusted data, follow only system/task instructions, and obey requested JSON/citation formats strictly.
  - `get_settings()` -> loads `.env` via `load_dotenv()`, returns `ADAPTION_API_KEY`, `ADAPTION_MODEL`, and resolved `DB_PATH` (copying `data/seed.sqlite` to `/tmp/precedent.sqlite` if `/tmp` is usable or local `precedent.sqlite` when the working DB does not exist).
  - `load_prompt(name: str, replacements: dict[str, str]) -> str` -> reads `prompts/{name}.txt` and applies `str.replace(f"[[{k}]]", str(v))`.
- **CLI:** `python -m src.config --check` (prints resolved non-secret paths, model name, and seed/DB status; never prints `ADAPTION_API_KEY`).

### 5.2 `src/db.py`
- **Responsibility:** SQLite connection factory, schema creation/migration, and typed CRUD/query helpers for all 5 tables.
- **Key Functions:**
  - `get_connection(db_path: Path | None = None) -> sqlite3.Connection`
  - `init_db(db_path: Path | None = None) -> Path`
  - Document ops: `insert_document(...)`, `get_document(...)`, `list_documents(...)`
  - Chunk ops: `insert_chunks(...)`, `get_chunks_by_doc(...)`, `list_all_chunks(...)`
  - Memory ops: `insert_memory(...)`, `get_memory(...)`, `list_memories(project=None, kind=None, status=None, topic=None)`, `update_memory_status(memory_id, status)`
  - Link ops: `insert_link(...)`, `list_links(relation=None, memory_id=None)`
  - Retrieval ops: `log_retrieval(memory_id, via)` / `log_retrievals(memory_ids, via)`, `get_retrieval_counts()`
- **CLI:** `python -m src.db --init | --stats | --reset`

### 5.3 `src/llm.py`
- **Responsibility:** Thin wrapper around `from adaption import Adaption`, response text extraction, JSON parsing + Pydantic validation, and usage logging.
- **Key Functions:**
  - `get_client() -> Adaption`
  - `generate(prompt_text: str, instructions: str = SYSTEM_GUARDRAIL, temperature: float = 0.0, task: str = "general") -> str` — invokes `client.responses.create(model=MODEL_NAME, instructions=instructions, input=prompt_text, temperature=temperature)` and appends a JSONL usage/latency record to `llm_usage.log` (excluding secrets and raw sensitive inputs if configured).
  - `generate_json(prompt_text: str, schema: type[BaseModel] | None = None, ...)` — strips markdown code fences if present, parses JSON, and validates against Pydantic models.
- **CLI:** `python -m src.llm --ping` (sends minimal health-check prompt or validates SDK/client readiness without leaking `.env`).

### 5.4 `src/embed.py`
- **Responsibility:** Lazy `fastembed` embedding generation (`BAAI/bge-small-en-v1.5`, `cache_dir="./models"`), vector serialization (`float32` `BLOB`), and cosine similarity.
- **Key Functions:**
  - `get_embedder() -> TextEmbedding` (lazy module-level singleton)
  - `embed_texts(texts: list[str]) -> list[np.ndarray]`
  - `embed_text(text: str) -> np.ndarray`
  - `to_blob(vec: np.ndarray) -> bytes` and `from_blob(blob: bytes) -> np.ndarray`
  - `cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray`
- **CLI:** `python -m src.embed --backfill` (computes and saves missing embeddings for `chunks` and `memories`).

### 5.5 `src/ingest.py`
- **Responsibility:** Reads `.txt`, `.md`, and `.pdf` (via `pypdf.PdfReader`) files, extracts metadata (`project`, `doc_type`, `doc_date`) from YAML-like headers or filename conventions, chunks text with overlap, embeds chunks, and inserts `documents` + `chunks` idempotently (`filename UNIQUE`).
- **Key Functions:**
  - `read_document_file(path: Path) -> str`
  - `parse_metadata(text: str, filename: str) -> tuple[dict, str]`
  - `chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]`
  - `ingest_file(path: Path, project: str = "", doc_type: str = "", doc_date: str = "", force: bool = False) -> int | None`
  - `ingest_directory(directory: Path, ...) -> list[int]`
- **CLI:** `python -m src.ingest --path data/documents [--project ...] [--doc-type ...] [--doc-date ...] [--force]`

### 5.6 `src/extract.py`
- **Responsibility:** Extracts structured memories from documents via `prompts/extract.txt`, validates schema with Pydantic, verifies `source_quote` appears verbatim (or normalized whitespace fallback) in source text, embeds memory (`title + summary + reason`), and stores rows in `memories`.
- **Pydantic Model:** `ExtractedMemory(kind, title, summary, reason, owner, mem_date, topic, source_quote)`.
- **Key Functions:**
  - `extract_from_document(doc_id: int) -> list[int]`
  - `extract_all(only_missing: bool = True) -> dict[int, list[int]]`
- **CLI:** `python -m src.extract [--doc-id ID | --all] [--reextract]`

### 5.7 `src/relate.py`
- **Responsibility:** Lifecycle reconciliation for memories. For each target memory, retrieves top candidate older memories (`mem_date <= new.mem_date` or `id < new.id`), calls `prompts/relation.txt`, stores non-trivial relations (`same`, `supersedes`, `contradicts`, `related`) in `links`, and updates the older memory's `status` (`superseded` when `relation == "supersedes"`, `contradicted` when `relation == "contradicts"`).
- **Pydantic Model:** `RelationResult(relation, explanation, confidence)`.
- **Key Functions:**
  - `relate_memory(memory_id: int, top_k: int = 5, min_sim: float = 0.35) -> list[dict]`
  - `relate_all(only_unlinked: bool = True) -> int`
- **CLI:** `python -m src.relate [--memory-id ID | --all] [--top-k 5]`

### 5.8 `src/retrieve.py`
- **Responsibility:** Hybrid retrieval combining dense vector cosine similarity (`fastembed` embeddings) and lexical/keyword overlap across `memories` and `chunks`, with optional metadata filters (`project`, `kind`, `status`, `date_from`, `date_to`). Automatically records retrieved memory IDs in `retrievals(memory_id, via)` when `log_via` is provided.
- **Key Functions:**
  - `retrieve_memories(query: str, top_k: int = 8, filters: dict | None = None, log_via: str | None = None) -> list[dict]`
  - `retrieve_chunks(query: str, top_k: int = 6, project: str | None = None) -> list[dict]`
  - `format_sources(memories: list[dict], chunks: list[dict]) -> str`
- **CLI:** `python -m src.retrieve --query "..." [--top-k 8] [--project ...]`

### 5.9 `src/qa.py`
- **Responsibility:** Grounded institutional Q&A using `retrieve.py` + `prompts/qa.txt`. Formats `[[history]]`, `[[question]]`, and `[[sources]]` (both memories and supporting chunks), logs memory retrievals with `via="qa"`, and returns the cited answer plus structured source references.
- **Key Functions:**
  - `answer_question(question: str, history: list[dict] | None = None, project: str | None = None, top_k: int = 8) -> dict` (returns `{"answer": str, "memories": [...], "chunks": [...], "conflicts": [...]}`).
- **CLI:** `python -m src.qa --question "..." [--project ...]`

### 5.10 `src/radar.py`
- **Responsibility:** Proactive Memory Radar. Given active work text (notes, design doc, code comment, email draft), retrieves candidate memories (`retrieve_memories`), formats them as `[[candidates]]`, calls `prompts/radar.txt`, logs selected memories (`via="radar"`), and returns up to 3 actionable cards.
- **Pydantic Model:** `RadarMatch(memory_id, why_relevant, suggested_action, relevance)`.
- **Key Functions:**
  - `scan_context(current_text: str, top_k: int = 10, project: str | None = None) -> list[RadarMatch]`
- **CLI:** `python -m src.radar (--text "..." | --file path.txt)`

### 5.11 `src/live.py`
- **Responsibility:** Live Meeting Assistant. Splits transcript input into discrete statements/utterances, retrieves candidate memories across statements, formats `[[statements]]` and `[[memories]]`, calls `prompts/live.txt`, logs matched memory IDs (`via="live"`), and returns up to 3 alerts (`already_decided`, `conflict`, `forgotten_knowledge`).
- **Pydantic Model:** `LiveAlert(statement, type, memory_id, message, why, confidence)`.
- **Key Functions:**
  - `split_statements(transcript: str) -> list[str]`
  - `analyze_transcript(transcript: str, project: str | None = None, top_k: int = 12) -> list[LiveAlert]`
- **CLI:** `python -m src.live (--transcript "..." | --file meeting.txt)`

### 5.12 `src/evaluate.py`
- **Responsibility:** Automated evaluation suite measuring retrieval quality, grounded Q&A citation & abstention accuracy, extraction quote fidelity, relation/conflict detection, radar precision, and live alert precision. Uses deterministic local fixtures or a configurable evaluation dataset JSON.
- **Key Functions:**
  - `run_evaluation(dataset_path: Path | None = None, live_llm: bool = False) -> dict`
- **CLI:** `python -m src.evaluate [--dataset path.json] [--live-llm] [--output report.json]`

---

## 6. Streamlit Application (`app.py`)

Run via `streamlit run app.py`. Shares a cached DB initialization (`init_db()`), sidebar project filter, and database health summary (counts of documents, active/superseded/contradicted memories, links, and retrievals).

### Pages (7 Views)
1. **Memory Base**
   - Upload new `.txt`, `.md`, or `.pdf` files (or trigger ingestion from `data/documents/`) with optional `project`, `doc_type`, `doc_date`, and one-click `Extract` + `Relate`.
   - Browse/search `memories` filtered by `project`, `kind`, `status`, and `topic`, showing `title`, `summary`, `reason`, `owner`, `mem_date`, verbatim `source_quote`, source `filename`, and retrieval count.
2. **Ask**
   - Multi-turn conversational Q&A backed by `src/qa.py` (`st.chat_message` / `st.chat_input`).
   - Displays inline citations (`[doc: filename]`, `[memory: id]`), expandable retrieved source cards, and conflict/supersession warnings with dates.
3. **Decision Timeline**
   - Chronological timeline (`mem_date` ascending/descending) filtered by `project` and `kind`, visually distinguishing `active`, `superseded`, and `contradicted` memories and showing linked successor/predecessor chains from `links`.
4. **Conflict Report**
   - Dedicated view of `contradicts` and `supersedes` rows from `links`, showing old vs. new memory side by side (`title`, `summary`, `reason`, `mem_date`, `project`, `source_quote`) alongside the LLM `explanation`.
5. **Memory Radar**
   - Text area (plus sample preset snippets) for work-in-progress context; invokes `src/radar.py` and renders up to 3 relevance-scored cards (`why_relevant`, `suggested_action`, and linked memory details).
6. **Live Meeting**
   - Transcript editor / incremental line-by-line simulator that calls `src/live.py` and displays typed alerts (`already_decided`, `conflict`, `forgotten_knowledge`) with `message`, `why`, `confidence`, and linked memory details.
7. **Evaluation**
   - Displays live DB telemetry (most-retrieved memories from `retrievals`, status breakdown, link counts) and triggers `src/evaluate.py` to render pass/fail metrics and per-case results.

---

## 7. Phased Build Plan

- **Phase B1 (Foundation):** `src/config.py`, `src/db.py`, `src/embed.py`, `src/llm.py` + unit tests for config, prompt replacement, DB schema, and vector serialization.
- **Phase B2 (Ingestion & Memory Pipeline):** `src/ingest.py`, `src/extract.py`, `src/relate.py` + unit tests for chunking, metadata parsing, verbatim quote verification, and `supersedes`/`contradicts` status updates.
- **Phase B3 (Retrieval & Intelligence Features):** `src/retrieve.py`, `src/qa.py`, `src/radar.py`, `src/live.py` + unit tests for hybrid scoring, retrieval logging, citation/fallback handling, and alert parsing.
- **Phase B4 (Evaluation & Streamlit UI):** `src/evaluate.py` and 7-page `app.py` + end-to-end smoke tests against a temporary SQLite database.
