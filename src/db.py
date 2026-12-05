"""SQLite persistence layer and schema management for Precedent."""

from __future__ import annotations

import argparse
import shutil
import sqlite3
from pathlib import Path
from typing import Any

from src import config

SCHEMA_SQL = """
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
    kind         TEXT NOT NULL CHECK (kind IN ('decision', 'issue', 'solution', 'event', 'update', 'fact', 'incident')),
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
"""


def get_conn(db_path: str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with Row factory and foreign keys enabled."""
    target = str(db_path if db_path is not None else config.DB_PATH)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    if target != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_db(db_path: str | None = None) -> Path:
    """Initialize database from seed (if present and target missing) or create schema."""
    target_str = str(db_path if db_path is not None else config.DB_PATH)
    target_path = Path(target_str)
    if target_path.parent != Path("."):
        target_path.parent.mkdir(parents=True, exist_ok=True)

    if not target_path.exists() and config.SEED_DB_PATH.exists():
        shutil.copy2(config.SEED_DB_PATH, target_path)
        return target_path

    conn = get_conn(str(target_path))
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()
    return target_path


def insert_document(
    conn: sqlite3.Connection,
    filename: str,
    text: str,
    project: str = "",
    doc_type: str = "",
    doc_date: str = "",
) -> int:
    """Insert a document row and return its new ID."""
    cur = conn.execute(
        """
        INSERT INTO documents (filename, project, doc_type, doc_date, text)
        VALUES (?, ?, ?, ?, ?)
        """,
        (filename, project, doc_type, doc_date, text),
    )
    conn.commit()
    return int(cur.lastrowid)


def get_document(conn: sqlite3.Connection, doc_id: int) -> sqlite3.Row | None:
    """Fetch one document by ID."""
    return conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()


def get_document_by_filename(conn: sqlite3.Connection, filename: str) -> sqlite3.Row | None:
    """Fetch one document by unique filename."""
    return conn.execute("SELECT * FROM documents WHERE filename = ?", (filename,)).fetchone()


def delete_document(conn: sqlite3.Connection, doc_id: int) -> None:
    """Delete a document and cascade to its chunks, memories, links, and retrievals."""
    conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    conn.commit()


def list_documents(conn: sqlite3.Connection, project: str | None = None) -> list[sqlite3.Row]:
    """List documents, optionally filtered by project."""
    if project:
        return conn.execute(
            "SELECT * FROM documents WHERE project = ? ORDER BY doc_date DESC, id DESC",
            (project,),
        ).fetchall()
    return conn.execute("SELECT * FROM documents ORDER BY doc_date DESC, id DESC").fetchall()


def insert_chunks(
    conn: sqlite3.Connection,
    doc_id: int,
    chunks: list[tuple[int, str, bytes | None]],
) -> list[int]:
    """Insert (idx, text, embedding) tuples for a document and return inserted IDs."""
    ids: list[int] = []
    for idx, text, embedding in chunks:
        cur = conn.execute(
            "INSERT INTO chunks (doc_id, idx, text, embedding) VALUES (?, ?, ?, ?)",
            (doc_id, idx, text, embedding),
        )
        ids.append(int(cur.lastrowid))
    conn.commit()
    return ids


def get_chunks_by_doc(conn: sqlite3.Connection, doc_id: int) -> list[sqlite3.Row]:
    """Return ordered chunks for a document."""
    return conn.execute(
        "SELECT * FROM chunks WHERE doc_id = ? ORDER BY idx ASC", (doc_id,)
    ).fetchall()


def insert_memory(
    conn: sqlite3.Connection,
    doc_id: int,
    kind: str,
    title: str,
    summary: str,
    reason: str = "",
    owner: str = "",
    mem_date: str = "",
    project: str = "",
    topic: str = "",
    source_quote: str = "",
    status: str = "active",
    embedding: bytes | None = None,
) -> int:
    """Insert a memory row and return its ID."""
    sql = """
        INSERT INTO memories (
            doc_id, kind, title, summary, reason, owner,
            mem_date, project, topic, source_quote, status, embedding
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
    try:
        cur = conn.execute(
            sql,
            (
                doc_id,
                kind,
                title,
                summary,
                reason,
                owner,
                mem_date,
                project,
                topic,
                source_quote,
                status,
                embedding,
            ),
        )
    except sqlite3.IntegrityError as exc:
        # Backward compatibility with pre-existing DBs whose CHECK excludes 'fact'/'incident'
        if kind in {"fact", "incident"} and "CHECK constraint failed" in str(exc):
            fallback_kind = "issue" if kind == "incident" else "event"
            cur = conn.execute(
                sql,
                (
                    doc_id,
                    fallback_kind,
                    title,
                    summary,
                    reason,
                    owner,
                    mem_date,
                    project,
                    topic,
                    source_quote,
                    status,
                    embedding,
                ),
            )
        else:
            raise
    conn.commit()
    return int(cur.lastrowid)


def get_memory(conn: sqlite3.Connection, memory_id: int) -> sqlite3.Row | None:
    """Fetch a single memory by ID."""
    return conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()


def list_memories(
    conn: sqlite3.Connection,
    project: str | None = None,
    kind: str | None = None,
    status: str | None = None,
    topic: str | None = None,
) -> list[sqlite3.Row]:
    """Query memories with optional exact-match filters."""
    clauses: list[str] = []
    params: list[Any] = []
    if project:
        clauses.append("project = ?")
        params.append(project)
    if kind:
        clauses.append("kind = ?")
        params.append(kind)
    if status:
        clauses.append("status = ?")
        params.append(status)
    if topic:
        clauses.append("topic = ?")
        params.append(topic)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM memories {where} ORDER BY mem_date DESC, id DESC"
    return conn.execute(sql, params).fetchall()


def update_memory_status(conn: sqlite3.Connection, memory_id: int, status: str) -> None:
    """Update a memory's lifecycle status."""
    conn.execute("UPDATE memories SET status = ? WHERE id = ?", (status, memory_id))
    conn.commit()


def insert_link(
    conn: sqlite3.Connection,
    new_id: int,
    old_id: int,
    relation: str,
    explanation: str = "",
) -> int:
    """Insert or update a link between two memories and return its ID."""
    cur = conn.execute(
        """
        INSERT INTO links (new_id, old_id, relation, explanation)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(new_id, old_id) DO UPDATE SET
            relation = excluded.relation,
            explanation = excluded.explanation
        """,
        (new_id, old_id, relation, explanation),
    )
    conn.commit()
    if cur.lastrowid:
        return int(cur.lastrowid)
    row = conn.execute(
        "SELECT id FROM links WHERE new_id = ? AND old_id = ?", (new_id, old_id)
    ).fetchone()
    return int(row["id"])


def list_links(
    conn: sqlite3.Connection,
    relation: str | None = None,
    memory_id: int | None = None,
) -> list[sqlite3.Row]:
    """List memory links filtered by relation and/or participating memory ID."""
    clauses: list[str] = []
    params: list[Any] = []
    if relation:
        clauses.append("relation = ?")
        params.append(relation)
    if memory_id is not None:
        clauses.append("(new_id = ? OR old_id = ?)")
        params.extend([memory_id, memory_id])

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return conn.execute(f"SELECT * FROM links {where} ORDER BY id DESC", params).fetchall()


def log_retrieval(conn: sqlite3.Connection, memory_id: int, via: str) -> int:
    """Record a retrieval event for a memory."""
    cur = conn.execute(
        "INSERT INTO retrievals (memory_id, via) VALUES (?, ?)", (memory_id, via)
    )
    conn.commit()
    return int(cur.lastrowid)


def get_stats(conn: sqlite3.Connection) -> dict[str, int]:
    """Return row counts across all Precedent tables."""
    tables = ("documents", "chunks", "memories", "links", "retrievals")
    return {
        table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        for table in tables
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage Precedent SQLite database.")
    parser.add_argument("--db-path", default=None, help="Override SQLite path.")
    parser.add_argument("--init", action="store_true", help="Initialize database.")
    parser.add_argument("--stats", action="store_true", help="Print table row counts.")
    args = parser.parse_args()

    if args.init:
        path = init_db(args.db_path)
        print(f"Initialized database at {path}")
    if args.stats or not args.init:
        if args.db_path or Path(config.DB_PATH).exists():
            conn = get_conn(args.db_path)
            try:
                print(get_stats(conn))
            finally:
                conn.close()
        else:
            print("Database does not exist yet. Run with --init first.")


if __name__ == "__main__":
    main()
