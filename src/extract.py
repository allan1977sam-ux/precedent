"""Structured institutional memory extraction with verbatim source quote verification."""

from __future__ import annotations

import argparse
from contextlib import closing
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from src import db, embed, llm


class ExtractedMemory(BaseModel):
    """Schema matching prompts/extract.txt JSON items."""

    kind: Literal["decision", "issue", "solution", "event", "update"]
    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    reason: str = ""
    owner: str = ""
    mem_date: str = ""
    topic: str = ""
    source_quote: str = Field(min_length=1)


def _normalize_ws(text: str) -> str:
    return " ".join(text.split()).lower()


def quote_in_text(quote: str, text: str) -> bool:
    """Verify source_quote exists in document text (verbatim first, normalized fallback)."""
    if not quote or not quote.strip():
        return False
    if quote in text:
        return True
    norm_quote = _normalize_ws(quote)
    if not norm_quote:
        return False
    return norm_quote in _normalize_ws(text)


def extract_memories(doc_id: int, db_path: str | None = None) -> list[int]:
    """Extract, verify, embed, and store memories for a single document."""
    with closing(db.get_conn(db_path)) as conn:
        doc = db.get_document(conn, doc_id)
        if doc is None:
            raise ValueError(f"Document not found: id={doc_id}")

        raw_items = llm.call_llm(
            "extract",
            {
                "project": doc["project"],
                "doc_type": doc["doc_type"],
                "doc_date": doc["doc_date"],
                "text": doc["text"],
            },
            expect_json=True,
        )
        if not isinstance(raw_items, list):
            return []

        verified: list[ExtractedMemory] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            try:
                parsed = ExtractedMemory.model_validate(item)
            except ValidationError:
                continue
            if not quote_in_text(parsed.source_quote, doc["text"]):
                continue
            verified.append(parsed)

        if not verified:
            return []

        vectors = embed.embed_texts([f"{m.title} {m.summary}" for m in verified])
        inserted_ids: list[int] = []
        for mem, vec in zip(verified, vectors):
            mem_id = db.insert_memory(
                conn,
                doc_id=doc_id,
                kind=mem.kind,
                title=mem.title.strip(),
                summary=mem.summary.strip(),
                reason=mem.reason.strip(),
                owner=mem.owner.strip(),
                mem_date=(mem.mem_date.strip() or doc["doc_date"]),
                project=doc["project"],
                topic=mem.topic.strip().lower(),
                source_quote=mem.source_quote.strip(),
                status="active",
                embedding=embed.to_blob(vec),
            )
            inserted_ids.append(mem_id)
        return inserted_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract memories from ingested documents.")
    parser.add_argument("--doc-id", type=int, default=None, help="Document ID to extract.")
    parser.add_argument("--all", action="store_true", help="Extract all documents without memories.")
    parser.add_argument("--db", default=None, help="SQLite database path.")
    args = parser.parse_args()

    db.init_db(args.db)
    if args.doc_id is not None:
        ids = extract_memories(args.doc_id, db_path=args.db)
        print(f"Extracted {len(ids)} memories for doc_id={args.doc_id}: {ids}")
    elif args.all:
        with closing(db.get_conn(args.db)) as conn:
            docs = db.list_documents(conn)
            existing_doc_ids = {
                row[0] for row in conn.execute("SELECT DISTINCT doc_id FROM memories").fetchall()
            }
        total = 0
        for doc in docs:
            if doc["id"] not in existing_doc_ids:
                ids = extract_memories(doc["id"], db_path=args.db)
                total += len(ids)
        print(f"Extracted {total} memories across unextracted documents.")
    else:
        parser.error("Provide --doc-id or --all")


if __name__ == "__main__":
    main()
