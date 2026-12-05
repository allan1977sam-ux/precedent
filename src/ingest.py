"""Document ingestion pipeline (.txt, .md, .pdf) with chunking, extraction, and linking."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import date
from pathlib import Path
import re

from pypdf import PdfReader

from src import db, embed
from src.extract import extract_memories
from src.relate import link_memories

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}

_HEADER_TOKEN_RE = re.compile(
    r"\b(PROJECT|TYPE|DATE|TITLE):\s*(.*?)(?=\s+\b(?:PROJECT|TYPE|DATE|TITLE):|$)"
)


def read_document_file(file_path: Path) -> str:
    """Read text from a .txt, .md, or .pdf file."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    if suffix in {".txt", ".md"}:
        return file_path.read_text(encoding="utf-8", errors="replace").strip()
    raise ValueError(f"Unsupported file type: {file_path.suffix}")


def parse_header_metadata(raw_text: str) -> tuple[dict[str, str], str]:
    """Parse optional Line-1 header metadata and return (metadata, body_text)."""
    today = date.today().isoformat()
    meta: dict[str, str] = {
        "project": "GENERAL",
        "doc_type": "document",
        "doc_date": today,
        "title": "",
    }
    if not raw_text:
        return meta, ""

    lines = raw_text.splitlines()
    first_line = lines[0].strip()
    matches = list(_HEADER_TOKEN_RE.finditer(first_line))
    keys_found = {m.group(1) for m in matches}

    if matches and ({"PROJECT", "TYPE", "DATE"} & keys_found):
        for match in matches:
            key = match.group(1)
            val = match.group(2).strip()
            if not val:
                continue
            if key == "PROJECT":
                meta["project"] = val
            elif key == "TYPE":
                meta["doc_type"] = val
            elif key == "DATE":
                meta["doc_date"] = val
            elif key == "TITLE":
                meta["title"] = val
        body = "\n".join(lines[1:]).lstrip("\r\n").strip()
        return meta, body

    return meta, raw_text.strip()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split text into overlapping character chunks (~500 chars with ~80 overlap)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    step = chunk_size - overlap
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start += step
    return chunks


def ingest_file(
    file_path: str | Path,
    db_path: str | None = None,
    force: bool = False,
    run_pipeline: bool = True,
) -> dict[str, object]:
    """Ingest a single document file, deduplicating on filename unless force=True."""
    path = Path(file_path)
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported extension for {path.name}")

    db.init_db(db_path)
    filename = path.name

    with closing(db.get_conn(db_path)) as conn:
        existing = db.get_document_by_filename(conn, filename)
        if existing is not None:
            if not force:
                return {
                    "doc_id": existing["id"],
                    "filename": filename,
                    "status": "skipped",
                    "chunks": 0,
                    "memories": 0,
                    "links": 0,
                }
            db.delete_document(conn, existing["id"])

        raw_text = read_document_file(path)
        meta, body_text = parse_header_metadata(raw_text)
        doc_id = db.insert_document(
            conn,
            filename=filename,
            text=body_text,
            project=meta["project"],
            doc_type=meta["doc_type"],
            doc_date=meta["doc_date"],
        )

        chunks = chunk_text(body_text)
        chunk_vecs = embed.embed_texts(chunks) if chunks else []
        chunk_rows = [
            (idx, text, embed.to_blob(vec))
            for idx, (text, vec) in enumerate(zip(chunks, chunk_vecs))
        ]
        if chunk_rows:
            db.insert_chunks(conn, doc_id, chunk_rows)

    memory_ids: list[int] = []
    link_ids: list[int] = []
    if run_pipeline:
        try:
            memory_ids = extract_memories(doc_id, db_path=db_path)
            if body_text.strip() and not memory_ids:
                with closing(db.get_conn(db_path)) as conn:
                    db.delete_document(conn, doc_id)
                return {
                    "doc_id": None,
                    "filename": filename,
                    "status": "rolled_back",
                    "chunks": 0,
                    "memories": 0,
                    "links": 0,
                }
            if memory_ids:
                link_ids = link_memories(memory_ids, db_path=db_path)
        except Exception:
            with closing(db.get_conn(db_path)) as conn:
                db.delete_document(conn, doc_id)
            raise

    return {
        "doc_id": doc_id,
        "filename": filename,
        "status": "ingested",
        "chunks": len(chunks),
        "memories": len(memory_ids),
        "links": len(link_ids),
    }


def ingest_folder(
    folder: str | Path,
    db_path: str | None = None,
    force: bool = False,
    run_pipeline: bool = True,
) -> list[dict[str, object]]:
    """Ingest all supported documents in a folder recursively in sorted order."""
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Folder not found: {root}")

    db.init_db(db_path)
    files = sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    total = len(files)
    results: list[dict[str, object]] = []
    for idx, file_path in enumerate(files, start=1):
        print(f"[{idx}/{total}] Ingesting {file_path.name}...", end=" ", flush=True)
        try:
            res = ingest_file(
                file_path, db_path=db_path, force=force, run_pipeline=run_pipeline
            )
        except Exception:
            print("-> FAILED (rolled back)", flush=True)
            raise
        if res["status"] == "skipped":
            print("-> skipped (already ingested)", flush=True)
        elif res["status"] == "rolled_back":
            print("-> 0 memories (rolled back)", flush=True)
        else:
            print(f"-> {res['memories']} memories ({res['links']} links)", flush=True)
        results.append(res)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into Precedent.")
    parser.add_argument(
        "--folder",
        default="data/documents",
        help="Folder containing .txt, .md, or .pdf files.",
    )
    parser.add_argument("--db", default=None, help="SQLite database path.")
    parser.add_argument("--force", action="store_true", help="Re-ingest existing filenames.")
    parser.add_argument(
        "--no-pipeline",
        action="store_true",
        help="Only ingest documents and chunks without extract/relate LLM calls.",
    )
    args = parser.parse_args()

    results = ingest_folder(
        args.folder,
        db_path=args.db,
        force=args.force,
        run_pipeline=not args.no_pipeline,
    )
    ingested = sum(1 for r in results if r["status"] == "ingested")
    skipped = sum(1 for r in results if r["status"] == "skipped")
    print(f"Processed {len(results)} files: {ingested} ingested, {skipped} skipped.")


if __name__ == "__main__":
    main()
