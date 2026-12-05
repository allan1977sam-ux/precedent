"""Hybrid vector + keyword retrieval over Precedent memories and chunks."""

from __future__ import annotations

import argparse
from contextlib import closing
import re
from typing import Any

from src import db, embed

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "have", "in", "is", "it", "of", "on", "or", "that", "the",
        "to", "was", "were", "will", "with",
    }
)


def _tokenize(text: str) -> set[str]:
    tokens = set(_TOKEN_RE.findall(text.lower()))
    filtered = tokens - _STOPWORDS
    return filtered or tokens


def keyword_overlap_score(query: str, text: str) -> float:
    """Compute fraction of query tokens present in target text."""
    q_tokens = _tokenize(query)
    if not q_tokens:
        return 0.0
    t_tokens = _tokenize(text)
    if not t_tokens:
        return 0.0
    return len(q_tokens & t_tokens) / len(q_tokens)


def _hybrid_score(vec_sim: float, kw_score: float) -> float:
    base = max(0.0, vec_sim)
    if base == 0.0 and kw_score == 0.0:
        return 0.0
    return min(1.0, base + 0.15 * kw_score)


def search_memories(
    query: str,
    project: str | None = None,
    kind: str | None = None,
    status: str | None = None,
    top_k: int = 8,
    min_score: float = 0.0,
    via: str | None = None,
    db_path: str | None = None,
) -> list[dict[str, Any]]:
    """Hybrid search across stored memories with metadata and retrieval logging."""
    if not query or not query.strip() or top_k <= 0:
        return []

    clauses: list[str] = []
    params: list[Any] = []
    if project:
        clauses.append("m.project = ?")
        params.append(project)
    if kind:
        clauses.append("m.kind = ?")
        params.append(kind)
    if status:
        clauses.append("m.status = ?")
        params.append(status)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT
            m.*,
            d.filename AS filename,
            d.doc_date AS doc_date,
            d.doc_type AS doc_type,
            d.project AS doc_project
        FROM memories m
        JOIN documents d ON m.doc_id = d.id
        {where}
    """

    query_vec = embed.embed_texts([query])[0]
    hits: list[dict[str, Any]] = []

    with closing(db.get_conn(db_path)) as conn:
        rows = conn.execute(sql, params).fetchall()
        for row in rows:
            vec_sim = (
                embed.cosine_sim(query_vec, embed.from_blob(row["embedding"]))
                if row["embedding"] is not None
                else 0.0
            )
            searchable = " ".join(
                part
                for part in (
                    row["title"],
                    row["summary"],
                    row["reason"],
                    row["topic"],
                    row["project"],
                    row["source_quote"],
                )
                if part
            )
            kw_score = keyword_overlap_score(query, searchable)
            score = _hybrid_score(vec_sim, kw_score)
            if score < min_score:
                continue

            item = dict(row)
            item.pop("embedding", None)
            item["score"] = round(score, 4)
            item["vec_score"] = round(vec_sim, 4)
            item["keyword_score"] = round(kw_score, 4)
            hits.append(item)

        hits.sort(key=lambda h: (h["score"], h["vec_score"], h["id"]), reverse=True)
        selected = hits[:top_k]

        if via and selected:
            for hit in selected:
                db.log_retrieval(conn, hit["id"], via=via)

    return selected


def search_chunks(
    query: str,
    project: str | None = None,
    top_k: int = 6,
    min_score: float = 0.0,
    db_path: str | None = None,
) -> list[dict[str, Any]]:
    """Hybrid search across document chunks with document metadata."""
    if not query or not query.strip() or top_k <= 0:
        return []

    clauses: list[str] = []
    params: list[Any] = []
    if project:
        clauses.append("d.project = ?")
        params.append(project)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""
        SELECT
            c.*,
            d.filename AS filename,
            d.doc_date AS doc_date,
            d.doc_type AS doc_type,
            d.project AS project
        FROM chunks c
        JOIN documents d ON c.doc_id = d.id
        {where}
    """

    query_vec = embed.embed_texts([query])[0]
    hits: list[dict[str, Any]] = []

    with closing(db.get_conn(db_path)) as conn:
        rows = conn.execute(sql, params).fetchall()
        for row in rows:
            vec_sim = (
                embed.cosine_sim(query_vec, embed.from_blob(row["embedding"]))
                if row["embedding"] is not None
                else 0.0
            )
            kw_score = keyword_overlap_score(query, row["text"])
            score = _hybrid_score(vec_sim, kw_score)
            if score < min_score:
                continue

            item = dict(row)
            item.pop("embedding", None)
            item["score"] = round(score, 4)
            item["vec_score"] = round(vec_sim, 4)
            item["keyword_score"] = round(kw_score, 4)
            hits.append(item)

    hits.sort(key=lambda h: (h["score"], h["vec_score"], h["id"]), reverse=True)
    return hits[:top_k]


def main() -> None:
    parser = argparse.ArgumentParser(description="Search Precedent memories and chunks.")
    parser.add_argument("--query", required=True, help="Search query.")
    parser.add_argument("--project", default=None, help="Filter by project.")
    parser.add_argument("--kind", default=None, help="Filter by memory kind.")
    parser.add_argument("--status", default=None, help="Filter by memory status.")
    parser.add_argument("--top-k", type=int, default=8, help="Max results.")
    parser.add_argument("--db", default=None, help="SQLite database path.")
    args = parser.parse_args()

    memories = search_memories(
        args.query,
        project=args.project,
        kind=args.kind,
        status=args.status,
        top_k=args.top_k,
        db_path=args.db,
    )
    print(f"Found {len(memories)} memories:")
    for mem in memories:
        print(
            f"  [memory: {mem['id']}] ({mem['score']:.3f}) "
            f"[{mem['status']}] {mem['title']} ({mem['project']}, {mem['mem_date']})"
        )


if __name__ == "__main__":
    main()
