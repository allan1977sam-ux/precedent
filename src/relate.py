"""Memory lifecycle linking and supersession/contradiction status transitions."""

from __future__ import annotations

import argparse
from contextlib import closing
import logging
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from src import db, embed, llm

logger = logging.getLogger(__name__)


class RelationDecision(BaseModel):
    """Schema matching prompts/relation.txt JSON output."""

    relation: Literal["same", "supersedes", "contradicts", "related"]
    explanation: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


RELATE_SIM_THRESHOLD = 0.58


def _find_candidate_older_memories(
    conn,
    new_mem,
    top_k: int = 5,
    sim_threshold: float = RELATE_SIM_THRESHOLD,
) -> list[tuple[float, object]]:
    """Return up to top_k same-project older candidates plus up to 5 cross-project candidates."""
    if new_mem["embedding"] is not None:
        new_vec = embed.from_blob(new_mem["embedding"])
    else:
        new_vec = embed.embed_text(f"{new_mem['title']} {new_mem['summary']}")

    new_doc = db.get_document(conn, new_mem["doc_id"])
    new_project = (new_doc["project"] if new_doc is not None else new_mem["project"]) or ""

    same_project_rows = conn.execute(
        """
        SELECT m.* FROM memories m
        JOIN documents d ON m.doc_id = d.id
        WHERE m.id < ? AND m.doc_id != ? AND d.project = ? AND m.embedding IS NOT NULL
        ORDER BY m.id DESC
        """,
        (new_mem["id"], new_mem["doc_id"], new_project),
    ).fetchall()

    other_project_rows = conn.execute(
        """
        SELECT m.* FROM memories m
        JOIN documents d ON m.doc_id = d.id
        WHERE m.id != ? AND m.doc_id != ? AND d.project != ? AND m.embedding IS NOT NULL
        ORDER BY m.id DESC
        """,
        (new_mem["id"], new_mem["doc_id"], new_project),
    ).fetchall()

    def _score_and_top(rows: list, limit: int) -> list[tuple[float, object]]:
        scored: list[tuple[float, object]] = []
        for row in rows:
            sim = embed.cosine_sim(new_vec, embed.from_blob(row["embedding"]))
            if sim >= sim_threshold:
                scored.append((sim, row))
        scored.sort(key=lambda pair: (pair[0], pair[1]["id"]), reverse=True)
        return scored[:limit]

    same_hits = _score_and_top(same_project_rows, top_k)
    cross_hits = _score_and_top(other_project_rows, max(top_k, 6))

    merged: list[tuple[float, object]] = []
    seen_ids: set[int] = set()
    for sim, row in same_hits + cross_hits:
        if row["id"] not in seen_ids:
            seen_ids.add(row["id"])
            merged.append((sim, row))
    return merged


def _link_exists(conn, mem_a: int, mem_b: int) -> bool:
    """Return True if a link already exists between mem_a and mem_b in either direction."""
    row = conn.execute(
        """
        SELECT 1 FROM links
        WHERE (new_id = ? AND old_id = ?) OR (new_id = ? AND old_id = ?)
        LIMIT 1
        """,
        (mem_a, mem_b, mem_b, mem_a),
    ).fetchone()
    return row is not None


def link_memories(
    new_memory_ids: list[int] | int,
    db_path: str | None = None,
    top_k: int = 5,
    confidence_threshold: float = 0.6,
) -> list[int]:
    """Compare new memories with older candidates and persist lifecycle links/statuses."""
    ids = [new_memory_ids] if isinstance(new_memory_ids, int) else list(new_memory_ids)
    if not ids:
        return []

    created_link_ids: list[int] = []
    with closing(db.get_conn(db_path)) as conn:
        for new_id in ids:
            new_mem = db.get_memory(conn, new_id)
            if new_mem is None:
                continue

            candidates = _find_candidate_older_memories(conn, new_mem, top_k=top_k)
            for _sim, cand_mem in candidates:
                if _link_exists(conn, new_id, cand_mem["id"]):
                    continue

                # Keep chronological order (older -> OLD, newer -> NEW) when dates differ
                if (
                    cand_mem["mem_date"]
                    and new_mem["mem_date"]
                    and cand_mem["mem_date"] > new_mem["mem_date"]
                ):
                    old_mem, target_new_mem = new_mem, cand_mem
                else:
                    old_mem, target_new_mem = cand_mem, new_mem

                try:
                    raw = llm.call_llm(
                        "relation",
                        {
                            "old_date": old_mem["mem_date"],
                            "old_project": old_mem["project"],
                            "old_summary": old_mem["summary"],
                            "old_reason": old_mem["reason"],
                            "new_date": target_new_mem["mem_date"],
                            "new_project": target_new_mem["project"],
                            "new_summary": target_new_mem["summary"],
                            "new_reason": target_new_mem["reason"],
                        },
                        expect_json=True,
                    )
                except Exception as exc:
                    logger.warning(
                        "Skipping relation link (%s -> %s): %s",
                        target_new_mem["id"],
                        old_mem["id"],
                        exc,
                    )
                    continue
                if not isinstance(raw, dict):
                    continue
                try:
                    decision = RelationDecision.model_validate(raw)
                except ValidationError:
                    continue

                link_id = db.insert_link(
                    conn,
                    new_id=target_new_mem["id"],
                    old_id=old_mem["id"],
                    relation=decision.relation,
                    explanation=decision.explanation.strip(),
                )
                created_link_ids.append(link_id)

                if decision.confidence >= confidence_threshold:
                    if decision.relation == "supersedes":
                        db.update_memory_status(conn, old_mem["id"], "superseded")
                    elif decision.relation == "contradicts":
                        if old_mem["status"] == "active":
                            db.update_memory_status(conn, old_mem["id"], "contradicted")
                        elif target_new_mem["status"] == "active":
                            db.update_memory_status(conn, target_new_mem["id"], "contradicted")

    return created_link_ids


relate_memories = link_memories


def main() -> None:
    parser = argparse.ArgumentParser(description="Link newly extracted memories to older ones.")
    parser.add_argument("--memory-id", type=int, default=None, help="Single memory ID to link.")
    parser.add_argument(
        "--doc",
        nargs="+",
        default=None,
        help="Document filename(s) whose memories should be linked.",
    )
    parser.add_argument("--all", action="store_true", help="Backfill links across all memories idempotently.")
    parser.add_argument("--top-k", type=int, default=5, help="Max candidate older memories per item.")
    parser.add_argument("--db", default=None, help="SQLite database path.")
    args = parser.parse_args()

    db.init_db(args.db)
    if args.memory_id is not None:
        link_ids = link_memories([args.memory_id], db_path=args.db, top_k=args.top_k)
        print(f"Created/updated {len(link_ids)} links for memory_id={args.memory_id}")
    elif args.doc:
        filenames = [Path(d).name for d in args.doc]
        placeholders = ",".join("?" for _ in filenames)
        with closing(db.get_conn(args.db)) as conn:
            doc_mem_ids = [
                row[0]
                for row in conn.execute(
                    f"""
                    SELECT m.id FROM memories m
                    JOIN documents d ON m.doc_id = d.id
                    WHERE d.filename IN ({placeholders})
                    ORDER BY m.id ASC
                    """,
                    filenames,
                ).fetchall()
            ]
        link_ids = link_memories(doc_mem_ids, db_path=args.db, top_k=args.top_k)
        print(
            f"Created {len(link_ids)} new links across {len(doc_mem_ids)} memories in {filenames}."
        )
    elif args.all:
        with closing(db.get_conn(args.db)) as conn:
            all_ids = [
                row[0]
                for row in conn.execute("SELECT id FROM memories ORDER BY id ASC").fetchall()
            ]
        link_ids = link_memories(all_ids, db_path=args.db, top_k=args.top_k)
        print(f"Created {len(link_ids)} new links across {len(all_ids)} memories.")
    else:
        parser.error("Provide --memory-id, --doc, or --all")


if __name__ == "__main__":
    main()
