"""Memory lifecycle linking and supersession/contradiction status transitions."""

from __future__ import annotations

import argparse
from contextlib import closing
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from src import config, db, embed, llm


class RelationDecision(BaseModel):
    """Schema matching prompts/relation.txt JSON output."""

    relation: Literal["same", "supersedes", "contradicts", "related"]
    explanation: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


def _find_candidate_older_memories(
    conn,
    new_mem,
    top_k: int = 5,
    sim_threshold: float | None = None,
) -> list[tuple[float, object]]:
    """Return up to top_k older memories (id < new_id) with cosine sim >= threshold."""
    threshold = config.SIM_THRESHOLD if sim_threshold is None else sim_threshold
    if new_mem["embedding"] is not None:
        new_vec = embed.from_blob(new_mem["embedding"])
    else:
        new_vec = embed.embed_text(f"{new_mem['title']} {new_mem['summary']}")

    older_rows = conn.execute(
        "SELECT * FROM memories WHERE id < ? AND embedding IS NOT NULL ORDER BY id DESC",
        (new_mem["id"],),
    ).fetchall()

    scored: list[tuple[float, object]] = []
    for row in older_rows:
        sim = embed.cosine_sim(new_vec, embed.from_blob(row["embedding"]))
        if sim >= threshold:
            scored.append((sim, row))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:top_k]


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
            for _sim, old_mem in candidates:
                raw = llm.call_llm(
                    "relation",
                    {
                        "old_date": old_mem["mem_date"],
                        "old_project": old_mem["project"],
                        "old_summary": old_mem["summary"],
                        "old_reason": old_mem["reason"],
                        "new_date": new_mem["mem_date"],
                        "new_project": new_mem["project"],
                        "new_summary": new_mem["summary"],
                        "new_reason": new_mem["reason"],
                    },
                    expect_json=True,
                )
                if not isinstance(raw, dict):
                    continue
                try:
                    decision = RelationDecision.model_validate(raw)
                except ValidationError:
                    continue

                link_id = db.insert_link(
                    conn,
                    new_id=new_id,
                    old_id=old_mem["id"],
                    relation=decision.relation,
                    explanation=decision.explanation.strip(),
                )
                created_link_ids.append(link_id)

                if decision.confidence >= confidence_threshold:
                    if decision.relation == "supersedes":
                        db.update_memory_status(conn, old_mem["id"], "superseded")
                    elif decision.relation == "contradicts":
                        db.update_memory_status(conn, old_mem["id"], "contradicted")

    return created_link_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Link newly extracted memories to older ones.")
    parser.add_argument("--memory-id", type=int, default=None, help="Single memory ID to link.")
    parser.add_argument("--all", action="store_true", help="Link all memories not yet linked as new_id.")
    parser.add_argument("--top-k", type=int, default=5, help="Max candidate older memories per item.")
    parser.add_argument("--db", default=None, help="SQLite database path.")
    args = parser.parse_args()

    db.init_db(args.db)
    if args.memory_id is not None:
        link_ids = link_memories([args.memory_id], db_path=args.db, top_k=args.top_k)
        print(f"Created/updated {len(link_ids)} links for memory_id={args.memory_id}")
    elif args.all:
        with closing(db.get_conn(args.db)) as conn:
            unlinked = [
                row[0]
                for row in conn.execute(
                    """
                    SELECT id FROM memories
                    WHERE id NOT IN (SELECT DISTINCT new_id FROM links)
                    ORDER BY id ASC
                    """
                ).fetchall()
            ]
        link_ids = link_memories(unlinked, db_path=args.db, top_k=args.top_k)
        print(f"Created/updated {len(link_ids)} links across {len(unlinked)} memories.")
    else:
        parser.error("Provide --memory-id or --all")


if __name__ == "__main__":
    main()
