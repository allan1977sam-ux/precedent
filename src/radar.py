"""Proactive Memory Radar: surfaces up to 3 relevant historical memories for current work."""

from __future__ import annotations

import argparse
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from src import config, llm, retrieve


class RadarCandidateHit(BaseModel):
    """Schema matching prompts/radar.txt JSON list items."""

    memory_id: int
    why_relevant: str = Field(min_length=1)
    suggested_action: str = Field(min_length=1)
    relevance: float = Field(default=0.0, ge=0.0, le=1.0)


def _format_candidates(candidates: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for m in candidates:
        lines.append(
            f"memory_id={m['id']} | kind={m['kind']} | status={m['status']} | "
            f"project={m['project']} | date={m['mem_date']} | doc={m['filename']}\n"
            f"Title: {m['title']}\n"
            f"Summary: {m['summary']}\n"
            f"Reason: {m.get('reason', '')}"
        )
    return "\n\n".join(lines)


def scan_radar(
    current_text: str,
    project: str | None = None,
    db_path: str | None = None,
) -> list[dict[str, Any]]:
    """Find up to 3 relevant older memories for active work context."""
    if not current_text or not current_text.strip():
        return []

    candidates = retrieve.search_memories(
        current_text,
        project=project,
        top_k=8,
        min_score=config.SIM_THRESHOLD,
        via="radar",
        db_path=db_path,
    )
    if not candidates:
        return []

    by_id = {m["id"]: m for m in candidates}
    raw = llm.call_llm(
        "radar",
        {
            "current_text": current_text.strip(),
            "candidates": _format_candidates(candidates),
        },
        expect_json=True,
    )
    if not isinstance(raw, list):
        return []

    alerts: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            parsed = RadarCandidateHit.model_validate(item)
        except ValidationError:
            continue
        mem = by_id.get(parsed.memory_id)
        if mem is None or parsed.memory_id in seen_ids:
            continue
        seen_ids.add(parsed.memory_id)
        alerts.append(
            {
                "memory_id": parsed.memory_id,
                "why_relevant": parsed.why_relevant.strip(),
                "suggested_action": parsed.suggested_action.strip(),
                "relevance": float(parsed.relevance),
                "title": mem["title"],
                "project": mem["project"],
                "mem_date": mem["mem_date"],
                "kind": mem["kind"],
                "status": mem["status"],
                "filename": mem["filename"],
            }
        )
        if len(alerts) >= 3:
            break

    return alerts


def main() -> None:
    parser = argparse.ArgumentParser(description="Run proactive Memory Radar on work context.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="Current working text.")
    group.add_argument("--file", help="Path to a text file describing current work.")
    parser.add_argument("--project", default=None, help="Optional project filter.")
    parser.add_argument("--db", default=None, help="SQLite database path.")
    args = parser.parse_args()

    text = args.text
    if args.file:
        with open(args.file, "r", encoding="utf-8") as fh:
            text = fh.read()

    hits = scan_radar(text or "", project=args.project, db_path=args.db)
    print(f"Radar surfaced {len(hits)} alerts:")
    for hit in hits:
        print(f"  [memory: {hit['memory_id']}] {hit['title']} ({hit['relevance']:.2f}): {hit['suggested_action']}")


if __name__ == "__main__":
    main()
