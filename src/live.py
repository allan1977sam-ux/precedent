"""Live Meeting Assistant: gated transcript monitoring for decisions and conflicts."""

from __future__ import annotations

import argparse
from contextlib import closing
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from src import config, db, llm, retrieve

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_POLICY_DECISION_CUES = frozenset(
    {
        "allow", "buy", "cap", "capped", "change", "channel", "conflict", "contradict",
        "decide", "decided", "decision", "deploy", "keep", "limit", "mandate", "must",
        "order", "policy", "procure", "prohibit", "protocol", "purge", "replace",
        "require", "retain", "shall", "shift", "should", "stage", "standard",
        "supersede", "switch", "use",
    }
)


def _has_actionable_overlap(statement: str, hit: dict[str, Any]) -> bool:
    """Require keyword/domain overlap or explicit policy/decision cue alongside high similarity."""
    if float(hit.get("keyword_score", 0.0)) > 0.0:
        return True
    tokens = set(re.findall(r"[a-z0-9]+", statement.lower()))
    return bool(tokens & _POLICY_DECISION_CUES)


def gate_statement(statement: str, db_path: str | None = None) -> list[dict[str, Any]]:
    """Return candidate memories passing LIVE_GATE_THRESHOLD (0.72) and actionable overlap."""
    hits = retrieve.search_memories(
        statement,
        top_k=5,
        min_score=config.LIVE_GATE_THRESHOLD,
        via=None,
        db_path=db_path,
    )
    return [
        hit
        for hit in hits
        if float(hit.get("score", 0.0)) >= config.LIVE_GATE_THRESHOLD
        and _has_actionable_overlap(statement, hit)
    ]


class LiveAlertItem(BaseModel):
    """Schema matching prompts/live.txt JSON list items."""

    statement: str = Field(min_length=1)
    type: Literal["already_decided", "conflict", "forgotten_knowledge"]
    memory_id: int
    message: str = Field(min_length=1)
    why: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


def split_statements(transcript_text: str) -> list[str]:
    """Split a meeting transcript into clean individual statements."""
    if not transcript_text or not transcript_text.strip():
        return []
    statements: list[str] = []
    for raw_line in transcript_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        for part in _SENTENCE_SPLIT_RE.split(line):
            cleaned = part.strip(" -\t")
            if len(cleaned) >= 8:
                statements.append(cleaned)
    return statements


def _format_memories(memories: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for m in memories:
        lines.append(
            f"memory_id={m['id']} | kind={m['kind']} | status={m['status']} | "
            f"project={m['project']} | date={m['mem_date']} | doc={m['filename']}\n"
            f"Title: {m['title']}\n"
            f"Summary: {m['summary']}\n"
            f"Reason: {m.get('reason', '')}"
        )
    return "\n\n".join(lines)


def analyze_live_transcript(
    transcript_text: str,
    db_path: str | None = None,
) -> list[dict[str, Any]]:
    """Gate meeting statements by similarity and raise up to 3 memory alerts."""
    statements = split_statements(transcript_text)
    if not statements:
        return []

    gated_statements: list[str] = []
    candidate_map: dict[int, dict[str, Any]] = {}

    for stmt in statements:
        hits = gate_statement(stmt, db_path=db_path)
        if not hits:
            continue
        gated_statements.append(stmt)
        for hit in hits:
            existing = candidate_map.get(hit["id"])
            if existing is None or hit["score"] > existing["score"]:
                candidate_map[hit["id"]] = hit

    if not gated_statements or not candidate_map:
        return []

    top_candidates = sorted(
        candidate_map.values(),
        key=lambda m: (m["score"], m["id"]),
        reverse=True,
    )[:12]
    top_map = {m["id"]: m for m in top_candidates}

    with closing(db.get_conn(db_path)) as conn:
        for mem in top_candidates:
            db.log_retrieval(conn, mem["id"], via="live")

    raw = llm.call_llm(
        "live",
        {
            "statements": "\n".join(f"- {s}" for s in gated_statements),
            "memories": _format_memories(top_candidates),
        },
        expect_json=True,
    )
    if not isinstance(raw, list):
        return []

    alerts: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        normalized = dict(item)
        if isinstance(normalized.get("type"), str):
            normalized["type"] = normalized["type"].strip().lower()
        try:
            parsed = LiveAlertItem.model_validate(normalized)
        except ValidationError:
            continue

        mem = top_map.get(parsed.memory_id)
        if mem is None:
            continue

        alerts.append(
            {
                "statement": parsed.statement.strip(),
                "type": parsed.type,
                "memory_id": parsed.memory_id,
                "message": parsed.message.strip(),
                "why": parsed.why.strip(),
                "confidence": float(parsed.confidence),
                "title": mem["title"],
                "project": mem["project"],
                "mem_date": mem["mem_date"],
                "status": mem["status"],
                "filename": mem["filename"],
            }
        )
        if len(alerts) >= 3:
            break

    return alerts


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze live meeting transcript against memory.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--transcript", help="Meeting transcript text.")
    group.add_argument("--file", help="Path to a transcript file.")
    parser.add_argument("--db", default=None, help="SQLite database path.")
    args = parser.parse_args()

    text = args.transcript
    if args.file:
        with open(args.file, "r", encoding="utf-8") as fh:
            text = fh.read()

    alerts = analyze_live_transcript(text or "", db_path=args.db)
    print(f"Live meeting raised {len(alerts)} alerts:")
    for alert in alerts:
        print(
            f"  [{alert['type']}] (memory: {alert['memory_id']} - {alert['title']}): "
            f"{alert['message']}"
        )


if __name__ == "__main__":
    main()
