"""Structured institutional memory extraction with verbatim source quote verification."""

from __future__ import annotations

import argparse
from contextlib import closing
from difflib import SequenceMatcher
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from src import db, embed, llm

VALID_KINDS = frozenset({"decision", "issue", "solution", "event", "update", "fact", "incident"})
QUOTE_SNAP_THRESHOLD = 0.35

_OPERATIONAL_TERMS = (
    "decided",
    "decision",
    "policy",
    "incident",
    "outage",
    "limit",
    "must",
    "shall",
    "protocol",
    "replaced",
    "updated",
    "vendor",
    "channel",
    "consent",
    "interval",
    "supersedes",
    "standard",
    "flooded",
    "relocated",
    "capped",
    "resolved",
    "switched",
    "require",
)

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "with",
    }
)


class ExtractedMemory(BaseModel):
    """Normalized schema for extracted institutional memories."""

    kind: Literal["decision", "issue", "solution", "event", "update", "fact", "incident"] = "fact"
    title: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    reason: str = ""
    owner: str = ""
    mem_date: str = ""
    topic: str = ""
    source_quote: str = Field(min_length=1)


def _normalize_for_grounding(text: str) -> str:
    """Normalize curly/smart quotes and collapse internal whitespace."""
    normalized = (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    return re.sub(r"\s+", " ", normalized).strip()


def _token_overlap_ratio(a: str, b: str) -> float:
    """Compute meaningful token overlap ratio between two normalized strings."""
    tokens_a = {t for t in re.findall(r"[a-z0-9]+", a.lower()) if t not in _STOPWORDS}
    tokens_b = {t for t in re.findall(r"[a-z0-9]+", b.lower()) if t not in _STOPWORDS}
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / max(len(tokens_a), len(tokens_b))


def _strip_yaml_frontmatter(text: str) -> str:
    """Remove leading YAML frontmatter block if present."""
    if text.startswith("---"):
        lines = text.splitlines()
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                return "\n".join(lines[idx + 1 :])
    return text


def _candidate_spans(text: str) -> list[str]:
    """Build candidate verbatim lines, sentences, and adjacent 2-sentence windows from body."""
    body = _strip_yaml_frontmatter(text)
    spans: list[str] = []
    seen: set[str] = set()

    def _add(s: str) -> None:
        cleaned = s.strip()
        if cleaned and cleaned not in seen and cleaned in text:
            seen.add(cleaned)
            spans.append(cleaned)

    for line in body.splitlines():
        line_clean = line.strip()
        if not line_clean or line_clean.startswith("#"):
            continue
        _add(line_clean)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", line_clean) if s.strip()]
        for s in sentences:
            _add(s)
        for i in range(len(sentences) - 1):
            window = f"{sentences[i]} {sentences[i + 1]}"
            _add(window)
    return spans


def _exact_normalized_span(quote: str, text: str) -> str | None:
    """Find exact substring in text matching quote after quote/whitespace normalization."""
    norm_quote = _normalize_for_grounding(quote)
    if not norm_quote:
        return None
    parts: list[str] = []
    for ch in norm_quote:
        if ch == " ":
            parts.append(r"\s+")
        elif ch == "'":
            parts.append(r"['\u2018\u2019]")
        elif ch == '"':
            parts.append(r'["\u201c\u201d]')
        else:
            parts.append(re.escape(ch))
    pattern = re.compile("".join(parts), re.IGNORECASE)
    match = pattern.search(text)
    if match:
        return text[match.start() : match.end()].strip()
    return None


def snap_quote_to_text(quote: str, text: str, fallback_text: str = "") -> str | None:
    """Return a verbatim substring from text matching quote (or fallback_text), or None."""
    target = quote.strip() if (quote and quote.strip()) else fallback_text.strip()
    if not target:
        return None
    if target in text:
        return target

    exact_span = _exact_normalized_span(target, text)
    if exact_span:
        return exact_span

    norm_target = _normalize_for_grounding(target).lower()
    if not norm_target:
        return None

    best_span: str | None = None
    best_score = 0.0
    for cand in _candidate_spans(text):
        norm_cand = _normalize_for_grounding(cand).lower()
        if not norm_cand:
            continue
        seq_ratio = SequenceMatcher(None, norm_target, norm_cand).ratio()
        tok_ratio = _token_overlap_ratio(norm_target, norm_cand)
        score = max(seq_ratio, tok_ratio)
        if score > best_score:
            best_score = score
            best_span = cand

    if best_span is not None and best_score >= QUOTE_SNAP_THRESHOLD:
        return best_span
    return None


def _deterministic_fallback_memory(
    doc_text: str,
    doc_type: str,
    doc_date: str,
    filename: str = "",
) -> ExtractedMemory | None:
    """Deterministically extract 1 verbatim-grounded memory when LLM extraction yields none."""
    spans = _candidate_spans(doc_text)
    if not spans:
        return None

    # Prefer body sentences (not short email header lines like Owner:/From:/To:)
    body_spans = [
        s
        for s in spans
        if not re.match(r"^(Owner|From|To|Date|Subject|Kaaval Relief Collective)\b", s, re.IGNORECASE)
    ]
    pool = body_spans or spans

    # Prefer single-sentence or single-line spans >= 30 chars with operational signal
    def _rank(span: str) -> tuple[int, int, int]:
        low = span.lower()
        hits = sum(1 for term in _OPERATIONAL_TERMS if term in low)
        long_enough = 1 if len(span) >= 30 else 0
        # Slight preference for single sentences over huge multi-sentence blocks
        sentence_like = 1 if span.endswith((".", "!", "?")) and span.count(".") <= 2 else 0
        return (hits, long_enough, sentence_like * 1000 + min(len(span), 300))

    best_span = max(pool, key=_rank)
    if best_span not in doc_text:
        return None

    low_all = f"{best_span} {doc_text}".lower()
    if doc_type == "report" or any(
        w in low_all
        for w in ("incident", "outage", "flooded", "delayed", "overheated", "blew", "disintegrated")
    ):
        kind: Literal["decision", "issue", "solution", "event", "update", "fact", "incident"] = "incident"
    elif doc_type in {"design_note", "meeting", "update"} or any(
        w in low_all
        for w in ("decided", "decision", "must", "shall", "policy", "protocol", "capped", "limit", "supersedes", "replaced", "updated")
    ):
        kind = "decision"
    else:
        kind = "fact"

    stem = re.sub(r"^\d+_[a-z]_", "", filename.rsplit(".", 1)[0]).replace("_", " ").strip()
    words = best_span.split()
    title = stem.title() if stem else " ".join(words[:10]).rstrip(".,;:")
    if len(title.split()) > 12:
        title = " ".join(title.split()[:12])

    return ExtractedMemory(
        kind=kind,
        title=title or "Document record",
        summary=best_span,
        reason="",
        owner="",
        mem_date=doc_date,
        topic="",
        source_quote=best_span,
    )


def quote_in_text(quote: str, text: str) -> bool:
    """Verify source_quote exists in document text (verbatim first, normalized fallback)."""
    if not quote or not quote.strip():
        return False
    if quote in text:
        return True
    norm_quote = _normalize_for_grounding(quote)
    if not norm_quote:
        return False
    norm_text = _normalize_for_grounding(text)
    return norm_quote in norm_text or norm_quote.lower() in norm_text.lower()


def _unwrap_items(raw: Any) -> list[Any]:
    """Unwrap dict-wrapped memory lists into a plain list."""
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        unwrapped = (
            raw.get("memories")
            or raw.get("items")
            or next((v for v in raw.values() if isinstance(v, list)), [])
        )
        return unwrapped if isinstance(unwrapped, list) else []
    return []


def _normalize_item(item: dict[str, Any], doc_date: str) -> dict[str, Any]:
    """Normalize common LLM key aliases into ExtractedMemory fields."""
    raw_kind = str(item.get("kind") or item.get("type") or item.get("category") or "fact").strip().lower()
    kind = raw_kind if raw_kind in VALID_KINDS else "fact"

    title = str(item.get("title") or item.get("summary") or item.get("decision") or "").strip()
    detail = str(
        item.get("summary")
        or item.get("detail")
        or item.get("description")
        or item.get("content")
        or item.get("reason")
        or title
    ).strip()
    if not title:
        title = detail[:80]

    source_quote = str(
        item.get("source_quote") or item.get("quote") or item.get("evidence") or ""
    ).strip()
    mem_date = str(item.get("mem_date") or item.get("date") or doc_date).strip() or doc_date

    return {
        "kind": kind,
        "title": title,
        "summary": detail,
        "reason": str(item.get("reason") or "").strip(),
        "owner": str(item.get("owner") or "").strip(),
        "mem_date": mem_date,
        "topic": str(item.get("topic") or "").strip().lower(),
        "source_quote": source_quote,
    }


def _verify_items(raw_items: list[Any], doc_text: str, doc_date: str) -> list[ExtractedMemory]:
    verified: list[ExtractedMemory] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        normalized = _normalize_item(item, doc_date)
        snapped_quote = snap_quote_to_text(
            normalized["source_quote"],
            doc_text,
            fallback_text=normalized["summary"],
        )
        if not snapped_quote:
            continue
        normalized["source_quote"] = snapped_quote
        try:
            parsed = ExtractedMemory.model_validate(normalized)
        except ValidationError:
            continue
        verified.append(parsed)
    return verified


def extract_memories(doc_id: int, db_path: str | None = None) -> list[int]:
    """Extract, verify, embed, and store memories for a single document."""
    with closing(db.get_conn(db_path)) as conn:
        doc = db.get_document(conn, doc_id)
        if doc is None:
            raise ValueError(f"Document not found: id={doc_id}")

        variables = {
            "project": doc["project"],
            "doc_type": doc["doc_type"],
            "doc_date": doc["doc_date"],
            "text": doc["text"],
        }
        raw_items = _unwrap_items(llm.call_llm("extract", variables, expect_json=True))
        verified = _verify_items(raw_items, doc["text"], doc["doc_date"])

        if not verified and (raw_items or len(doc["text"].strip()) > 50):
            retry_items = _unwrap_items(llm.call_llm("extract", variables, expect_json=True))
            verified = _verify_items(retry_items, doc["text"], doc["doc_date"])

        if not verified and doc["text"].strip():
            fallback = _deterministic_fallback_memory(
                doc["text"],
                doc["doc_type"],
                doc["doc_date"],
                doc["filename"],
            )
            if fallback is not None:
                verified = [fallback]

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
