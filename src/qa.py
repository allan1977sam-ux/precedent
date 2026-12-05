"""Grounded institutional Q&A over retrieved memories and document chunks."""

from __future__ import annotations

import argparse
from typing import Any

from src import config, llm, retrieve

UNKNOWN_ANSWER = "I don't know based on the stored knowledge."


def _format_history(history: list[dict[str, str]] | None) -> str:
    if not history:
        return "None"
    lines: list[str] = []
    for turn in history[-8:]:
        role = str(turn.get("role", "user")).strip() or "user"
        content = str(turn.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "None"


def _format_sources(memories: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for m in memories:
        blocks.append(
            f"[memory: {m['id']}] [doc: {m['filename']}] "
            f"kind={m['kind']} status={m['status']} project={m['project']} date={m['mem_date']}\n"
            f"Title: {m['title']}\n"
            f"Summary: {m['summary']}\n"
            f"Reason: {m.get('reason', '')}\n"
            f"Quote: {m.get('source_quote', '')}"
        )
    for c in chunks:
        blocks.append(
            f"[doc: {c['filename']}] chunk={c['idx']} project={c['project']} date={c['doc_date']}\n"
            f"{c['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def answer_question(
    question: str,
    history: list[dict[str, str]] | None = None,
    db_path: str | None = None,
    project: str | None = None,
    top_k: int = 8,
    status: str | None = None,
    keyword: str | None = None,
    min_score: float | None = None,
) -> dict[str, Any]:
    """Answer a question strictly from retrieved memories and chunks, or abstain."""
    if not question or not question.strip():
        return {"answer": UNKNOWN_ANSWER, "sources": []}

    memories = retrieve.search_memories(
        question,
        project=project,
        status=status,
        top_k=top_k,
        via="qa",
        db_path=db_path,
    )
    chunks = retrieve.search_chunks(
        question,
        project=project,
        top_k=min(top_k, 6),
        db_path=db_path,
    )

    if keyword and keyword.strip():
        kw = keyword.strip().lower()
        memories = [
            m
            for m in memories
            if kw in f"{m['title']} {m['summary']} {m.get('source_quote', '')}".lower()
        ]
        chunks = [c for c in chunks if kw in c["text"].lower()]

    threshold = config.QA_MIN_SCORE if min_score is None else float(min_score)
    max_score = max(
        [m["score"] for m in memories] + [c["score"] for c in chunks],
        default=0.0,
    )
    if (not memories and not chunks) or max_score < threshold:
        return {"answer": UNKNOWN_ANSWER, "sources": []}

    sources_text = _format_sources(memories, chunks)
    history_text = _format_history(history)
    answer = llm.call_llm(
        "qa",
        {
            "history": history_text,
            "question": question.strip(),
            "sources": sources_text,
        },
        expect_json=False,
    )

    sources: list[dict[str, Any]] = []
    for m in memories:
        sources.append(
            {
                "type": "memory",
                "id": m["id"],
                "filename": m["filename"],
                "project": m["project"],
                "date": m["mem_date"],
                "status": m["status"],
                "title": m["title"],
                "score": m["score"],
                "snippet": m["summary"],
                "source_quote": m.get("source_quote", ""),
            }
        )
    for c in chunks:
        sources.append(
            {
                "type": "chunk",
                "id": c["id"],
                "filename": c["filename"],
                "project": c["project"],
                "date": c["doc_date"],
                "status": "",
                "title": f"{c['filename']}#chunk-{c['idx']}",
                "score": c["score"],
                "snippet": c["text"],
                "source_quote": c["text"],
            }
        )

    return {
        "answer": str(answer).strip(),
        "sources": sources,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a grounded question against Precedent.")
    parser.add_argument("--question", required=True, help="Question to answer.")
    parser.add_argument("--project", default=None, help="Optional project filter.")
    parser.add_argument("--db", default=None, help="SQLite database path.")
    args = parser.parse_args()

    result = answer_question(args.question, db_path=args.db, project=args.project)
    print(result["answer"])
    if result["sources"]:
        print("\nSources:")
        for src in result["sources"][:5]:
            print(f"  - [{src['type']}: {src['id']}] {src['filename']} ({src['score']:.3f})")


if __name__ == "__main__":
    main()
