"""Offline and optional live-LLM evaluation harness for Precedent."""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
from typing import Any

from src import config, db, extract, live, qa, retrieve


def evaluate_extraction_grounding(conn) -> dict[str, Any]:
    """Check what fraction of extracted memories have a verbatim quote in their document."""
    rows = conn.execute(
        """
        SELECT m.id, m.title, m.source_quote, d.filename, d.text AS doc_text
        FROM memories m
        JOIN documents d ON m.doc_id = d.id
        ORDER BY m.id ASC
        """
    ).fetchall()

    total = len(rows)
    grounded = 0
    ungrounded: list[dict[str, Any]] = []
    for row in rows:
        if extract.quote_in_text(row["source_quote"], row["doc_text"]):
            grounded += 1
        else:
            ungrounded.append(
                {"memory_id": row["id"], "title": row["title"], "filename": row["filename"]}
            )

    rate = (grounded / total) if total > 0 else 0.0
    return {
        "total_memories": total,
        "grounded_memories": grounded,
        "grounding_rate": round(rate, 4),
        "ungrounded": ungrounded,
    }


def evaluate_relations(conn, gold_relations: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify expected supersedes/contradicts links and status transitions."""
    link_rows = conn.execute(
        """
        SELECT
            l.relation,
            l.explanation,
            m_old.id AS old_id,
            m_old.status AS old_status,
            d_old.filename AS old_doc,
            m_new.id AS new_id,
            m_new.status AS new_status,
            d_new.filename AS new_doc
        FROM links l
        JOIN memories m_old ON l.old_id = m_old.id
        JOIN documents d_old ON m_old.doc_id = d_old.id
        JOIN memories m_new ON l.new_id = m_new.id
        JOIN documents d_new ON m_new.doc_id = d_new.id
        """
    ).fetchall()

    details: list[dict[str, Any]] = []
    matched = 0
    for item in gold_relations:
        old_doc = item["old_doc"]
        new_doc = item["new_doc"]
        expected_rel = item["expected_relation"]

        hit = None
        for row in link_rows:
            same_dir = row["old_doc"] == old_doc and row["new_doc"] == new_doc
            rev_dir = (
                expected_rel == "contradicts"
                and row["old_doc"] == new_doc
                and row["new_doc"] == old_doc
            )
            if (same_dir or rev_dir) and row["relation"] == expected_rel:
                hit = row
                break

        status_ok = False
        if hit is not None:
            if expected_rel == "supersedes":
                status_ok = hit["old_status"] == "superseded"
            elif expected_rel == "contradicts":
                status_ok = "contradicted" in (hit["old_status"], hit["new_status"])
            else:
                status_ok = True

        passed = hit is not None and status_ok
        if passed:
            matched += 1
        details.append(
            {
                "old_doc": old_doc,
                "new_doc": new_doc,
                "expected_relation": expected_rel,
                "found_link": hit is not None,
                "status_updated": status_ok,
                "passed": passed,
            }
        )

    total = len(gold_relations)
    return {
        "total_expected": total,
        "matched": matched,
        "accuracy": round(matched / total, 4) if total > 0 else 0.0,
        "details": details,
    }


def evaluate_qa(
    gold_qa: list[dict[str, Any]],
    db_path: str | None = None,
    live_llm: bool = False,
) -> dict[str, Any]:
    """Measure Q&A retrieval recall, citation accuracy, and abstention accuracy."""
    answerable_total = 0
    retrieval_hits = 0
    citation_hits = 0
    abstain_total = 0
    abstain_correct = 0
    details: list[dict[str, Any]] = []

    for item in gold_qa:
        question = item["question"]
        should_abstain = bool(item.get("should_abstain", False))
        expected_docs = list(item.get("expected_docs", []))

        mems = retrieve.search_memories(question, top_k=8, db_path=db_path)
        chunks = retrieve.search_chunks(question, top_k=6, db_path=db_path)
        max_score = max([m["score"] for m in mems] + [c["score"] for c in chunks], default=0.0)
        retrieved_docs = {m["filename"] for m in mems} | {c["filename"] for c in chunks}

        if should_abstain:
            abstain_total += 1
            if live_llm:
                resp = qa.answer_question(question, db_path=db_path)
                passed = resp["answer"].strip() == qa.UNKNOWN_ANSWER
            else:
                passed = max_score < config.QA_MIN_SCORE
            if passed:
                abstain_correct += 1
            details.append(
                {
                    "id": item.get("id", ""),
                    "should_abstain": True,
                    "max_score": round(max_score, 4),
                    "passed": passed,
                }
            )
            continue

        answerable_total += 1
        rec_hit = any(doc in retrieved_docs for doc in expected_docs)
        if rec_hit:
            retrieval_hits += 1

        cited_ok = False
        if live_llm:
            resp = qa.answer_question(question, db_path=db_path)
            ans = resp["answer"]
            has_tag = "[doc:" in ans or "[memory:" in ans
            mentions_doc = any(doc in ans for doc in expected_docs)
            cited_ok = has_tag and (mentions_doc or "[memory:" in ans)
            if cited_ok:
                citation_hits += 1

        details.append(
            {
                "id": item.get("id", ""),
                "should_abstain": False,
                "max_score": round(max_score, 4),
                "retrieval_hit": rec_hit,
                "citation_ok": cited_ok if live_llm else None,
            }
        )

    return {
        "answerable_total": answerable_total,
        "retrieval_hits": retrieval_hits,
        "retrieval_recall": round(retrieval_hits / answerable_total, 4)
        if answerable_total > 0
        else 0.0,
        "abstain_total": abstain_total,
        "abstain_correct": abstain_correct,
        "abstention_accuracy": round(abstain_correct / abstain_total, 4)
        if abstain_total > 0
        else 0.0,
        "citation_accuracy": round(citation_hits / answerable_total, 4)
        if (live_llm and answerable_total > 0)
        else None,
        "details": details,
    }


def evaluate_live_gating(
    gold_live: list[dict[str, Any]],
    db_path: str | None = None,
    live_llm: bool = False,
) -> dict[str, Any]:
    """Measure live meeting similarity gating precision and optional LLM alert accuracy."""
    tp = 0
    fp = 0
    tn = 0
    fn = 0
    details: list[dict[str, Any]] = []

    for item in gold_live:
        transcript = item["transcript"]
        should_trigger = bool(item.get("should_trigger", False))
        expected_doc = item.get("expected_doc")

        statements = live.split_statements(transcript)
        passing_docs: set[str] = set()
        gate_passed = False
        for stmt in statements:
            hits = live.gate_statement(stmt, db_path=db_path)
            if hits:
                gate_passed = True
                passing_docs.update(h["filename"] for h in hits)

        if should_trigger:
            doc_ok = True if not expected_doc else (expected_doc in passing_docs)
            if gate_passed and doc_ok:
                tp += 1
            else:
                fn += 1
        else:
            if gate_passed:
                fp += 1
            else:
                tn += 1

        llm_alerts = None
        if live_llm:
            llm_alerts = live.analyze_live_transcript(transcript, db_path=db_path)

        details.append(
            {
                "id": item.get("id", ""),
                "should_trigger": should_trigger,
                "gate_passed": gate_passed,
                "matched_docs": sorted(passing_docs),
                "alert_count": len(llm_alerts) if llm_alerts is not None else None,
            }
        )

    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if tn == len(gold_live) else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    total = len(gold_live)
    accuracy = (tp + tn) / total if total > 0 else 0.0
    return {
        "total": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "gating_precision": round(precision, 4),
        "gating_recall": round(recall, 4),
        "gating_accuracy": round(accuracy, 4),
        "details": details,
    }


def evaluate_retrieval_utilization(conn) -> dict[str, Any]:
    """Summarize logged retrievals from the retrievals table."""
    total_memories = int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
    total_retrievals = int(conn.execute("SELECT COUNT(*) FROM retrievals").fetchone()[0])
    unique_memories = int(
        conn.execute("SELECT COUNT(DISTINCT memory_id) FROM retrievals").fetchone()[0]
    )

    via_rows = conn.execute(
        "SELECT via, COUNT(*) AS cnt FROM retrievals GROUP BY via ORDER BY cnt DESC"
    ).fetchall()
    by_via = {row["via"]: int(row["cnt"]) for row in via_rows}

    top_rows = conn.execute(
        """
        SELECT r.memory_id, m.title, m.project, COUNT(*) AS hits
        FROM retrievals r
        JOIN memories m ON r.memory_id = m.id
        GROUP BY r.memory_id
        ORDER BY hits DESC, r.memory_id ASC
        LIMIT 10
        """
    ).fetchall()

    return {
        "total_memories": total_memories,
        "total_retrievals": total_retrievals,
        "unique_memories_retrieved": unique_memories,
        "utilization_rate": round(unique_memories / total_memories, 4)
        if total_memories > 0
        else 0.0,
        "by_via": by_via,
        "top_memories": [dict(r) for r in top_rows],
    }


def run_evaluation(
    gold_path: str | Path = "data/gold.json",
    db_path: str | None = None,
    live_llm: bool = False,
) -> dict[str, Any]:
    """Run all evaluation checks against the database and gold dataset."""
    db.init_db(db_path)
    gold_file = Path(gold_path)
    if not gold_file.exists():
        raise FileNotFoundError(f"Gold dataset not found: {gold_file}")

    gold = json.loads(gold_file.read_text(encoding="utf-8"))

    with closing(db.get_conn(db_path)) as conn:
        extraction_res = evaluate_extraction_grounding(conn)
        relation_res = evaluate_relations(conn, gold.get("relations", []))

    qa_res = evaluate_qa(gold.get("qa", []), db_path=db_path, live_llm=live_llm)
    live_res = evaluate_live_gating(gold.get("live", []), db_path=db_path, live_llm=live_llm)

    with closing(db.get_conn(db_path)) as conn:
        utilization_res = evaluate_retrieval_utilization(conn)

    return {
        "organization": gold.get("organization", ""),
        "live_llm": live_llm,
        "extraction": extraction_res,
        "relations": relation_res,
        "qa": qa_res,
        "live_gating": live_res,
        "retrieval_utilization": utilization_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Precedent against gold.json.")
    parser.add_argument("--gold", default="data/gold.json", help="Path to gold.json.")
    parser.add_argument("--db", default=None, help="SQLite database path.")
    parser.add_argument("--live-llm", action="store_true", help="Include live LLM QA/live calls.")
    parser.add_argument("--output", default=None, help="Optional JSON file to save report.")
    args = parser.parse_args()

    report = run_evaluation(gold_path=args.gold, db_path=args.db, live_llm=args.live_llm)
    rendered = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
