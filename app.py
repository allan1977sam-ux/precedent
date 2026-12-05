"""Precedent — 7-page Streamlit UI for institutional memory and decision lifecycle."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import tempfile

import streamlit as st

from src import config, db, evaluate, ingest, live, qa, radar

PAGES = [
    "Memory Base",
    "Ask",
    "Decision Timeline",
    "Conflict Report",
    "Memory Radar",
    "Live Meeting",
    "Evaluation",
]

STATUS_STYLES = {
    "active": ("#15803d", "#dcfce7"),
    "superseded": ("#92400e", "#fef3c7"),
    "contradicted": ("#b91c1c", "#fee2e2"),
}


def _status_badge(status: str) -> str:
    fg, bg = STATUS_STYLES.get(status, ("#374151", "#f3f4f6"))
    return (
        f"<span style='display:inline-block;padding:2px 8px;border-radius:6px;"
        f"font-size:12px;font-weight:500;color:{fg};background:{bg};'>"
        f"{status}</span>"
    )


def _apply_styles() -> None:
    st.markdown(
        """
        <style>
        .precedent-card {
            border: 1px solid rgba(128, 128, 128, 0.22);
            border-radius: 12px;
            padding: 16px 20px;
            margin-bottom: 12px;
            background: rgba(255, 255, 255, 0.02);
        }
        .precedent-meta {
            font-size: 12px;
            opacity: 0.78;
            font-variant-numeric: tabular-nums;
            margin-bottom: 6px;
        }
        .precedent-quote {
            border-left: 3px solid rgba(128, 128, 128, 0.35);
            padding-left: 12px;
            margin-top: 8px;
            font-size: 13px;
            opacity: 0.88;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _fetch_memories_with_docs(
    db_path: str,
    project: str | None = None,
    kind: str | None = None,
    status: str | None = None,
    order_asc: bool = False,
) -> list[dict]:
    clauses: list[str] = []
    params: list[str] = []
    if project and project != "All":
        clauses.append("m.project = ?")
        params.append(project)
    if kind and kind != "All":
        clauses.append("m.kind = ?")
        params.append(kind)
    if status and status != "All":
        clauses.append("m.status = ?")
        params.append(status)

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    order = "ORDER BY m.mem_date ASC, m.id ASC" if order_asc else "ORDER BY m.mem_date DESC, m.id DESC"
    sql = f"""
        SELECT m.*, d.filename, d.doc_type, d.doc_date
        FROM memories m
        JOIN documents d ON m.doc_id = d.id
        {where}
        {order}
    """
    with closing(db.get_conn(db_path)) as conn:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def _fetch_projects(db_path: str) -> list[str]:
    with closing(db.get_conn(db_path)) as conn:
        rows = conn.execute(
            "SELECT DISTINCT project FROM memories WHERE project != '' ORDER BY project ASC"
        ).fetchall()
    return [r["project"] for r in rows]


def _render_memory_card(mem: dict) -> None:
    badge = _status_badge(mem.get("status", "active"))
    meta = (
        f"ID {mem['id']} · {mem['kind']} · Project {mem['project'] or 'GENERAL'} · "
        f"{mem['mem_date'] or 'undated'} · {mem.get('filename', '')}"
    )
    owner = f" · Owner: {mem['owner']}" if mem.get("owner") else ""
    reason_html = f"<div style='margin-top:6px;font-size:13px;'><strong>Reason:</strong> {mem['reason']}</div>" if mem.get("reason") else ""
    quote_html = f"<div class='precedent-quote'>\"{mem['source_quote']}\"</div>" if mem.get("source_quote") else ""
    st.markdown(
        f"""
        <div class='precedent-card'>
            <div style='display:flex;justify-content:space-between;align-items:center;gap:12px;'>
                <strong style='font-size:16px;'>{mem['title']}</strong>
                {badge}
            </div>
            <div class='precedent-meta'>{meta}{owner}</div>
            <div style='font-size:14px;line-height:1.5;'>{mem['summary']}</div>
            {reason_html}
            {quote_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _page_memory_base(db_path: str) -> None:
    st.header("Memory Base")
    st.caption("Ingest documents and browse extracted institutional memories with verbatim source quotes.")

    with st.expander("Ingest documents", expanded=False):
        col1, col2 = st.columns([2, 1])
        with col1:
            uploaded = st.file_uploader(
                "Upload .txt, .md, or .pdf files",
                type=["txt", "md", "pdf"],
                accept_multiple_files=True,
            )
            force_upload = st.checkbox("Overwrite if filename already exists", value=False)
            if uploaded and st.button("Ingest uploaded files", type="primary"):
                with tempfile.TemporaryDirectory() as tmpdir:
                    for file in uploaded:
                        dest = Path(tmpdir) / file.name
                        dest.write_bytes(file.getvalue())
                        res = ingest.ingest_file(dest, db_path=db_path, force=force_upload)
                        st.write(f"`{res['filename']}`: {res['status']} ({res['memories']} memories, {res['links']} links)")
        with col2:
            docs_dir = st.text_input("Local folder path", value=str(config.DATA_DIR / "documents"))
            force_folder = st.checkbox("Force re-ingest folder", value=False)
            if st.button("Ingest folder"):
                results = ingest.ingest_folder(docs_dir, db_path=db_path, force=force_folder)
                ingested_n = sum(1 for r in results if r["status"] == "ingested")
                skipped_n = sum(1 for r in results if r["status"] == "skipped")
                st.success(f"Processed {len(results)} files ({ingested_n} ingested, {skipped_n} skipped).")

    projects = ["All"] + _fetch_projects(db_path)
    c1, c2, c3, c4 = st.columns(4)
    project_f = c1.selectbox("Project", projects)
    kind_f = c2.selectbox("Kind", ["All", "decision", "issue", "solution", "event", "update"])
    status_f = c3.selectbox("Status", ["All", "active", "superseded", "contradicted"])
    search_q = c4.text_input("Filter text", placeholder="Keyword")

    memories = _fetch_memories_with_docs(db_path, project=project_f, kind=kind_f, status=status_f)
    if search_q.strip():
        needle = search_q.strip().lower()
        memories = [
            m
            for m in memories
            if needle in f"{m['title']} {m['summary']} {m['reason']} {m['topic']} {m['source_quote']}".lower()
        ]

    st.write(f"Showing **{len(memories)}** memories")
    for mem in memories:
        _render_memory_card(mem)


def _page_ask(db_path: str) -> None:
    st.header("Ask")
    st.caption("Ask questions strictly grounded in stored memories and document excerpts.")

    if "qa_history" not in st.session_state:
        st.session_state["qa_history"] = []

    col_a, col_b = st.columns([3, 1])
    projects = ["All"] + _fetch_projects(db_path)
    selected_project = col_a.selectbox("Scope to project", projects, key="qa_project")
    if col_b.button("Clear conversation"):
        st.session_state["qa_history"] = []
        st.rerun()

    for msg in st.session_state["qa_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(f"Sources ({len(msg['sources'])})"):
                    for s in msg["sources"]:
                        st.markdown(
                            f"- `[{s['type']}: {s['id']}]` **{s['filename']}** "
                            f"(score `{s['score']:.3f}`, {s['project']} {s['date']}) — {s['snippet']}"
                        )

    if prompt := st.chat_input("Ask a question about past decisions, incidents, or policies"):
        st.session_state["qa_history"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        proj_arg = None if selected_project == "All" else selected_project
        result = qa.answer_question(
            prompt,
            history=st.session_state["qa_history"][:-1],
            db_path=db_path,
            project=proj_arg,
        )
        st.session_state["qa_history"].append(
            {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
        )
        with st.chat_message("assistant"):
            st.markdown(result["answer"])
            if result["sources"]:
                with st.expander(f"Sources ({len(result['sources'])})"):
                    for s in result["sources"]:
                        st.markdown(
                            f"- `[{s['type']}: {s['id']}]` **{s['filename']}** "
                            f"(score `{s['score']:.3f}`, {s['project']} {s['date']}) — {s['snippet']}"
                        )


def _page_timeline(db_path: str) -> None:
    st.header("Decision Timeline")
    st.caption("Chronological evolution of decisions, updates, issues, and solutions.")

    projects = ["All"] + _fetch_projects(db_path)
    c1, c2 = st.columns(2)
    project_f = c1.selectbox("Project", projects, key="tl_project")
    kind_f = c2.selectbox("Kind", ["All", "decision", "update", "issue", "solution", "event"], key="tl_kind")

    memories = _fetch_memories_with_docs(
        db_path, project=project_f, kind=kind_f, order_asc=True
    )
    with closing(db.get_conn(db_path)) as conn:
        all_links = [dict(r) for r in db.list_links(conn)]

    links_by_mem: dict[int, list[dict]] = {}
    for lnk in all_links:
        links_by_mem.setdefault(lnk["old_id"], []).append(
            {"dir": "incoming", "other": lnk["new_id"], "relation": lnk["relation"], "explanation": lnk["explanation"]}
        )
        links_by_mem.setdefault(lnk["new_id"], []).append(
            {"dir": "outgoing", "other": lnk["old_id"], "relation": lnk["relation"], "explanation": lnk["explanation"]}
        )

    if not memories:
        st.info("No memories recorded yet.")
        return

    for mem in memories:
        _render_memory_card(mem)
        rel_list = links_by_mem.get(mem["id"], [])
        if rel_list:
            for r in rel_list:
                arrow = "<-" if r["dir"] == "incoming" else "->"
                st.caption(f"Link {arrow} Memory #{r['other']} [{r['relation']}]: {r['explanation']}")


def _page_conflict_report(db_path: str) -> None:
    st.header("Conflict Report")
    st.caption("Contradictions and supersessions detected across the memory graph.")

    rel_filter = st.radio("Relation filter", ["All conflicts & supersessions", "contradicts", "supersedes"], horizontal=True)
    relations = ("contradicts", "supersedes") if rel_filter.startswith("All") else (rel_filter,)
    placeholders = ",".join("?" for _ in relations)

    sql = f"""
        SELECT
            l.id AS link_id, l.relation, l.explanation, l.created_at,
            m_old.id AS old_id, m_old.title AS old_title, m_old.summary AS old_summary,
            m_old.reason AS old_reason, m_old.project AS old_project, m_old.mem_date AS old_date,
            m_old.status AS old_status, m_old.source_quote AS old_quote, d_old.filename AS old_file,
            m_new.id AS new_id, m_new.title AS new_title, m_new.summary AS new_summary,
            m_new.reason AS new_reason, m_new.project AS new_project, m_new.mem_date AS new_date,
            m_new.status AS new_status, m_new.source_quote AS new_quote, d_new.filename AS new_file
        FROM links l
        JOIN memories m_old ON l.old_id = m_old.id
        JOIN documents d_old ON m_old.doc_id = d_old.id
        JOIN memories m_new ON l.new_id = m_new.id
        JOIN documents d_new ON m_new.doc_id = d_new.id
        WHERE l.relation IN ({placeholders})
        ORDER BY l.id DESC
    """
    with closing(db.get_conn(db_path)) as conn:
        rows = [dict(r) for r in conn.execute(sql, relations).fetchall()]

    if not rows:
        st.info("No contradictions or supersessions recorded yet.")
        return

    for row in rows:
        st.subheader(f"{row['relation'].upper()}: {row['old_title']} vs {row['new_title']}")
        st.write(row["explanation"])
        left, right = st.columns(2)
        with left:
            st.markdown(f"**Older (#{row['old_id']})** {_status_badge(row['old_status'])}", unsafe_allow_html=True)
            st.caption(f"Project {row['old_project']} · {row['old_date']} · {row['old_file']}")
            st.write(row["old_summary"])
            if row["old_quote"]:
                st.caption(f"\"{row['old_quote']}\"")
        with right:
            st.markdown(f"**Newer (#{row['new_id']})** {_status_badge(row['new_status'])}", unsafe_allow_html=True)
            st.caption(f"Project {row['new_project']} · {row['new_date']} · {row['new_file']}")
            st.write(row["new_summary"])
            if row["new_quote"]:
                st.caption(f"\"{row['new_quote']}\"")
        st.divider()


def _page_radar(db_path: str) -> None:
    st.header("Memory Radar")
    st.caption("Paste active work notes or design drafts to surface relevant historical decisions and warnings.")

    sample = (
        "Drafting coastal staging plan: we plan to rent the riverside lowland warehouse "
        "near Adyar and store 300 rice sacks in woven jute bags."
    )
    if st.button("Load sample scenario"):
        st.session_state["radar_input"] = sample

    current_text = st.text_area(
        "Current work context",
        key="radar_input",
        height=140,
        placeholder="Describe what you are designing, procuring, or deploying right now",
    )
    projects = ["All"] + _fetch_projects(db_path)
    proj = st.selectbox("Filter project", projects, key="radar_proj")

    if st.button("Scan Memory Radar", type="primary"):
        proj_arg = None if proj == "All" else proj
        hits = radar.scan_radar(current_text, project=proj_arg, db_path=db_path)
        if not hits:
            st.info("No strongly relevant historical memories surfaced above threshold.")
        for hit in hits:
            st.markdown(
                f"""
                <div class='precedent-card'>
                    <div style='display:flex;justify-content:space-between;align-items:center;'>
                        <strong>[memory: {hit['memory_id']}] {hit['title']}</strong>
                        {_status_badge(hit['status'])}
                    </div>
                    <div class='precedent-meta'>
                        Relevance {hit['relevance']:.2f} · Project {hit['project']} · {hit['mem_date']} · {hit['filename']}
                    </div>
                    <div><strong>Why relevant:</strong> {hit['why_relevant']}</div>
                    <div style='margin-top:6px;'><strong>Suggested action:</strong> {hit['suggested_action']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _page_live_meeting(db_path: str) -> None:
    st.header("Live Meeting")
    st.caption("Monitor meeting statements against institutional memory with zero-LLM small-talk gating.")

    c1, c2 = st.columns(2)
    if c1.button("Load conflict sample"):
        st.session_state["live_input"] = (
            "Good morning everyone, thanks for joining.\n"
            "Let us order 5kW diesel generators for all coastal medical tents this week.\n"
            "Also let us switch boat dispatch radios to VHF Channel 16A."
        )
    if c2.button("Load small-talk sample"):
        st.session_state["live_input"] = (
            "Good morning everyone, how was the commute?\n"
            "Let us schedule the Thursday coffee sync at 10am."
        )

    transcript = st.text_area(
        "Live meeting transcript",
        key="live_input",
        height=160,
        placeholder="Paste live transcript lines or speaker statements",
    )
    if st.button("Analyze transcript", type="primary"):
        alerts = live.analyze_live_transcript(transcript, db_path=db_path)
        if not alerts:
            st.success("No repeated decisions, conflicts, or forgotten knowledge detected.")
        for alert in alerts:
            st.warning(
                f"**{alert['type'].upper()}** — {alert['message']}\n\n"
                f"Statement: *\"{alert['statement']}\"*\n\n"
                f"Matched `[memory: {alert['memory_id']}]` **{alert['title']}** "
                f"({alert['project']}, {alert['mem_date']}, status: `{alert['status']}`, `{alert['filename']}`)\n\n"
                f"Why: {alert['why']} (confidence `{alert['confidence']:.2f}`)"
            )


def _page_evaluation(db_path: str) -> None:
    st.header("Evaluation")
    st.caption("Measure grounding fidelity, relation tracking, abstention gating, and retrieval utilization.")

    with closing(db.get_conn(db_path)) as conn:
        util = evaluate.evaluate_retrieval_utilization(conn)

    m1, m2, m3 = st.columns(3)
    m1.metric("Total retrievals logged", util["total_retrievals"])
    m2.metric("Unique memories retrieved", f"{util['unique_memories_retrieved']} / {util['total_memories']}")
    m3.metric("Utilization rate", f"{util['utilization_rate'] * 100:.1f}%")

    if util["by_via"]:
        st.write("Retrievals by feature:", util["by_via"])

    st.divider()
    gold_path = st.text_input("Gold dataset path", value=str(config.DATA_DIR / "gold.json"))
    use_live_llm = st.checkbox("Include live LLM Q&A and Live Meeting calls", value=False)
    if st.button("Run evaluation", type="primary"):
        report = evaluate.run_evaluation(gold_path=gold_path, db_path=db_path, live_llm=use_live_llm)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Extraction grounding", f"{report['extraction']['grounding_rate'] * 100:.1f}%")
        c2.metric("Relation accuracy", f"{report['relations']['accuracy'] * 100:.1f}%")
        c3.metric("Q&A retrieval recall", f"{report['qa']['retrieval_recall'] * 100:.1f}%")
        c4.metric("Live gating precision", f"{report['live_gating']['gating_precision'] * 100:.1f}%")
        with st.expander("Full JSON report", expanded=True):
            st.json(report)


def main() -> None:
    st.set_page_config(page_title="Precedent — Institutional Memory", layout="wide")
    _apply_styles()

    db_path = st.sidebar.text_input("SQLite DB path", value=config.DB_PATH)
    db.init_db(db_path)

    with closing(db.get_conn(db_path)) as conn:
        stats = db.get_stats(conn)

    st.sidebar.title("Precedent")
    st.sidebar.caption("Institutional memory & decision lifecycle")
    page = st.sidebar.radio("Navigate", PAGES)

    st.sidebar.divider()
    st.sidebar.subheader("Database status")
    st.sidebar.write(
        f"Documents: **{stats['documents']}**  \n"
        f"Chunks: **{stats['chunks']}**  \n"
        f"Memories: **{stats['memories']}**  \n"
        f"Links: **{stats['links']}**  \n"
        f"Retrievals: **{stats['retrievals']}**"
    )

    if page == "Memory Base":
        _page_memory_base(db_path)
    elif page == "Ask":
        _page_ask(db_path)
    elif page == "Decision Timeline":
        _page_timeline(db_path)
    elif page == "Conflict Report":
        _page_conflict_report(db_path)
    elif page == "Memory Radar":
        _page_radar(db_path)
    elif page == "Live Meeting":
        _page_live_meeting(db_path)
    elif page == "Evaluation":
        _page_evaluation(db_path)


if __name__ == "__main__":
    main()
