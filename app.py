"""Precedent — 7-page Streamlit UI for institutional memory, graph, voice & governance."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
import hashlib
import html
import io
from pathlib import Path
import re
import tempfile

import networkx as nx
import plotly.graph_objects as go
import speech_recognition as sr
import streamlit as st

from src import config, db, evaluate, ingest, live, qa, radar, retrieve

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

PROJECT_COLORS = {
    "A": "#2563eb",
    "B": "#059669",
    "C": "#d97706",
    "GENERAL": "#64748b",
}

EDGE_COLORS = {
    "contradicts": "#dc2626",
    "supersedes": "#ea580c",
    "supports": "#16a34a",
    "related": "#94a3b8",
}

ASK_DEMO_QUERIES = [
    ("Clinic Power Policy", "What is the current power backup decision for coastal field clinics?"),
    ("Volunteer Shift Rules", "What are the current volunteer shift limits and onboarding rules?"),
    ("Test Abstention (Out of Scope)", "What is the approved budget for helicopter evacuations?"),
]

LIVE_DEMO_PRESETS = [
    (
        "Test Conflict: Diesel Backup",
        "Let's deploy 5kW diesel generators for all coastal clinic cold-chain hubs.",
    ),
    (
        "Test Conflict: Radio Channel",
        "Tell Project A teams to coordinate on VHF Channel 4.",
    ),
    (
        "Test Small Talk (Silent)",
        "Good morning everyone, did everyone grab coffee before we start?",
    ),
]


def _safe_html(value: object) -> str:
    """Escape HTML special characters and keep multi-line text inside one HTML line."""
    escaped = html.escape(str(value or ""), quote=True)
    return escaped.replace("\r\n", "\n").replace("\n", "<br>")


def _status_badge(status: str) -> str:
    fg, bg = STATUS_STYLES.get(status, ("#374151", "#f3f4f6"))
    safe_status = _safe_html(status)
    return (
        f"<span style='display:inline-block;padding:2px 8px;border-radius:6px;"
        f"font-size:12px;font-weight:500;color:{fg};background:{bg};'>"
        f"{safe_status}</span>"
    )


def _score_badge(score: float, threshold: float = config.QA_MIN_SCORE) -> str:
    meets = score >= threshold
    fg, bg = ("#15803d", "#dcfce7") if meets else ("#4b5563", "#f3f4f6")
    tag = f"&ge; {threshold:.2f}" if meets else f"&lt; {threshold:.2f}"
    return (
        f"<span style='display:inline-block;padding:2px 8px;border-radius:6px;"
        f"font-size:12px;font-weight:500;font-variant-numeric:tabular-nums;"
        f"color:{fg};background:{bg};'>Score {score:.3f} ({tag})</span>"
    )


def _apply_styles() -> None:
    st.markdown(
        "<style>"
        ".precedent-card { border: 1px solid rgba(128, 128, 128, 0.22); border-radius: 12px; padding: 16px 20px; margin-bottom: 12px; background: rgba(255, 255, 255, 0.02); }"
        ".precedent-meta { font-size: 12px; opacity: 0.78; font-variant-numeric: tabular-nums; margin-bottom: 6px; }"
        ".precedent-quote { border-left: 3px solid rgba(128, 128, 128, 0.35); padding-left: 12px; margin-top: 8px; font-size: 13px; opacity: 0.88; }"
        ".precedent-doc-box { border: 1px solid rgba(128, 128, 128, 0.2); border-radius: 8px; padding: 12px 16px; font-size: 13px; line-height: 1.55; white-space: pre-wrap; }"
        "</style>",
        unsafe_allow_html=True,
    )


def _normalize_project_choice(choice: str) -> str | None:
    if not choice or choice == "All":
        return None
    if choice.startswith("Project "):
        return choice.replace("Project ", "", 1).strip()
    return choice.strip()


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
    sql = (
        f"SELECT m.*, d.filename, d.doc_type, d.doc_date, d.text AS doc_text "
        f"FROM memories m JOIN documents d ON m.doc_id = d.id {where} {order}"
    )
    with closing(db.get_conn(db_path)) as conn:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def _fetch_projects(db_path: str) -> list[str]:
    with closing(db.get_conn(db_path)) as conn:
        rows = conn.execute(
            "SELECT DISTINCT project FROM memories WHERE project != '' ORDER BY project ASC"
        ).fetchall()
    return [r["project"] for r in rows]


def _build_memory_card_html(mem: dict, score: float | None = None) -> str:
    badge = _status_badge(mem.get("status", "active"))
    score_html = f" {_score_badge(score)}" if score is not None else ""
    meta = (
        f"ID {mem['id']} · {mem['kind']} · Project {mem['project'] or 'GENERAL'} · "
        f"{mem['mem_date'] or 'undated'} · {mem.get('filename', '')}"
    )
    owner = f" · Owner: {mem['owner']}" if mem.get("owner") else ""
    parts = [
        "<div class='precedent-card'>",
        "<div style='display:flex;justify-content:space-between;align-items:center;gap:12px;'>",
        f"<strong style='font-size:16px;'>{_safe_html(mem['title'])}</strong>",
        f"<div>{score_html} {badge}</div>",
        "</div>",
        f"<div class='precedent-meta'>{_safe_html(meta + owner)}</div>",
        f"<div style='font-size:14px;line-height:1.5;'>{_safe_html(mem['summary'])}</div>",
    ]
    if mem.get("reason"):
        parts.append(
            f"<div style='margin-top:6px;font-size:13px;'><strong>Reason:</strong> {_safe_html(mem['reason'])}</div>"
        )
    if mem.get("source_quote"):
        parts.append(
            f"<div class='precedent-quote'>&ldquo;{_safe_html(mem['source_quote'])}&rdquo;</div>"
        )
    parts.append("</div>")
    return "".join(parts)


def _render_memory_card(mem: dict, score: float | None = None) -> None:
    st.markdown(_build_memory_card_html(mem, score=score), unsafe_allow_html=True)


def _build_radar_card_html(hit: dict) -> str:
    meta = f"Relevance {hit['relevance']:.2f} · Project {hit['project']} · {hit['mem_date']} · {hit['filename']}"
    return "".join(
        [
            "<div class='precedent-card'>",
            "<div style='display:flex;justify-content:space-between;align-items:center;'>",
            f"<strong>[memory: {hit['memory_id']}] {_safe_html(hit['title'])}</strong>",
            _status_badge(hit["status"]),
            "</div>",
            f"<div class='precedent-meta'>{_safe_html(meta)}</div>",
            f"<div><strong>Why relevant:</strong> {_safe_html(hit['why_relevant'])}</div>",
            f"<div style='margin-top:6px;'><strong>Suggested action:</strong> {_safe_html(hit['suggested_action'])}</div>",
            "</div>",
        ]
    )


def _load_original_document_text(mem: dict) -> str:
    """Read document from data/documents/<filename> if present, else fall back to DB doc_text."""
    filename = str(mem.get("filename") or "").strip()
    if filename:
        disk_path = config.DATA_DIR / "documents" / Path(filename).name
        if disk_path.exists():
            return disk_path.read_text(encoding="utf-8", errors="replace")
    return str(mem.get("doc_text") or "")


def _highlight_source_document(doc_text: str, source_quote: str) -> str:
    """Escape HTML and wrap verbatim source_quote inline inside <mark> tags."""
    if not doc_text:
        return "<div class='precedent-doc-box'><em>Document text unavailable.</em></div>"

    mark_open = (
        '<mark style="background-color:#fde047;color:#111;padding:2px 4px;border-radius:3px;">'
    )
    mark_close = "</mark>"

    quote = (source_quote or "").strip()
    if quote:
        idx = doc_text.find(quote)
        if idx != -1:
            before = html.escape(doc_text[:idx], quote=True)
            matched = html.escape(doc_text[idx : idx + len(quote)], quote=True)
            after = html.escape(doc_text[idx + len(quote) :], quote=True)
            highlighted = f"{before}{mark_open}{matched}{mark_close}{after}".replace("\n", "<br>")
            return f"<div class='precedent-doc-box'>{highlighted}</div>"

        # Fallback regex allowing whitespace / smart-quote variations
        tokens = [re.escape(w) for w in quote.split()]
        if tokens:
            pat = re.compile(r"\s+".join(tokens), re.IGNORECASE)
            m = pat.search(doc_text)
            if m:
                before = html.escape(doc_text[: m.start()], quote=True)
                matched = html.escape(doc_text[m.start() : m.end()], quote=True)
                after = html.escape(doc_text[m.end() :], quote=True)
                highlighted = f"{before}{mark_open}{matched}{mark_close}{after}".replace("\n", "<br>")
                return f"<div class='precedent-doc-box'>{highlighted}</div>"

    escaped = html.escape(doc_text, quote=True).replace("\n", "<br>")
    return f"<div class='precedent-doc-box'>{escaped}</div>"


def _search_memories_local(
    query: str,
    project: str | None = None,
    status: str | None = None,
    keyword: str | None = None,
    db_path: str | None = None,
    top_k: int = 20,
) -> list[dict]:
    """Run local semantic + keyword memory search without calling the LLM."""
    q = (query or "").strip()
    kw = (keyword or "").strip().lower()

    if q:
        hits = retrieve.search_memories(
            q,
            project=project,
            status=status,
            top_k=max(top_k, 50),
            via=None,
            db_path=db_path,
        )
    else:
        rows = _fetch_memories_with_docs(db_path or config.DB_PATH, project=project, status=status)
        hits = [{**r, "score": 1.0 if kw else 0.0} for r in rows]

    if kw:
        hits = [
            h
            for h in hits
            if kw in f"{h['title']} {h['summary']} {h.get('source_quote', '')}".lower()
        ]
    hits.sort(key=lambda h: (h.get("score", 0.0), h["id"]), reverse=True)
    return hits[:top_k]


def _transcribe_audio_bytes(wav_bytes: bytes) -> tuple[str | None, str | None]:
    """Transcribe recorded WAV audio bytes using SpeechRecognition."""
    if not wav_bytes:
        return None, "Recorded audio was empty."
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
            audio_data = recognizer.record(source)
        text = recognizer.recognize_google(audio_data)
        cleaned = str(text).strip()
        if not cleaned:
            return None, "No speech detected in the recording."
        return cleaned, None
    except sr.UnknownValueError:
        return None, "Audio was unclear — please try again or type the statement below."
    except sr.RequestError as exc:
        return None, f"Speech recognition service unavailable or offline ({exc}). Please type the statement below."
    except Exception as exc:
        return None, f"Could not transcribe audio ({exc}). Please type the statement below."


def _build_knowledge_graph_figure(
    memories: list[dict],
    links: list[dict],
    show_related: bool = False,
) -> go.Figure:
    """Build an interactive Plotly + NetworkX figure of memories and lifecycle links."""
    visible_links = [
        lnk for lnk in links if show_related or lnk.get("relation") != "related"
    ]

    graph = nx.DiGraph()
    mem_by_id = {m["id"]: m for m in memories}
    for m in memories:
        graph.add_node(m["id"])

    valid_links: list[dict] = []
    for lnk in visible_links:
        if lnk["old_id"] in mem_by_id and lnk["new_id"] in mem_by_id:
            graph.add_edge(lnk["old_id"], lnk["new_id"], relation=lnk["relation"])
            valid_links.append(lnk)

    if len(graph.nodes) == 0:
        fig = go.Figure()
        fig.update_layout(height=360, title="Knowledge Graph (no memories)")
        return fig

    if len(graph.nodes) == 1:
        only_id = next(iter(graph.nodes))
        pos = {only_id: (0.0, 0.0)}
    else:
        pos = nx.spring_layout(graph, seed=42, k=1.2)

    traces: list[go.Scatter] = []
    for rel_type in ("contradicts", "supersedes", "supports", "related"):
        rel_edges = [e for e in valid_links if e["relation"] == rel_type]
        if not rel_edges:
            continue
        edge_x: list[float | None] = []
        edge_y: list[float | None] = []
        for e in rel_edges:
            x0, y0 = pos[e["old_id"]]
            x1, y1 = pos[e["new_id"]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        traces.append(
            go.Scatter(
                x=edge_x,
                y=edge_y,
                mode="lines",
                line={"width": 2 if rel_type != "related" else 1, "color": EDGE_COLORS.get(rel_type, "#94a3b8")},
                name=f"Edge: {rel_type}",
                hoverinfo="none",
            )
        )

    projects_present = sorted({(m.get("project") or "GENERAL") for m in memories})
    for proj in projects_present:
        proj_mems = [m for m in memories if (m.get("project") or "GENERAL") == proj]
        node_x = [pos[m["id"]][0] for m in proj_mems]
        node_y = [pos[m["id"]][1] for m in proj_mems]
        sizes = [14 + 5 * graph.degree(m["id"]) for m in proj_mems]
        hover_texts = [
            (
                f"ID: {m['id']}<br>"
                f"Title: {html.escape(str(m['title']))}<br>"
                f"Project: {html.escape(proj)}<br>"
                f"Status: {html.escape(str(m.get('status', 'active')))}<br>"
                f"Owner: {html.escape(str(m.get('owner') or 'unassigned'))}<br>"
                f"Date: {html.escape(str(m.get('mem_date') or 'undated'))}"
            )
            for m in proj_mems
        ]
        traces.append(
            go.Scatter(
                x=node_x,
                y=node_y,
                mode="markers+text",
                text=[f"#{m['id']}" for m in proj_mems],
                textposition="top center",
                textfont={"size": 10},
                hovertext=hover_texts,
                hoverinfo="text",
                name=f"Project {proj}",
                marker={
                    "size": sizes,
                    "color": PROJECT_COLORS.get(proj, "#6366f1"),
                    "line": {"width": 1.5, "color": "#ffffff"},
                },
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title="Institutional Memory Knowledge Graph",
        height=440,
        margin={"l": 16, "r": 16, "t": 44, "b": 16},
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False},
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.15},
    )
    return fig


def _apply_conflict_governance(
    db_path: str,
    action: str,
    old_id: int,
    new_id: int,
) -> None:
    """Apply governance status update directly in SQLite."""
    with closing(db.get_conn(db_path)) as conn:
        if action == "supersede_older":
            conn.execute("UPDATE memories SET status = ? WHERE id = ?", ("superseded", old_id))
        elif action == "contradict_newer":
            conn.execute("UPDATE memories SET status = ? WHERE id = ?", ("contradicted", new_id))
        elif action == "reset_both":
            conn.execute("UPDATE memories SET status = ? WHERE id = ?", ("active", old_id))
            conn.execute("UPDATE memories SET status = ? WHERE id = ?", ("active", new_id))
        else:
            raise ValueError(f"Unknown governance action: {action}")
        conn.commit()


def _build_situation_briefing_md(db_path: str) -> str:
    """Generate a Markdown situation briefing from SQLite active, superseded, and conflict records."""
    with closing(db.get_conn(db_path)) as conn:
        stats = db.get_stats(conn)
        active_mems = [
            dict(r)
            for r in conn.execute(
                """
                SELECT m.*, d.filename FROM memories m
                JOIN documents d ON m.doc_id = d.id
                WHERE m.status = 'active'
                ORDER BY m.project ASC, m.mem_date DESC, m.id DESC
                """
            ).fetchall()
        ]
        superseded_mems = [
            dict(r)
            for r in conn.execute(
                """
                SELECT m.*, d.filename FROM memories m
                JOIN documents d ON m.doc_id = d.id
                WHERE m.status = 'superseded'
                ORDER BY m.project ASC, m.mem_date DESC, m.id DESC
                """
            ).fetchall()
        ]
        conflict_links = [
            dict(r)
            for r in conn.execute(
                """
                SELECT
                    l.explanation,
                    m_old.id AS old_id, m_old.title AS old_title, m_old.project AS old_project,
                    m_old.mem_date AS old_date, m_old.status AS old_status,
                    m_new.id AS new_id, m_new.title AS new_title, m_new.project AS new_project,
                    m_new.mem_date AS new_date, m_new.status AS new_status
                FROM links l
                JOIN memories m_old ON l.old_id = m_old.id
                JOIN memories m_new ON l.new_id = m_new.id
                WHERE l.relation = 'contradicts'
                ORDER BY l.id DESC
                """
            ).fetchall()
        ]

    lines = [
        "# Precedent — Situation Briefing",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Database Overview",
        f"- Documents: {stats['documents']}",
        f"- Memories: {stats['memories']} (Active: {len(active_mems)}, Superseded: {len(superseded_mems)})",
        f"- Links: {stats['links']} (Contradictions: {len(conflict_links)})",
        f"- Logged Retrievals: {stats['retrievals']}",
        "",
        "## Active Decisions & Institutional Memory",
    ]
    if active_mems:
        for m in active_mems:
            lines.append(
                f"- **[memory: {m['id']}] {m['title']}** "
                f"(`{m['kind']}`, Project {m['project'] or 'GENERAL'}, {m['mem_date'] or 'undated'}, `{m['filename']}`): "
                f"{m['summary']}"
            )
    else:
        lines.append("- None recorded.")

    lines.extend(["", "## Superseded Rules"])
    if superseded_mems:
        for m in superseded_mems:
            lines.append(
                f"- **[memory: {m['id']}] {m['title']}** "
                f"(Project {m['project'] or 'GENERAL'}, {m['mem_date'] or 'undated'}, `{m['filename']}`): "
                f"{m['summary']}"
            )
    else:
        lines.append("- None recorded.")

    lines.extend(["", "## Unresolved Conflicts"])
    if conflict_links:
        for c in conflict_links:
            lines.append(
                f"- **#{c['old_id']} ({c['old_title']}, Project {c['old_project']}, {c['old_status']})** "
                f"vs **#{c['new_id']} ({c['new_title']}, Project {c['new_project']}, {c['new_status']})**: "
                f"{c['explanation']}"
            )
    else:
        lines.append("- None recorded.")

    return "\n".join(lines) + "\n"


def _page_memory_base(db_path: str) -> None:
    st.header("Memory Base")
    st.caption("Ingest documents, inspect verbatim quotes, and highlight original sources.")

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
    kind_f = c2.selectbox("Kind", ["All", "decision", "issue", "solution", "event", "update", "fact", "incident"])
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
        with st.expander("Inspect Original Document"):
            raw_doc = _load_original_document_text(mem)
            st.caption(f"Source file: `{mem.get('filename', '')}`")
            st.markdown(
                _highlight_source_document(raw_doc, mem.get("source_quote", "")),
                unsafe_allow_html=True,
            )


def _page_ask(db_path: str) -> None:
    st.header("Ask")
    st.caption("Ask grounded questions with citations or run instant local memory search.")

    if "qa_history" not in st.session_state:
        st.session_state["qa_history"] = []
    if "ask_query_input" not in st.session_state:
        st.session_state["ask_query_input"] = ""

    f1, f2, f3 = st.columns(3)
    project_choice = f1.selectbox(
        "Project",
        ["All", "Project A", "Project B", "Project C"],
        key="ask_project_filter",
    )
    status_choice = f2.selectbox(
        "Status",
        ["All", "active", "superseded", "contradicted"],
        key="ask_status_filter",
    )
    keyword_filter = f3.text_input(
        "Keyword filter (optional)",
        placeholder="Substring in title, summary, or quote",
        key="ask_keyword_filter",
    )

    st.caption("Quick queries")
    q_cols = st.columns(3)
    for col, (label, demo_query) in zip(q_cols, ASK_DEMO_QUERIES):
        if col.button(label, use_container_width=True):
            st.session_state["ask_query_input"] = demo_query

    query_text = st.text_input(
        "Question or search query",
        key="ask_query_input",
        placeholder="Ask about past decisions, conflicts, or operational lessons",
    )

    b1, b2, b3 = st.columns([2, 2, 1])
    ask_clicked = b1.button("Ask AI (Cited Answer)", type="primary", use_container_width=True)
    search_clicked = b2.button("Search Memories Only", use_container_width=True)
    if b3.button("Clear", use_container_width=True):
        st.session_state["qa_history"] = []
        st.session_state.pop("ask_search_hits", None)
        st.rerun()

    proj_val = _normalize_project_choice(project_choice)
    status_val = None if status_choice == "All" else status_choice
    kw_val = keyword_filter.strip() or None

    if ask_clicked and query_text.strip():
        st.session_state.pop("ask_search_hits", None)
        result = qa.answer_question(
            query_text.strip(),
            history=st.session_state["qa_history"],
            db_path=db_path,
            project=proj_val,
            status=status_val,
            keyword=kw_val,
        )
        st.session_state["qa_history"].append({"role": "user", "content": query_text.strip()})
        st.session_state["qa_history"].append(
            {"role": "assistant", "content": result["answer"], "sources": result["sources"]}
        )

    if search_clicked:
        st.session_state["ask_search_hits"] = _search_memories_local(
            query_text,
            project=proj_val,
            status=status_val,
            keyword=kw_val,
            db_path=db_path,
        )

    if "ask_search_hits" in st.session_state:
        hits = st.session_state["ask_search_hits"]
        st.subheader(f"Local Memory Search ({len(hits)} matches)")
        if not hits:
            st.info("No memories matched the current search and filters.")
        for hit in hits:
            _render_memory_card(hit, score=hit.get("score"))

    for msg in st.session_state["qa_history"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg["content"] == qa.UNKNOWN_ANSWER:
                st.warning(
                    f"Abstained (no evidence met the {config.QA_MIN_SCORE:.2f} similarity threshold): "
                    f"{msg['content']}"
                )
            else:
                st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("Inspect Retrieved Evidence", expanded=False):
                    for s in msg["sources"]:
                        st.markdown(
                            f"- `[{s['type']}: {s['id']}]` **{s['filename']}** "
                            f"(score `{s['score']:.3f}`, status `{s.get('status') or 'chunk'}`, "
                            f"Project {s['project']} {s['date']}) — {s['snippet']}"
                        )
                        if s.get("source_quote"):
                            st.caption(f'Verbatim quote: "{s["source_quote"]}"')


def _page_timeline(db_path: str) -> None:
    st.header("Decision Timeline")
    st.caption("Interactive memory graph and chronological lifecycle evolution.")

    show_related = st.checkbox("Show background [related] links", value=False)

    all_memories = _fetch_memories_with_docs(db_path, order_asc=True)
    with closing(db.get_conn(db_path)) as conn:
        all_links = [dict(r) for r in db.list_links(conn)]

    if all_memories:
        fig = _build_knowledge_graph_figure(all_memories, all_links, show_related=show_related)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No memories recorded yet.")
        return

    st.divider()
    projects = ["All"] + _fetch_projects(db_path)
    c1, c2 = st.columns(2)
    project_f = c1.selectbox("Project", projects, key="tl_project")
    kind_f = c2.selectbox(
        "Kind",
        ["All", "decision", "update", "issue", "solution", "event", "fact", "incident"],
        key="tl_kind",
    )

    memories = _fetch_memories_with_docs(
        db_path, project=project_f, kind=kind_f, order_asc=True
    )

    links_by_mem: dict[int, list[dict]] = {}
    for lnk in all_links:
        if not show_related and lnk["relation"] == "related":
            continue
        links_by_mem.setdefault(lnk["old_id"], []).append(
            {"dir": "incoming", "other": lnk["new_id"], "relation": lnk["relation"], "explanation": lnk["explanation"]}
        )
        links_by_mem.setdefault(lnk["new_id"], []).append(
            {"dir": "outgoing", "other": lnk["old_id"], "relation": lnk["relation"], "explanation": lnk["explanation"]}
        )

    for mem in memories:
        _render_memory_card(mem)
        rel_list = links_by_mem.get(mem["id"], [])
        for r in rel_list:
            arrow = "<-" if r["dir"] == "incoming" else "->"
            st.caption(f"Link {arrow} Memory #{r['other']} [{r['relation']}]: {r['explanation']}")


def _page_conflict_report(db_path: str) -> None:
    st.header("Conflict Report")
    st.caption("Inspect contradictions and supersessions and apply governance decisions.")

    rel_filter = st.radio(
        "Relation filter",
        ["All conflicts & supersessions", "contradicts", "supersedes"],
        horizontal=True,
    )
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
                st.caption(f'"{row["old_quote"]}"')
        with right:
            st.markdown(f"**Newer (#{row['new_id']})** {_status_badge(row['new_status'])}", unsafe_allow_html=True)
            st.caption(f"Project {row['new_project']} · {row['new_date']} · {row['new_file']}")
            st.write(row["new_summary"])
            if row["new_quote"]:
                st.caption(f'"{row["new_quote"]}"')

        g1, g2, g3 = st.columns(3)
        if g1.button("Supersede Older", key=f"gov_sup_{row['link_id']}"):
            _apply_conflict_governance(db_path, "supersede_older", row["old_id"], row["new_id"])
            st.rerun()
        if g2.button("Mark Newer Contradicted", key=f"gov_con_{row['link_id']}"):
            _apply_conflict_governance(db_path, "contradict_newer", row["old_id"], row["new_id"])
            st.rerun()
        if g3.button("Reset Both to Active", key=f"gov_rst_{row['link_id']}"):
            _apply_conflict_governance(db_path, "reset_both", row["old_id"], row["new_id"])
            st.rerun()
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
            st.markdown(_build_radar_card_html(hit), unsafe_allow_html=True)


def _record_live_utterance(
    utterance: str,
    source_label: str,
    db_path: str,
) -> None:
    """Analyze utterance against live meeting gate and append entry to session feed."""
    cleaned = utterance.strip()
    if not cleaned:
        return
    alerts = live.analyze_live_transcript(cleaned, db_path=db_path)
    feed = st.session_state.setdefault("live_feed", [])
    feed.insert(
        0,
        {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "source": source_label,
            "utterance": cleaned,
            "alerts": alerts,
        },
    )


def _page_live_meeting(db_path: str) -> None:
    st.header("Live Meeting")
    st.caption("Voice or text meeting feed with similarity-gated conflict and precedent detection.")

    if "live_feed" not in st.session_state:
        st.session_state["live_feed"] = []

    st.caption("Quick demo presets")
    p_cols = st.columns(3)
    for col, (label, preset_text) in zip(p_cols, LIVE_DEMO_PRESETS):
        if col.button(label, use_container_width=True):
            st.session_state["live_input"] = preset_text
            _record_live_utterance(preset_text, "preset", db_path)

    audio_col, text_col = st.columns([1, 2])
    with audio_col:
        audio_input = st.audio_input("Record live meeting statement")
        if audio_input is not None:
            wav_bytes = audio_input.getvalue()
            audio_hash = hashlib.sha256(wav_bytes).hexdigest()
            if st.session_state.get("last_audio_hash") != audio_hash:
                st.session_state["last_audio_hash"] = audio_hash
                transcript_text, err_msg = _transcribe_audio_bytes(wav_bytes)
                if err_msg:
                    st.warning(err_msg)
                elif transcript_text:
                    st.info(f"Transcribed: {transcript_text}")
                    st.session_state["live_input"] = transcript_text
                    _record_live_utterance(transcript_text, "voice", db_path)

    with text_col:
        transcript = st.text_area(
            "Live meeting statement or transcript",
            key="live_input",
            height=130,
            placeholder="Speak into the mic or type/paste live meeting statements",
        )
        c_run, c_clear = st.columns([3, 1])
        if c_run.button("Analyze statement", type="primary", use_container_width=True):
            _record_live_utterance(transcript, "typed", db_path)
        if c_clear.button("Clear feed", use_container_width=True):
            st.session_state["live_feed"] = []
            st.session_state.pop("last_audio_hash", None)
            st.rerun()

    st.divider()
    st.subheader("Live Meeting Feed")
    feed = st.session_state.get("live_feed", [])
    if not feed:
        st.info("No utterances analyzed yet. Record audio, click a preset, or type a statement above.")
        return

    with closing(db.get_conn(db_path)) as conn:
        quote_by_id = {
            r["id"]: r["source_quote"]
            for r in conn.execute("SELECT id, source_quote FROM memories").fetchall()
        }

    for entry in feed:
        st.markdown(f"**[{entry['timestamp']}] ({entry['source']})** {entry['utterance']}")
        alerts = entry["alerts"]
        if not alerts:
            st.success("No precedent conflict")
            continue

        for alert in alerts:
            cited_quote = quote_by_id.get(alert["memory_id"], "")
            quote_line = f'\n\nCited quote: *"{cited_quote}"*' if cited_quote else ""
            body = (
                f"**{alert['type'].upper()}** — {alert['message']}\n\n"
                f"Statement: *\"{alert['statement']}\"*\n\n"
                f"Matched `[memory: {alert['memory_id']}]` **{alert['title']}** "
                f"({alert['project']}, {alert['mem_date']}, status: `{alert['status']}`, `{alert['filename']}`)\n\n"
                f"Why: {alert['why']} (confidence `{alert['confidence']:.2f}`)"
                f"{quote_line}"
            )
            if alert["type"] == "conflict":
                st.error(body)
            else:
                st.warning(body)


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
    st.sidebar.download_button(
        "Download Situation Briefing (.md)",
        data=_build_situation_briefing_md(db_path),
        file_name="situation_briefing.md",
        mime="text/markdown",
        use_container_width=True,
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
