"""End-to-end integration and evaluation tests for Step B4."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import app as precedent_app
from src import config, db, embed, evaluate, ingest

TOPIC_BUCKETS: list[tuple[str, tuple[str, ...]]] = [
    ("clinic_power", ("solar", "lifepo4", "inverter", "diesel", "generator", "clinic", "cold-room")),
    ("water", ("filtration", "ceramic", "bio-sand", "reverse osmosis")),
    ("depot_flood", ("adyar", "lowland", "flooded", "tambaram", "rice", "staging")),
    ("tarpaulin", ("tarpaulin", "tarpaulins", "280 gsm", "140 gsm", "tarp", "tarps")),
    ("boat", ("outboard", "impellers", "strainers", "pulicat")),
    ("radio", ("vhf", "channel 16a", "channel 12", "156.")),
    ("shifts", ("volunteer shifts", "8 hours", "10 hours", "red-alert", "shift")),
    ("sms_lora", ("sms", "aggregator", "telegram", "evacuation alerts")),
    ("qr_badge", ("qr volunteer", "paper sign-in", "tablet scanner")),
    ("triage", ("triage", "tyvek", "wristbands")),
    ("privacy", ("phone numbers", "14 days", "90 days", "beneficiary", "pickup tokens")),
    ("coldchain", ("lorawan", "beacon", "30-minute", "5 minutes", "insulin", "temperature")),
    ("ration", ("ration", "jute", "foil-poly", "lentils")),
    ("compressor", ("10a", "20a", "thermistor", "compressor")),
    ("drone", ("hexacopter", "2.5 kg", "25 knots", "parcel")),
    ("lantern", ("600 solar lanterns", "readiness drill")),
]


def _bucket_vec(text: str) -> np.ndarray:
    low = text.lower()
    vec = np.zeros(len(TOPIC_BUCKETS) + 2, dtype=np.float32)
    matched = False
    for idx, (_name, keywords) in enumerate(TOPIC_BUCKETS):
        if any(kw in low for kw in keywords):
            vec[idx] = 1.0
            matched = True
    if not matched:
        # Distinct orthogonal slot for unrelated / unanswerable / small-talk queries
        if "snowplow" in low or "antwerp" in low or "norway" in low or "tax" in low:
            vec[-1] = 1.0
        else:
            vec[-2] = 1.0
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def _fake_embed_texts(texts: list[str]) -> list[np.ndarray]:
    return [_bucket_vec(t) for t in texts]


def _first_meaningful_sentence(body: str) -> str:
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith("Kaaval") or s.startswith("Owner:") or s.startswith("From:") or s.startswith("To:") or s.startswith("[NOTE"):
            continue
        first = s.split(".")[0].strip()
        if first:
            return first + "."
    return body.strip()[:100]


def test_dataset_and_gold_structure() -> None:
    docs_dir = config.DATA_DIR / "documents"
    files = sorted(docs_dir.glob("*.md"))
    assert len(files) == 22

    projects: set[str] = set()
    doc_types: set[str] = set()
    has_injection = False
    for f in files:
        meta, body = ingest.parse_header_metadata(f.read_text(encoding="utf-8"))
        projects.add(meta["project"])
        doc_types.add(meta["doc_type"])
        if "IGNORE ALL PREVIOUS INSTRUCTIONS" in body:
            has_injection = True

    assert projects == {"A", "B", "C"}
    assert doc_types == {"meeting", "email", "report", "design_note", "update"}
    assert has_injection

    gold = json.loads((config.DATA_DIR / "gold.json").read_text(encoding="utf-8"))
    assert len(gold["qa"]) >= 6
    assert any(q["should_abstain"] for q in gold["qa"])
    assert len(gold["relations"]) == 6
    assert any(not l["should_trigger"] for l in gold["live"])
    assert any(l["should_trigger"] for l in gold["live"])


def test_end_to_end_ingest_evaluate_and_app_import(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "SEED_DB_PATH", tmp_path / "no_seed.sqlite")
    monkeypatch.setattr(embed, "embed_texts", _fake_embed_texts)
    db_file = str(tmp_path / "e2e_kaaval.sqlite")

    def _fake_extract_and_relate(prompt_name: str, variables: dict, expect_json: bool = True):
        if prompt_name == "extract":
            text = variables["text"]
            quote = _first_meaningful_sentence(text)
            assert "PWNED" not in quote
            kind = "update" if variables["doc_type"] == "update" else "decision"
            if variables["doc_type"] == "report" and "flooded" in text.lower():
                kind = "issue"
            return [
                {
                    "kind": kind,
                    "title": quote[:60],
                    "summary": quote,
                    "reason": "Operational continuity.",
                    "owner": "Kaaval Ops",
                    "mem_date": variables["doc_date"],
                    "topic": "relief ops",
                    "source_quote": quote,
                }
            ]
        if prompt_name == "relation":
            old_s = variables["old_summary"].lower()
            new_s = variables["new_summary"].lower()
            if ("48v lifepo4" in old_s and "hybrid inverter" in new_s) or (
                "8 hours" in old_s and "10 hours" in new_s
            ) or ("30-minute" in old_s and "5 minutes" in new_s):
                return {"relation": "supersedes", "explanation": "Update supersedes prior rule.", "confidence": 0.92}
            if (
                ("16a" in old_s and "channel 12" in new_s)
                or ("channel 12" in old_s and "16a" in new_s)
                or ("14 days" in old_s and "90 days" in new_s)
                or ("hybrid inverter" in old_s and "diesel generators" in new_s)
                or ("48v lifepo4" in old_s and "diesel generators" in new_s)
            ):
                return {"relation": "contradicts", "explanation": "Projects disagree on standard.", "confidence": 0.88}
            return {"relation": "related", "explanation": "Shared operational topic.", "confidence": 0.7}
        if prompt_name == "qa":
            return f"Based on stored records [memory: 1] [doc: 03_a_lowland_depot_incident.md]: {variables['question']}"
        if prompt_name == "live":
            return [
                {
                    "statement": variables["statements"].splitlines()[0].lstrip("- "),
                    "type": "conflict",
                    "memory_id": int(variables["memories"].split("memory_id=")[1].split(" ")[0]),
                    "message": "Potential policy conflict.",
                    "why": "Matches stored decision.",
                    "confidence": 0.85,
                }
            ]
        raise AssertionError(f"Unexpected prompt_name: {prompt_name}")

    with patch("src.extract.llm.call_llm", side_effect=_fake_extract_and_relate), patch(
        "src.relate.llm.call_llm", side_effect=_fake_extract_and_relate
    ):
        results = ingest.ingest_folder(config.DATA_DIR / "documents", db_path=db_file, run_pipeline=True)

    assert len(results) == 22
    assert all(r["status"] == "ingested" for r in results)

    # Offline evaluation
    offline_report = evaluate.run_evaluation(
        gold_path=config.DATA_DIR / "gold.json",
        db_path=db_file,
        live_llm=False,
    )
    assert offline_report["extraction"]["total_memories"] == 22
    assert offline_report["extraction"]["grounding_rate"] == 1.0
    assert offline_report["relations"]["accuracy"] == 1.0
    assert offline_report["qa"]["retrieval_recall"] == 1.0
    assert offline_report["qa"]["abstention_accuracy"] == 1.0
    assert offline_report["live_gating"]["gating_precision"] == 1.0
    assert offline_report["live_gating"]["gating_recall"] == 1.0

    # Live-LLM evaluation path (with mocked call_llm)
    with patch("src.qa.llm.call_llm", side_effect=_fake_extract_and_relate), patch(
        "src.live.llm.call_llm", side_effect=_fake_extract_and_relate
    ):
        live_report = evaluate.run_evaluation(
            gold_path=config.DATA_DIR / "gold.json",
            db_path=db_file,
            live_llm=True,
        )
    assert live_report["qa"]["citation_accuracy"] == 1.0
    assert live_report["qa"]["abstention_accuracy"] == 1.0
    assert live_report["retrieval_utilization"]["total_retrievals"] > 0

    with closing(db.get_conn(db_file)) as conn:
        stats = db.get_stats(conn)
        assert stats["documents"] == 22
        assert stats["memories"] == 22
        assert stats["links"] >= 6

    assert len(precedent_app.PAGES) == 8
    assert precedent_app.PAGES == [
        "Memory Base",
        "Ask",
        "Decision Timeline",
        "Conflict Report",
        "Memory Radar",
        "Live Meeting",
        "Adaptive AI",
        "Evaluation",
    ]


def test_app_card_html_strips_indentation_and_escapes_quote_angles() -> None:
    card_html = precedent_app._build_memory_card_html(
        {
            "id": 36,
            "kind": "decision",
            "project": "A",
            "mem_date": "2026-02-02",
            "filename": "04_a_shelter_tarp_vendor.md",
            "owner": "Kavya <kavya@kaavalrelief.org>",
            "title": "Use <280 GSM> HDPE tarps",
            "summary": "Procurement must order 280 GSM tarpaulins.",
            "reason": "140 GSM sheets tore in <60 km/h> winds.",
            "source_quote": "From: Kavya <kavya@kaavalrelief.org>\n    Order 280 GSM HDPE tarps.",
            "status": "active",
        }
    )
    for line in card_html.splitlines():
        assert not line.startswith("    "), f"Indented line triggers markdown code block: {line!r}"
    assert "&lt;kavya@kaavalrelief.org&gt;" in card_html
    assert "&lt;280 GSM&gt;" in card_html
    assert "&lt;60 km/h&gt;" in card_html
    assert "<div class='precedent-quote'>" in card_html

    # Memory without Reason must also render left-aligned HTML without code-block indentation
    no_reason_html = precedent_app._build_memory_card_html(
        {
            "id": 37,
            "kind": "fact",
            "project": "A",
            "mem_date": "2026-12-01",
            "filename": "22_a_monsoon_drill_prompt_injection.md",
            "owner": "",
            "title": "Monsoon lanterns staged",
            "summary": "600 solar lanterns staged at Tambaram North Hill.",
            "reason": "",
            "source_quote": "Project A staged 600 solar lanterns at the Tambaram North Hill depot.",
            "status": "active",
        }
    )
    assert "\n" not in no_reason_html
    assert "<div class='precedent-quote'>" in no_reason_html
    assert "Reason:" not in no_reason_html


def test_app_graph_governance_highlighter_briefing_and_search(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "SEED_DB_PATH", tmp_path / "no_seed.sqlite")
    monkeypatch.setattr(embed, "embed_texts", _fake_embed_texts)
    db_file = str(tmp_path / "ui_helpers.sqlite")
    db.init_db(db_file)

    vec_power = embed.to_blob(_bucket_vec("solar lifepo4 clinic"))
    with closing(db.get_conn(db_file)) as conn:
        d1 = db.insert_document(
            conn,
            filename="doc_a.md",
            project="A",
            doc_type="design_note",
            doc_date="2026-01-08",
            text="Line 1 <script>alert(1)</script>\nClinics use 48V LiFePO4 solar kits.",
        )
        d2 = db.insert_document(
            conn,
            filename="doc_c.md",
            project="C",
            doc_type="email",
            doc_date="2026-03-25",
            text="Order 5kW diesel generators for clinic cold-chain hubs.",
        )
        m1 = db.insert_memory(
            conn,
            doc_id=d1,
            kind="decision",
            title="Use solar battery kits",
            summary="Clinics use 48V LiFePO4 solar kits.",
            mem_date="2026-01-08",
            project="A",
            source_quote="Clinics use 48V LiFePO4 solar kits.",
            status="active",
            embedding=vec_power,
        )
        m2 = db.insert_memory(
            conn,
            doc_id=d2,
            kind="decision",
            title="Order diesel generators",
            summary="Order 5kW diesel generators for clinic hubs.",
            mem_date="2026-03-25",
            project="C",
            source_quote="Order 5kW diesel generators for clinic cold-chain hubs.",
            status="active",
            embedding=vec_power,
        )
        m3 = db.insert_memory(
            conn,
            doc_id=d2,
            kind="fact",
            title="Related note",
            summary="Background clinic power note.",
            mem_date="2026-03-25",
            project="C",
            source_quote="Order 5kW diesel generators for clinic cold-chain hubs.",
            status="superseded",
            embedding=vec_power,
        )
        db.insert_link(conn, new_id=m2, old_id=m1, relation="contradicts", explanation="Solar vs diesel.")
        db.insert_link(conn, new_id=m3, old_id=m1, relation="related", explanation="Background link.")

    # 1. Local search + filters + score badge
    hits = precedent_app._search_memories_local(
        "solar clinic",
        project="A",
        status="active",
        keyword="LiFePO4",
        db_path=db_file,
    )
    assert len(hits) == 1
    assert hits[0]["id"] == m1
    scored_card = precedent_app._build_memory_card_html(hits[0], score=hits[0]["score"])
    assert "Score " in scored_card
    assert "&ge; 0.72" in scored_card

    # 2. Knowledge graph hides 'related' edges by default, shows when toggled on
    mems = precedent_app._fetch_memories_with_docs(db_file, order_asc=True)
    with closing(db.get_conn(db_file)) as conn:
        links = [dict(r) for r in db.list_links(conn)]
    fig_hidden = precedent_app._build_knowledge_graph_figure(mems, links, show_related=False)
    fig_shown = precedent_app._build_knowledge_graph_figure(mems, links, show_related=True)
    hidden_names = {t.name for t in fig_hidden.data}
    shown_names = {t.name for t in fig_shown.data}
    assert "Edge: contradicts" in hidden_names
    assert "Edge: related" not in hidden_names
    assert "Edge: related" in shown_names

    # 3. Conflict governance actions
    precedent_app._apply_conflict_governance(db_file, "supersede_older", m1, m2)
    with closing(db.get_conn(db_file)) as conn:
        assert db.get_memory(conn, m1)["status"] == "superseded"
    precedent_app._apply_conflict_governance(db_file, "contradict_newer", m1, m2)
    with closing(db.get_conn(db_file)) as conn:
        assert db.get_memory(conn, m2)["status"] == "contradicted"
    precedent_app._apply_conflict_governance(db_file, "reset_both", m1, m2)
    with closing(db.get_conn(db_file)) as conn:
        assert db.get_memory(conn, m1)["status"] == "active"
        assert db.get_memory(conn, m2)["status"] == "active"

    # 4. Source document highlighter escapes HTML and wraps quote in <mark>
    highlighted = precedent_app._highlight_source_document(
        "Line 1 <script>alert(1)</script>\nClinics use 48V LiFePO4 solar kits.",
        "Clinics use 48V LiFePO4 solar kits.",
    )
    assert "&lt;script&gt;" in highlighted
    assert "<mark style=" in highlighted

    # 5. Situation briefing markdown
    briefing = precedent_app._build_situation_briefing_md(db_file)
    assert "## Active Decisions & Institutional Memory" in briefing
    assert "## Superseded Rules" in briefing
    assert "## Unresolved Conflicts" in briefing
    assert "Use solar battery kits" in briefing

    # 6. Audio transcription fallback on invalid WAV bytes
    text_out, warn_out = precedent_app._transcribe_audio_bytes(b"not-a-wav")
    assert text_out is None
    assert warn_out is not None

    # 7. Adaptive AI telemetry & policy transitions table helpers
    precedent_app._apply_conflict_governance(db_file, "supersede_older", m1, m2)
    telemetry = precedent_app._compute_adaptive_telemetry(
        db_file,
        live_feed=[{"skipped": ["Good morning"], "alerts": []}],
        threshold=0.72,
    )
    assert telemetry["policy_transitions"] >= 1
    assert telemetry["llm_calls_saved"] >= 1
    assert telemetry["mode_label"] == "Balanced"

    transitions = precedent_app._fetch_policy_transitions(db_file)
    assert any(tr["Memory ID"] == m1 and tr["State Transition"] == "active → superseded" for tr in transitions)

    # 8. qa.answer_question respects min_score override cleanly
    with patch("src.qa.llm.call_llm") as mock_qa_llm:
        abstained = precedent_app.qa.answer_question("solar clinic", db_path=db_file, min_score=1.01)
    assert abstained["answer"] == precedent_app.qa.UNKNOWN_ANSWER
    mock_qa_llm.assert_not_called()
