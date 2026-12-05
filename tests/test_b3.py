"""Unit tests for Step B3 (retrieve, qa, radar, live) with mocked LLM & embeddings."""

from __future__ import annotations

from contextlib import closing
from unittest.mock import patch

import numpy as np
import pytest

from src import config, db, embed, live, qa, radar, retrieve


def _vec_for_text(text: str) -> np.ndarray:
    low = text.lower()
    if any(w in low for w in ("generator", "diesel", "solar", "battery", "power")):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    if any(w in low for w in ("warehouse", "shelter", "depot", "flood", "storage")):
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    if any(w in low for w in ("volunteer", "shift", "radio", "dispatch")):
        return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def _fake_embed_texts(texts: list[str]) -> list[np.ndarray]:
    return [_vec_for_text(t) for t in texts]


@pytest.fixture()
def seeded_b3_db(tmp_path, monkeypatch) -> str:
    monkeypatch.setattr(config, "SEED_DB_PATH", tmp_path / "no_seed.sqlite")
    monkeypatch.setattr(embed, "embed_texts", _fake_embed_texts)

    db_file = str(tmp_path / "b3.sqlite")
    db.init_db(db_file)

    with closing(db.get_conn(db_file)) as conn:
        d1 = db.insert_document(
            conn,
            filename="solar-decision.md",
            project="A",
            doc_type="design_note",
            doc_date="2026-01-10",
            text="We standardized field clinics on solar battery kits instead of diesel generators.",
        )
        d2 = db.insert_document(
            conn,
            filename="depot-ops.md",
            project="B",
            doc_type="report",
            doc_date="2026-02-14",
            text="Lowland warehouse depot flooded in monsoon; moved relief storage to North Hill.",
        )
        db.insert_chunks(
            conn,
            d1,
            [(0, "Solar battery kits replace diesel generators for clinics.", embed.to_blob(_vec_for_text("solar generator")))],
        )
        db.insert_chunks(
            conn,
            d2,
            [(0, "Lowland warehouse flooded; relief storage moved to North Hill.", embed.to_blob(_vec_for_text("warehouse flood")))],
        )
        db.insert_memory(
            conn,
            doc_id=d1,
            kind="decision",
            title="Use solar battery kits for clinics",
            summary="Field clinics must deploy solar battery kits instead of diesel generators.",
            reason="Fuel supply chains fail after storms.",
            owner="Ops Lead",
            mem_date="2026-01-10",
            project="A",
            topic="sensor power",
            source_quote="We standardized field clinics on solar battery kits instead of diesel generators.",
            status="active",
            embedding=embed.to_blob(_vec_for_text("solar battery generator")),
        )
        db.insert_memory(
            conn,
            doc_id=d2,
            kind="issue",
            title="Lowland warehouse flood risk",
            summary="Lowland warehouse flooded; storage relocated to North Hill.",
            reason="Monsoon surge.",
            owner="Logistics",
            mem_date="2026-02-14",
            project="B",
            topic="relief storage",
            source_quote="Lowland warehouse depot flooded in monsoon; moved relief storage to North Hill.",
            status="active",
            embedding=embed.to_blob(_vec_for_text("warehouse flood storage")),
        )
    return db_file


def test_retrieve_hybrid_search_filters_and_logs_retrievals(seeded_b3_db: str) -> None:
    hits = retrieve.search_memories(
        "solar battery generator power",
        project="A",
        kind="decision",
        status="active",
        top_k=5,
        via="qa",
        db_path=seeded_b3_db,
    )
    assert len(hits) == 1
    hit = hits[0]
    assert hit["filename"] == "solar-decision.md"
    assert hit["doc_date"] == "2026-01-10"
    assert hit["project"] == "A"
    assert hit["score"] >= 0.9

    chunk_hits = retrieve.search_chunks("warehouse flood", project="B", db_path=seeded_b3_db)
    assert len(chunk_hits) == 1
    assert chunk_hits[0]["filename"] == "depot-ops.md"

    with closing(db.get_conn(seeded_b3_db)) as conn:
        rows = conn.execute("SELECT memory_id, via FROM retrievals").fetchall()
        assert len(rows) == 1
        assert rows[0]["memory_id"] == hit["id"]
        assert rows[0]["via"] == "qa"


def test_qa_abstains_without_llm_when_below_min_score(seeded_b3_db: str) -> None:
    with patch("src.qa.llm.call_llm") as mock_llm:
        res = qa.answer_question(
            "What is the coffee budget for Lisbon?",
            db_path=seeded_b3_db,
        )
    assert res == {"answer": "I don't know based on the stored knowledge.", "sources": []}
    mock_llm.assert_not_called()


def test_qa_answers_with_citations_and_history(seeded_b3_db: str) -> None:
    with patch(
        "src.qa.llm.call_llm",
        return_value="Clinics use solar battery kits [memory: 1] [doc: solar-decision.md].",
    ) as mock_llm:
        res = qa.answer_question(
            "Why did we choose solar battery kits over diesel generators?",
            history=[{"role": "user", "content": "Tell me about clinic power."}],
            db_path=seeded_b3_db,
        )

    mock_llm.assert_called_once()
    call_args = mock_llm.call_args
    assert call_args.args[0] == "qa"
    assert call_args.kwargs["expect_json"] is False
    variables = call_args.args[1]
    assert "[memory: 1]" in variables["sources"]
    assert "[doc: solar-decision.md]" in variables["sources"]
    assert "clinic power" in variables["history"]
    assert "[memory: 1]" in res["answer"]
    assert len(res["sources"]) >= 1


def test_radar_gating_and_enriched_alerts(seeded_b3_db: str) -> None:
    with patch("src.radar.llm.call_llm") as mock_llm:
        empty = radar.scan_radar("Drafting quarterly stationery order", db_path=seeded_b3_db)
    assert empty == []
    mock_llm.assert_not_called()

    mock_resp = [
        {
            "memory_id": 2,
            "why_relevant": "Lowland storage previously flooded during monsoon.",
            "suggested_action": "Confirm North Hill warehouse capacity before staging pallets.",
            "relevance": 0.91,
        },
        {
            "memory_id": 999,  # non-existent candidate id must be ignored
            "why_relevant": "Invalid.",
            "suggested_action": "Ignore.",
            "relevance": 0.5,
        },
    ]
    with patch("src.radar.llm.call_llm", return_value=mock_resp) as mock_llm:
        alerts = radar.scan_radar(
            "Staging emergency shelter supplies in the lowland warehouse depot",
            db_path=seeded_b3_db,
        )

    mock_llm.assert_called_once()
    assert len(alerts) == 1
    assert alerts[0]["memory_id"] == 2
    assert alerts[0]["filename"] == "depot-ops.md"
    assert alerts[0]["project"] == "B"
    assert alerts[0]["title"] == "Lowland warehouse flood risk"
    assert alerts[0]["status"] == "active"

    with closing(db.get_conn(seeded_b3_db)) as conn:
        via_rows = conn.execute("SELECT via FROM retrievals WHERE via = 'radar'").fetchall()
        assert len(via_rows) >= 1


def test_live_gating_skips_small_talk_and_returns_enriched_alerts(seeded_b3_db: str) -> None:
    with patch("src.live.llm.call_llm") as mock_llm:
        quiet = live.analyze_live_transcript(
            "Good morning everyone!\nLet us check the calendar after lunch.",
            db_path=seeded_b3_db,
        )
    assert quiet == []
    mock_llm.assert_not_called()

    mock_alerts = [
        {
            "statement": "Let us order diesel generators for the field clinics.",
            "type": "conflict",
            "memory_id": 1,
            "message": "Contradicts existing solar battery decision for clinics.",
            "why": "Fuel supply chains fail after storms.",
            "confidence": 0.93,
        },
        {
            "statement": "Invalid type check.",
            "type": "not_a_valid_type",
            "memory_id": 1,
            "message": "Should be filtered out.",
            "why": "",
            "confidence": 0.8,
        },
    ]
    with patch("src.live.llm.call_llm", return_value=mock_alerts) as mock_llm:
        alerts = live.analyze_live_transcript(
            "Good morning everyone. Let us order diesel generators for the field clinics.",
            db_path=seeded_b3_db,
        )

    mock_llm.assert_called_once()
    # Small talk statement should be excluded by gate before reaching LLM
    sent_statements = mock_llm.call_args.args[1]["statements"]
    assert "Good morning" not in sent_statements
    assert "diesel generators" in sent_statements

    assert len(alerts) == 1
    assert alerts[0]["type"] == "conflict"
    assert alerts[0]["memory_id"] == 1
    assert alerts[0]["filename"] == "solar-decision.md"
    assert alerts[0]["title"] == "Use solar battery kits for clinics"


def test_thresholds_are_072_and_gate_rejects_subthreshold_similarity(
    seeded_b3_db: str, monkeypatch
) -> None:
    assert config.QA_MIN_SCORE == pytest.approx(0.72)
    assert config.LIVE_GATE_THRESHOLD == pytest.approx(0.72)

    # Vector with cosine sim ~0.60 against [1, 0, 0, 0] (below 0.72) and no keyword overlap
    monkeypatch.setattr(
        embed,
        "embed_texts",
        lambda _texts: [np.array([0.6, 0.0, 0.0, 0.8], dtype=np.float32)],
    )
    with patch("src.qa.llm.call_llm") as mock_qa, patch("src.live.llm.call_llm") as mock_live:
        qa_res = qa.answer_question("Unrelated mild match?", db_path=seeded_b3_db)
        live_res = live.analyze_live_transcript(
            "Let us grab tea after this meeting sync.", db_path=seeded_b3_db
        )

    assert qa_res == {"answer": "I don't know based on the stored knowledge.", "sources": []}
    assert live_res == []
    mock_qa.assert_not_called()
    mock_live.assert_not_called()
