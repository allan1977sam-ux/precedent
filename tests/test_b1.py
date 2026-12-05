"""Unit tests for Step B1 (config, db, embed, llm)."""

from __future__ import annotations

from contextlib import closing
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src import config, db, embed, llm


def test_render_prompt_replaces_placeholders_and_keeps_json_braces() -> None:
    rendered = config.render_prompt(
        "relation",
        {
            "old_date": "2025-01-10",
            "old_project": "atlas",
            "old_summary": "Use Postgres for storage.",
            "old_reason": "ACID guarantees.",
            "new_date": "2025-03-01",
            "new_project": "atlas",
            "new_summary": "Use SQLite for local mode.",
            "new_reason": "Zero-ops deployment.",
        },
    )
    assert "2025-01-10" in rendered
    assert "Use SQLite for local mode." in rendered
    assert "[[" not in rendered
    assert '{"relation": "..."' in rendered


def test_render_prompt_missing_raises() -> None:
    with pytest.raises(FileNotFoundError):
        config.render_prompt("does_not_exist", {})


def test_init_db_creates_schema_and_crud(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "SEED_DB_PATH", tmp_path / "missing_seed.sqlite")
    db_file = tmp_path / "nested" / "test.sqlite"

    created = db.init_db(str(db_file))
    assert created == db_file
    assert db_file.exists()

    with closing(db.get_conn(str(db_file))) as conn:
        assert conn.row_factory is sqlite3.Row
        fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk_enabled == 1

        doc_id = db.insert_document(
            conn,
            filename="adr-001.md",
            text="We decided to use SQLite.",
            project="precedent",
            doc_type="adr",
            doc_date="2026-01-15",
        )
        chunk_ids = db.insert_chunks(
            conn,
            doc_id,
            [(0, "We decided to use SQLite.", embed.to_blob(np.array([1.0, 0.0], dtype=np.float32)))],
        )
        assert len(chunk_ids) == 1

        old_mem = db.insert_memory(
            conn,
            doc_id=doc_id,
            kind="decision",
            title="Use SQLite",
            summary="Use SQLite as default store.",
            reason="Simple deployment.",
            owner="core",
            mem_date="2026-01-15",
            project="precedent",
            topic="storage",
            source_quote="We decided to use SQLite.",
        )
        new_mem = db.insert_memory(
            conn,
            doc_id=doc_id,
            kind="update",
            title="Switch to WAL mode",
            summary="Enable SQLite WAL mode.",
            mem_date="2026-02-01",
            project="precedent",
            topic="storage",
        )
        db.insert_link(conn, new_id=new_mem, old_id=old_mem, relation="supersedes", explanation="WAL supersedes default.")
        db.update_memory_status(conn, old_mem, "superseded")
        db.log_retrieval(conn, new_mem, via="qa")

        assert db.get_memory(conn, old_mem)["status"] == "superseded"
        assert len(db.list_memories(conn, project="precedent", status="active")) == 1
        assert len(db.list_links(conn, relation="supersedes")) == 1
        assert db.get_stats(conn) == {
            "documents": 1,
            "chunks": 1,
            "memories": 2,
            "links": 1,
            "retrievals": 1,
        }

        with pytest.raises(sqlite3.IntegrityError):
            db.insert_document(conn, filename="adr-001.md", text="duplicate")


def test_init_db_copies_seed_when_present(tmp_path, monkeypatch) -> None:
    seed_file = tmp_path / "seed.sqlite"
    with closing(db.get_conn(str(seed_file))) as conn:
        conn.executescript(db.SCHEMA_SQL)
        db.insert_document(conn, filename="seeded.md", text="Seed content")

    monkeypatch.setattr(config, "SEED_DB_PATH", seed_file)
    target = tmp_path / "work" / "precedent.sqlite"
    db.init_db(str(target))

    with closing(db.get_conn(str(target))) as conn:
        docs = db.list_documents(conn)
        assert len(docs) == 1
        assert docs[0]["filename"] == "seeded.md"


def test_embed_blob_roundtrip_and_cosine_sim_and_lazy_load() -> None:
    assert embed._EMBEDDER is None

    v1 = np.array([0.6, 0.8, 0.0], dtype=np.float32)
    blob = embed.to_blob(v1)
    assert isinstance(blob, bytes)
    restored = embed.from_blob(blob)
    assert restored.dtype == np.float32
    assert np.allclose(restored, v1)

    v2 = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    zero = np.zeros(3, dtype=np.float32)
    assert embed.cosine_sim(v1, restored) == pytest.approx(1.0, abs=1e-6)
    assert embed.cosine_sim(v1, v2) == pytest.approx(0.0, abs=1e-6)
    assert embed.cosine_sim(v1, -v1) == pytest.approx(-1.0, abs=1e-6)
    assert embed.cosine_sim(v1, zero) == 0.0


def test_call_llm_strips_fences_retries_once_on_bad_json_and_logs(tmp_path, monkeypatch) -> None:
    log_file = tmp_path / "llm_usage.log"
    monkeypatch.setattr(config, "USAGE_LOG_PATH", log_file)
    monkeypatch.setattr(config, "ADAPTION_API_KEY", "secret-test-key-never-log")
    monkeypatch.setattr(config, "MODEL_NAME", "qwen3.5-397b")

    bad_resp = SimpleNamespace(
        output_text="not valid json at all",
        usage=SimpleNamespace(input_tokens=120, output_tokens=15),
    )
    good_resp = SimpleNamespace(
        output_text='```json\n{"relation": "related", "explanation": "Same topic.", "confidence": 0.88}\n```',
        usage=SimpleNamespace(input_tokens=140, output_tokens=22),
    )

    mock_client = MagicMock()
    mock_client.responses.create.side_effect = [bad_resp, good_resp]

    with patch("src.llm.Adaption", return_value=mock_client) as mock_adaption, patch(
        "src.llm.time.sleep"
    ) as mock_sleep:
        result = llm.call_llm(
            "relation",
            {
                "old_date": "2026-01-01",
                "old_project": "p1",
                "old_summary": "A",
                "old_reason": "R1",
                "new_date": "2026-02-01",
                "new_project": "p1",
                "new_summary": "B",
                "new_reason": "R2",
            },
            expect_json=True,
        )

    mock_adaption.assert_called_once_with(
        api_key="secret-test-key-never-log",
        timeout=120.0,
        max_retries=0,
    )
    assert mock_client.responses.create.call_count == 2
    assert [c.args[0] for c in mock_sleep.call_args_list] == [2.0]
    for call in mock_client.responses.create.call_args_list:
        assert call.kwargs["model"] == "qwen3.5-397b"
        assert call.kwargs["instructions"] == config.SYSTEM_GUARDRAIL
        assert call.kwargs["temperature"] == 0
        assert call.kwargs["max_output_tokens"] == 4096

    assert result == {"relation": "related", "explanation": "Same topic.", "confidence": 0.88}

    log_text = log_file.read_text(encoding="utf-8")
    assert "secret-test-key-never-log" not in log_text
    lines = [json.loads(line) for line in log_text.strip().splitlines()]
    assert len(lines) == 2
    assert lines[0]["prompt_name"] == "relation"
    assert lines[0]["model"] == "qwen3.5-397b"
    assert lines[0]["input_tokens"] == 120
    assert lines[0]["output_tokens"] == 15
    assert isinstance(lines[0]["latency_ms"], float)
    assert lines[1]["attempt"] == 2


def test_call_llm_plain_text_no_json(tmp_path, monkeypatch) -> None:
    log_file = tmp_path / "llm_usage.log"
    monkeypatch.setattr(config, "USAGE_LOG_PATH", log_file)

    text_resp = SimpleNamespace(
        output_text="  I don't know based on the stored knowledge.  ",
        usage=SimpleNamespace(input_tokens=50, output_tokens=10),
    )
    mock_client = MagicMock()
    mock_client.responses.create.return_value = text_resp

    with patch("src.llm.Adaption", return_value=mock_client):
        result = llm.call_llm(
            "qa",
            {"history": "", "question": "Who?", "sources": ""},
            expect_json=False,
        )

    assert result == "I don't know based on the stored knowledge."
    assert mock_client.responses.create.call_count == 1


def test_call_llm_retries_transient_errors_with_backoff(tmp_path, monkeypatch) -> None:
    log_file = tmp_path / "llm_usage.log"
    monkeypatch.setattr(config, "USAGE_LOG_PATH", log_file)

    good_resp = SimpleNamespace(
        output_text='{"ok": true}',
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )
    mock_client = MagicMock()
    mock_client.responses.create.side_effect = [
        TimeoutError("request timed out"),
        good_resp,
    ]

    with patch("src.llm.Adaption", return_value=mock_client), patch(
        "src.llm.time.sleep"
    ) as mock_sleep:
        result = llm.call_llm(
            "qa",
            {"history": "", "question": "Ping?", "sources": ""},
            expect_json=True,
        )

    assert result == {"ok": True}
    assert mock_client.responses.create.call_count == 2
    assert [c.args[0] for c in mock_sleep.call_args_list] == [2.0]


def test_call_llm_retries_empty_response_up_to_two_times(tmp_path, monkeypatch) -> None:
    log_file = tmp_path / "llm_usage.log"
    monkeypatch.setattr(config, "USAGE_LOG_PATH", log_file)

    empty_resp = SimpleNamespace(output_text="   ", usage=SimpleNamespace(input_tokens=10, output_tokens=0))
    good_resp = SimpleNamespace(output_text='[{"ok": 1}]', usage=SimpleNamespace(input_tokens=10, output_tokens=8))

    mock_client = MagicMock()
    mock_client.responses.create.side_effect = [empty_resp, empty_resp, good_resp]

    with patch("src.llm.Adaption", return_value=mock_client), patch(
        "src.llm.time.sleep"
    ) as mock_sleep:
        res = llm.call_llm("qa", {"history": "", "question": "Ping?", "sources": ""}, expect_json=True)

    assert res == [{"ok": 1}]
    assert mock_client.responses.create.call_count == 3
    assert [c.args[0] for c in mock_sleep.call_args_list] == [2.0, 2.0]

    # Exhausting 2 retries on empty output raises ValueError
    mock_client.responses.create.side_effect = [empty_resp, empty_resp, empty_resp]
    with patch("src.llm.Adaption", return_value=mock_client), patch("src.llm.time.sleep"):
        with pytest.raises(ValueError, match="empty response"):
            llm.call_llm("qa", {"history": "", "question": "Ping?", "sources": ""}, expect_json=False)


def test_call_llm_parses_json_with_trailing_commas_and_prose(tmp_path, monkeypatch) -> None:
    log_file = tmp_path / "llm_usage.log"
    monkeypatch.setattr(config, "USAGE_LOG_PATH", log_file)

    messy_resp = SimpleNamespace(
        output_text=(
            "Sure, here are the extracted items:\n"
            "[\n"
            '  {"kind": "decision", "title": "Use SQLite", "active": true,},\n'
            "]\n"
            "Let me know if you need anything else [note]."
        ),
        usage=SimpleNamespace(input_tokens=40, output_tokens=20),
    )
    mock_client = MagicMock()
    mock_client.responses.create.return_value = messy_resp

    with patch("src.llm.Adaption", return_value=mock_client):
        parsed = llm.call_llm(
            "extract",
            {"project": "A", "doc_type": "note", "doc_date": "2026-01-01", "text": "Use SQLite."},
            expect_json=True,
        )

    assert parsed == [{"kind": "decision", "title": "Use SQLite", "active": True}]
    assert mock_client.responses.create.call_count == 1


def test_call_llm_array_ignores_earlier_braces_in_prose(tmp_path, monkeypatch) -> None:
    log_file = tmp_path / "llm_usage.log"
    monkeypatch.setattr(config, "USAGE_LOG_PATH", log_file)

    prose_resp = SimpleNamespace(
        output_text=(
            "Here are the {extracted} items from the document:\n"
            '[{"kind": "decision", "title": "Keep Channel 12",}]'
        ),
        usage=SimpleNamespace(input_tokens=30, output_tokens=15),
    )
    mock_client = MagicMock()
    mock_client.responses.create.return_value = prose_resp

    with patch("src.llm.Adaption", return_value=mock_client):
        parsed = llm.call_llm(
            "extract",
            {"project": "B", "doc_type": "note", "doc_date": "2026-02-05", "text": "Keep Channel 12."},
            expect_json=True,
        )

    assert parsed == [{"kind": "decision", "title": "Keep Channel 12"}]
