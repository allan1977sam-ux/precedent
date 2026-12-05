"""Unit tests for Step B2 (ingest, extract, relate) with mocked LLM & embeddings."""

from __future__ import annotations

from contextlib import closing
from datetime import date
from unittest.mock import patch

import numpy as np
import pytest

from src import config, db, embed, extract, ingest, relate


def _fake_embed_texts(texts: list[str]) -> list[np.ndarray]:
    """Deterministic unit-vector embeddings grouped by keyword for fast unit tests."""
    vectors: list[np.ndarray] = []
    for text in texts:
        low = text.lower()
        if "storage" in low or "sqlite" in low or "postgres" in low:
            vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        elif "shift" in low or "volunteer" in low:
            vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        else:
            vec = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        vectors.append(vec)
    return vectors


@pytest.fixture(autouse=True)
def _mock_embeddings_and_no_seed(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "SEED_DB_PATH", tmp_path / "no_seed.sqlite")
    monkeypatch.setattr(embed, "embed_texts", _fake_embed_texts)


def test_parse_header_metadata_with_and_without_header() -> None:
    raw = (
        "PROJECT: B TYPE: design_note DATE: 2026-04-12 TITLE: Sensor Storage\n"
        "We chose SQLite for edge sensors."
    )
    meta, body = ingest.parse_header_metadata(raw)
    assert meta == {
        "project": "B",
        "doc_type": "design_note",
        "doc_date": "2026-04-12",
        "title": "Sensor Storage",
    }
    assert body == "We chose SQLite for edge sensors."

    plain = "Just plain body text without metadata."
    meta2, body2 = ingest.parse_header_metadata(plain)
    assert meta2["project"] == "GENERAL"
    assert meta2["doc_type"] == "document"
    assert meta2["doc_date"] == date.today().isoformat()
    assert body2 == plain


def test_ingest_deduplication_chunking_and_force_reingest(tmp_path) -> None:
    db_file = str(tmp_path / "b2_ingest.sqlite")
    long_sentence = "Sensor telemetry uses local SQLite storage for reliability. "
    doc_path = tmp_path / "notes.md"
    doc_path.write_text(
        "PROJECT: A TYPE: meeting DATE: 2026-05-01 TITLE: Telemetry\n" + (long_sentence * 20),
        encoding="utf-8",
    )

    first = ingest.ingest_file(doc_path, db_path=db_file, run_pipeline=False)
    assert first["status"] == "ingested"
    assert first["chunks"] >= 2

    second = ingest.ingest_file(doc_path, db_path=db_file, run_pipeline=False)
    assert second["status"] == "skipped"
    assert second["doc_id"] == first["doc_id"]

    forced = ingest.ingest_file(doc_path, db_path=db_file, force=True, run_pipeline=False)
    assert forced["status"] == "ingested"
    assert forced["chunks"] == first["chunks"]

    with closing(db.get_conn(db_file)) as conn:
        docs = db.list_documents(conn)
        assert len(docs) == 1
        assert docs[0]["project"] == "A"
        assert docs[0]["doc_type"] == "meeting"
        assert docs[0]["doc_date"] == "2026-05-01"
        chunks = db.get_chunks_by_doc(conn, docs[0]["id"])
        assert len(chunks) == forced["chunks"]
        assert all(c["embedding"] is not None for c in chunks)


def test_ingest_pdf_uses_pypdf_reader(tmp_path) -> None:
    db_file = str(tmp_path / "b2_pdf.sqlite")
    pdf_path = tmp_path / "brief.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 dummy")

    class _FakePage:
        def __init__(self, text: str) -> None:
            self._text = text

        def extract_text(self) -> str:
            return self._text

    class _FakeReader:
        def __init__(self, _path: str) -> None:
            self.pages = [
                _FakePage("PROJECT: C TYPE: report DATE: 2026-06-01 TITLE: PDF Report"),
                _FakePage("Volunteer shifts run from 08:00 to 16:00."),
            ]

    with patch("src.ingest.PdfReader", _FakeReader):
        res = ingest.ingest_file(pdf_path, db_path=db_file, run_pipeline=False)

    assert res["status"] == "ingested"
    with closing(db.get_conn(db_file)) as conn:
        doc = db.get_document(conn, res["doc_id"])
        assert doc["project"] == "C"
        assert "Volunteer shifts run from 08:00 to 16:00." in doc["text"]


def test_extract_filters_hallucinated_source_quotes(tmp_path) -> None:
    db_file = str(tmp_path / "b2_extract.sqlite")
    db.init_db(db_file)

    with closing(db.get_conn(db_file)) as conn:
        doc_id = db.insert_document(
            conn,
            filename="adr-storage.md",
            project="A",
            doc_type="design_note",
            doc_date="2026-02-10",
            text=(
                "We decided to store field records in SQLite for offline durability.\n"
                "Nightly backups copy snapshots to S3."
            ),
        )

    mocked_llm_output = [
        {
            "kind": "decision",
            "title": "Use SQLite offline store",
            "summary": "Field records are stored in SQLite.",
            "reason": "Offline durability.",
            "owner": "infra",
            "mem_date": "2026-02-10",
            "topic": "storage",
            "source_quote": "We decided to store field records in SQLite for offline durability.",
        },
        {
            "kind": "update",
            "title": "Nightly S3 snapshot",
            "summary": "Snapshots copy to S3 every night.",
            "reason": "",
            "owner": "",
            "mem_date": "",
            "topic": "backups",
            "source_quote": "nightly   backups copy snapshots to s3.",  # whitespace/case fallback
        },
        {
            "kind": "decision",
            "title": "Use MongoDB cluster",
            "summary": "Hallucinated MongoDB decision.",
            "reason": "None",
            "owner": "",
            "mem_date": "2026-02-10",
            "topic": "storage",
            "source_quote": "This sentence does not appear anywhere in the document.",
        },
    ]

    with patch("src.extract.llm.call_llm", return_value=mocked_llm_output):
        mem_ids = extract.extract_memories(doc_id, db_path=db_file)

    assert len(mem_ids) == 2
    with closing(db.get_conn(db_file)) as conn:
        rows = db.list_memories(conn)
        assert len(rows) == 2
        titles = {r["title"] for r in rows}
        assert titles == {"Use SQLite offline store", "Nightly S3 snapshot"}
        assert all(r["status"] == "active" for r in rows)
        assert all(r["embedding"] is not None for r in rows)


def test_relate_updates_superseded_and_contradicted_statuses(tmp_path) -> None:
    db_file = str(tmp_path / "b2_relate.sqlite")
    db.init_db(db_file)

    storage_blob = embed.to_blob(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    unrelated_blob = embed.to_blob(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))

    with closing(db.get_conn(db_file)) as conn:
        doc_id = db.insert_document(conn, filename="timeline.md", text="Timeline", project="A", doc_date="2026-01-01")
        old_superseded = db.insert_memory(
            conn, doc_id=doc_id, kind="decision", title="Use SQLite v1",
            summary="Use SQLite storage.", mem_date="2026-01-01", project="A", embedding=storage_blob
        )
        old_contradicted = db.insert_memory(
            conn, doc_id=doc_id, kind="decision", title="Allow unencrypted SQLite",
            summary="Store SQLite unencrypted.", mem_date="2026-01-05", project="A", embedding=storage_blob
        )
        old_low_conf = db.insert_memory(
            conn, doc_id=doc_id, kind="decision", title="Keep WAL disabled",
            summary="Disable WAL on SQLite.", mem_date="2026-01-06", project="A", embedding=storage_blob
        )
        old_unrelated = db.insert_memory(
            conn, doc_id=doc_id, kind="event", title="Volunteer schedule",
            summary="Volunteer shift change.", mem_date="2026-01-07", project="A", embedding=unrelated_blob
        )
        new_mem = db.insert_memory(
            conn, doc_id=doc_id, kind="update", title="Migrate SQLite to encrypted Postgres",
            summary="Replaced SQLite storage with encrypted Postgres.", mem_date="2026-03-01", project="A", embedding=storage_blob
        )

    def _fake_relation_llm(prompt_name: str, variables: dict, expect_json: bool = True):
        assert prompt_name == "relation"
        old_sum = variables["old_summary"]
        if old_sum == "Use SQLite storage.":
            return {"relation": "supersedes", "explanation": "Postgres replaces SQLite.", "confidence": 0.9}
        if old_sum == "Store SQLite unencrypted.":
            return {"relation": "contradicts", "explanation": "Requires encryption.", "confidence": 0.75}
        return {"relation": "supersedes", "explanation": "Uncertain.", "confidence": 0.4}

    with patch("src.relate.llm.call_llm", side_effect=_fake_relation_llm):
        link_ids = relate.link_memories([new_mem], db_path=db_file, top_k=5)

    assert len(link_ids) == 3
    with closing(db.get_conn(db_file)) as conn:
        assert db.get_memory(conn, old_superseded)["status"] == "superseded"
        assert db.get_memory(conn, old_contradicted)["status"] == "contradicted"
        assert db.get_memory(conn, old_low_conf)["status"] == "active"
        assert db.get_memory(conn, old_unrelated)["status"] == "active"
        links = db.list_links(conn, memory_id=new_mem)
        assert len(links) == 3


def test_ingest_orchestrates_extract_and_relate_end_to_end(tmp_path) -> None:
    db_file = str(tmp_path / "b2_e2e.sqlite")
    d1 = tmp_path / "doc1.txt"
    d1.write_text(
        "PROJECT: A TYPE: decision DATE: 2026-01-01 TITLE: Old Storage\n"
        "We chose SQLite for local caching.",
        encoding="utf-8",
    )
    d2 = tmp_path / "doc2.txt"
    d2.write_text(
        "PROJECT: A TYPE: update DATE: 2026-02-01 TITLE: New Storage\n"
        "We replaced SQLite with DuckDB for analytics.",
        encoding="utf-8",
    )

    def _fake_llm(prompt_name: str, variables: dict, expect_json: bool = True):
        if prompt_name == "extract":
            if "SQLite for local caching" in variables["text"]:
                return [
                    {
                        "kind": "decision",
                        "title": "Use SQLite cache",
                        "summary": "Use SQLite for local storage.",
                        "reason": "Simple setup.",
                        "owner": "Alice",
                        "mem_date": "2026-01-01",
                        "topic": "storage",
                        "source_quote": "We chose SQLite for local caching.",
                    }
                ]
            return [
                {
                    "kind": "update",
                    "title": "Switch storage to DuckDB",
                    "summary": "Replaced SQLite storage with DuckDB.",
                    "reason": "Faster analytics.",
                    "owner": "Bob",
                    "mem_date": "2026-02-01",
                    "topic": "storage",
                    "source_quote": "We replaced SQLite with DuckDB for analytics.",
                }
            ]
        if prompt_name == "relation":
            return {
                "relation": "supersedes",
                "explanation": "DuckDB replaces SQLite for storage.",
                "confidence": 0.92,
            }
        raise AssertionError(f"Unexpected prompt: {prompt_name}")

    with patch("src.extract.llm.call_llm", side_effect=_fake_llm), patch(
        "src.relate.llm.call_llm", side_effect=_fake_llm
    ):
        r1 = ingest.ingest_file(d1, db_path=db_file, run_pipeline=True)
        r2 = ingest.ingest_file(d2, db_path=db_file, run_pipeline=True)

    assert r1["memories"] == 1
    assert r1["links"] == 0
    assert r2["memories"] == 1
    assert r2["links"] == 1

    with closing(db.get_conn(db_file)) as conn:
        mems = db.list_memories(conn)
        by_title = {m["title"]: m for m in mems}
        assert by_title["Use SQLite cache"]["status"] == "superseded"
        assert by_title["Switch storage to DuckDB"]["status"] == "active"
