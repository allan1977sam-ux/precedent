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

    assert len(precedent_app.PAGES) == 7
    assert precedent_app.PAGES == [
        "Memory Base",
        "Ask",
        "Decision Timeline",
        "Conflict Report",
        "Memory Radar",
        "Live Meeting",
        "Evaluation",
    ]
