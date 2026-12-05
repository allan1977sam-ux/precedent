# PRECEDENT — Institutional Memory & Decision Lifecycle

**Precedent** transforms scattered operational logs, field updates, and policy documents into a self-auditing institutional memory system. Instead of passive document search, Precedent tracks how decisions evolve over time, detects cross-team policy contradictions automatically, and gates live meetings before costly mistakes happen.

---

## Key Capabilities (8-Page Workspace)

- **Memory Base:** Structured ledger of extracted decisions, updates, events, and incidents with source document traceability, verbatim quote highlighting, and project/kind/status filtering.
- **Ask (Grounded Q&A):** Citation-backed answers powered by `BAAI/bge-small-en-v1.5` vector retrieval and `qwen3.5-397b` reasoning, paired with automatic confidence abstention to prevent hallucinations.
- **Decision Timeline:** Interactive Plotly/NetworkX knowledge graph and chronological lifecycle spine showing how policies transition from `active` to `superseded` or `contradicted`.
- **Conflict Report:** Automated cross-project contradiction detection (`Older` vs. `Newer` side-by-side comparison) with one-click governance resolution controls.
- **Memory Radar:** Proactive context scanner that evaluates draft procurement or operational plans against active institutional rules prior to execution.
- **Live Meeting:** Real-time transcript and voice analysis using a two-tier compute gate—skipping casual small talk locally with zero LLM calls while immediately flagging policy conflicts.
- **Adaptive AI:** Live telemetry dashboard tracking LLM calls saved by local semantic gating, autonomous policy state transitions, and an interactive confidence threshold calibrator (`0.50`–`0.90`).
- **Evaluation:** Reproducible benchmark suite running against `data/gold.json` to measure retrieval utilization and end-to-end accuracy.

---

## Architecture & Tech Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Interface** | Streamlit (Custom Obsidian & Crimson UI) | 8-view editorial workspace (`#19191F`, `#29252D`, `#B64A54`, `#D8B8A5`, `#F7F2ED`) |
| **Storage** | SQLite (`precedent.sqlite`) | Relational store for documents, chunks, extracted memories, lifecycle links, and retrieval logs |
| **Embeddings & Gate** | `BAAI/bge-small-en-v1.5` | Fast local vector search, similarity thresholding, and small-talk/prompt-injection gating |
| **LLM Reasoning** | `qwen3.5-397b` | Structured memory extraction, cross-document relation classification, and cited Q&A |
| **Visualization & Audio** | Plotly, NetworkX, `SpeechRecognition` | Interactive dependency graphs, radar plots, and live microphone transcription |

---

## Benchmark Performance (`data/gold.json`)

| Evaluation Task | Score |
| :--- | :--- |
| **Structured Memory Extraction** | **100%** |
| **Cross-Project Relation Detection (`supersedes` / `contradicts`)** | **100%** |
| **Grounded Q&A & Citation Accuracy** | **100%** |
| **Out-of-Scope Confidence Abstention** | **100%** |
| **Live Meeting Semantic Gating** | **100%** |

---

## Local Setup & Execution

### 1. Clone & Install Dependencies

**Windows (CMD / PowerShell):**
```cmd
git clone [https://github.com/allan1977sam-ux/precedent.git](https://github.com/allan1977sam-ux/precedent.git)
cd precedent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
