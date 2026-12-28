<div align="center">

<img src="assets/precedent-banner.png" alt="Precedent — Institutional Memory and Decision Lifecycle" width="100%">

# PRECEDENT
### Institutional Memory & Decision Lifecycle

**Turn scattered organizational information into connected, traceable and actionable knowledge.**

[![Live App](https://img.shields.io/badge/Live%20App-Open-B64A54?style=for-the-badge)](https://allan1977sam-ux-precedent-app-7yrxqk.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-Add%20License-lightgrey?style=for-the-badge)](#license)

[Live Demo](https://allan1977sam-ux-precedent-app-7yrxqk.streamlit.app/) · [Technical Specification](SPEC.md) · [Report an Issue](https://github.com/allan1977sam-ux/precedent/issues)

</div>

---

## Overview

Organizations accumulate valuable knowledge in reports, project documents, operational updates, policies and meeting discussions. Over time, that information becomes fragmented. Decisions are repeated, earlier solutions are difficult to find, and teams can lose the reasoning behind important changes.

**Precedent** is an AI-powered institutional memory application designed to address this problem.

It ingests organizational documents, extracts structured memories with traceable source quotations, connects related information across time, and makes that knowledge available through grounded question answering and proactive context discovery.

The project was developed for **Project Echo**, the AI-powered Organizational Memory System challenge at **TRIVORA 2026**, a 24-hour hackathon organized by HackHere at SNS iNNovation Hub, Coimbatore (5–6 December 2026).

## The idea

> An organization should not only remember what it knows. It should be able to understand why a decision was made, how it changed, and when earlier knowledge becomes relevant again.

## Key capabilities

| Workspace | What it does |
|---|---|
| **Memory Base** | Ingests PDF, Markdown and text documents; extracts decisions, issues, solutions, events and updates while preserving source traceability and verbatim quotations. |
| **Ask** | Answers natural-language questions using retrieved memories and document chunks, with source references and a fallback when the stored knowledge is insufficient. |
| **Decision Timeline** | Shows how institutional memories evolve and how they are connected over time. |
| **Conflict Report** | Surfaces relationships where newer information supersedes or contradicts earlier records, with explanations and side-by-side context. |
| **Memory Radar** | Compares current work or draft plans against historical knowledge to surface potentially relevant memories before action is taken. |
| **Live Meeting** | Analyses transcript text or microphone input and can flag previously decided topics, conflicts and forgotten knowledge. |
| **Evaluation** | Runs a reproducible evaluation suite and presents retrieval and pipeline results. |

## How it works

<img src="assets/precedent-workflow.png" alt="Precedent workflow: ingest, extract, connect, retrieve and surface" width="100%">

1. **Ingest** — Accept supported documents and meeting information.
2. **Extract** — Parse content and use the language model to create structured memory records.
3. **Connect** — Compare memories and classify relationships such as `related`, `supersedes` and `contradicts`.
4. **Retrieve** — Combine semantic similarity and lexical matching to find relevant knowledge.
5. **Surface** — Provide grounded answers and proactively surface historical context through Memory Radar and Live Meeting.

## System architecture

<img src="assets/precedent-architecture.png" alt="Precedent system architecture" width="100%">

### Technology stack

| Layer | Technology | Purpose |
|---|---|---|
| Application UI | Streamlit | Seven-view interactive application |
| Language | Python 3.12+ | Application and processing pipeline |
| Database | SQLite | Stores documents, chunks, memories, relationships and retrieval logs |
| Embeddings | FastEmbed — `BAAI/bge-small-en-v1.5` | Local embedding generation and semantic similarity |
| LLM integration | Adaption SDK with configured Qwen model | Structured extraction, relation analysis and grounded answer generation |
| Validation | Pydantic | Validates structured model outputs |
| PDF processing | pypdf | Extracts text from PDF files |
| Visualization | Plotly, NetworkX | Timelines and relationship visualizations |
| Meeting input | SpeechRecognition | Microphone/transcription workflow |
| Testing | pytest | Unit and integration tests |

The configured language model is controlled through `ADAPTION_MODEL`; see the environment setup below. The application uses `ADAPTION_API_KEY` for the Adaption service.

## Responsible retrieval and traceability

Precedent is designed to make the origin of retrieved knowledge visible:

- Extracted memories retain a reference to their source document.
- Source quotations are checked against the original text.
- Answers include document or memory references.
- Historical records can be marked as superseded or contradicted as new information is connected.
- The Q&A workflow can abstain when the available stored knowledge does not support an answer.
- Uploaded documents, transcripts and user queries are treated as untrusted input by the application guardrails.

These mechanisms are intended to improve traceability and reduce unsupported responses; they do not guarantee that every model-generated output is correct.

## Evaluation

The repository includes an evaluation workflow using `src/evaluate.py` and a configurable dataset (the project README's benchmark dataset is `data/gold.json`).

The evaluation suite is designed to assess:
- Structured memory extraction
- Cross-project relation detection
- Grounded question answering and citation behavior
- Out-of-scope abstention
- Memory Radar relevance
- Live Meeting alert behavior

**Benchmark results should be interpreted in the context of the included test dataset and evaluation cases.** They are not a claim of perfect accuracy in all real-world organizational environments.

To run the evaluation locally:

```bash
python -m src.evaluate --dataset data/gold.json
```

If the dataset is not present in your checkout, use the dataset path available in your environment or omit `--dataset` to use the implementation's default evaluation behavior.

## Application screenshots

These screenshots were captured from the Precedent application and show selected implemented workspaces.

### Memory Base
![Memory Base](screenshots/memory-base.jpeg)

### Decision Timeline
![Decision Timeline](screenshots/decision-timeline.jpeg)

### Adaptive AI
![Adaptive AI](screenshots/adaptive-ai.jpeg)

### Evaluation
![Evaluation](screenshots/evaluation.jpeg)

A second Memory Base capture is also available: [`memory-base-full.jpeg`](screenshots/memory-base-full.jpeg).

Additional screenshots for Ask, Conflict Report, Memory Radar and Live Meeting can be added when captured.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/allan1977sam-ux/precedent.git
cd precedent
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
ADAPTION_API_KEY=your_api_key_here
ADAPTION_MODEL=your_supported_model_name
```

Use the model identifier supported by your Adaption account. **Do not commit `.env` or expose API keys.**

### 5. Start the application

```bash
streamlit run app.py
```

The application will print a local URL in the terminal, typically `http://localhost:8501`.

## Project structure

```text
precedent/
├── app.py                  # Streamlit application
├── SPEC.md                 # Detailed technical specification
├── requirements.txt
├── data/
│   ├── documents/          # Input documents (local)
│   └── gold.json           # Evaluation dataset, if included
├── prompts/                # LLM prompt templates
├── src/
│   ├── config.py
│   ├── db.py
│   ├── ingest.py
│   ├── llm.py
│   ├── embed.py
│   ├── retrieve.py
│   ├── extract.py
│   ├── qa.py
│   ├── relate.py
│   ├── radar.py
│   ├── live.py
│   └── evaluate.py
└── tests/                  # Automated tests
```

## Hackathon context

**Event:** TRIVORA 2026 — 24 Hours Hackathon  
**Organizer:** HackHere  
**Challenge:** Project Echo — AI-powered Organizational Memory System  
**Venue:** SNS iNNovation Hub, Coimbatore  
**Dates:** 5–6 December 2026  
**Participation:** Participant

## Future directions

Potential areas for further development include:
- Role-based access control and organization-level permissions
- More ingestion connectors for email, project tools and knowledge bases
- Stronger evaluation on larger, independently curated datasets
- Versioned memory history and audit trails
- Scalable storage and background processing for larger organizations
- Additional safeguards for sensitive organizational information

## Contributing

Suggestions, bug reports and improvements are welcome. Please open an issue before submitting a major change.

## License

No license is currently specified. Add a `LICENSE` file before describing this repository as open source or permitting reuse.

---

<div align="center">

**PRECEDENT**  
*Remember what matters. Understand why it changed.*

Built for TRIVORA 2026 · Project Echo

</div>


<img width="2409" height="1289" alt="precedent-architecture" src="https://github.com/user-attachments/assets/0de76cbb-57df-4a8e-b8d0-65aaf7d21499" />
Actual Precedent application screenshots included:
- memory-base.jpeg
- memory-base-full.jpeg
- decision-timeline.jpeg
- adaptive-ai.jpeg
- evaluation.jpeg

The images are original user-provided captures. Their resolution is small because they were shared through WhatsApp. For a polished repository, replace them later with direct full-resolution screenshots from the deployed app.

A separate team/event photo is in assets/hackathon-team-photo.jpeg. Use it as an event/team photo, not as a product screenshot.
<img width="1600" height="804" alt="memory-base" src="https://github.com/user-attachments/assets/55c9ea03-fbcf-4d7a-a2a4-4fc7b75bbf7b" />
[README.txt](https://github.com/user-attachments/files/36938682/README.txt)
<img width="1600" height="899" alt="memory-base-full" src="https://github.com/user-attachments/assets/18012976-a291-4da5-babe-9e7841b9661f" />
<img width="1406" height="910" alt="adaptive-ai" src="https://github.com/user-attachments/assets/6587ae98-a2ae-4008-8b52-9125e676f371" />
<img width="1600" height="813" alt="decision-timeline" src="https://github.com/user-attachments/assets/207e003f-34ab-4caa-a90b-9b766205c1e7" />
<img width="1600" height="801" alt="evaluation" src="https://github.com/user-attachments/assets/ad154827-55a4-47e7-8ba3-166fe0aae6b8" />
<img width="1600" height="1200" alt="hackathon-team-photo" src="https://github.com/user-attachments/assets/7c6ade9c-4307-4038-a3e6-a60bc15398b6" />
<img width="1600" height="520" alt="precedent-banner" src="https://github.com/user-attachments/assets/d6410fde-88f1-4800-b5ae-0deaa7a9387d" />
<img width="2384" height="720" alt="precedent-workflow" src="https://github.com/user-attachments/assets/8180b411-d4d7-4bc2-8642-9eb38dd32096" />
