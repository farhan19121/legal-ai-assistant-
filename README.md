# AI Legal Study Assistant (India)

A Streamlit + LangGraph chatbot (NVIDIA NIM) that helps junior corporate lawyers study
Indian consumer-protection and corporate-law cases. Answers are grounded in retrieved
sources and checked by a citation verifier.

**Study aid only. Not legal advice. Verify all citations and the current version of the law.**

## Features
- Research, Study (Socratic) and Draft modes
- Local legal database search (Chroma + NVIDIA embeddings)
- Consumer forum jurisdiction and limitation calculator
- Optional Indian Kanoon search (needs a token)
- Citation verifier with a verified badge and a sources panel

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Create a `.env` file:
```
NVIDIA_API_KEY=your_nvidia_key
NVIDIA_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b
NVIDIA_EMBED_MODEL=nvidia/nemotron-3.5-embed-1b
INDIAN_KANOON_TOKEN=optional
```

## Add legal documents
Put text PDFs or .txt files of statutes and judgments in `data/` (not included in this repo), then:
```bash
python ingest.py
```

## Run
```bash
python -m streamlit run frontend.py
```

## Files
- `frontend.py` - Streamlit UI
- `chatbot_backend.py` - LangGraph graph (agent, tools, verifier)
- `legal_tools.py` - legal search tools and calculator
- `ingest.py` - builds the vector database
