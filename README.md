# FirstAIApp — local RAG on PDF study notes

Stack: **Python**, **PyMuPDF** (PDF text), **Ollama** (embeddings + chat), **Chroma** (on-disk vector store).

## Prerequisites

1. [Python 3.11+](https://www.python.org/downloads/) (tested with 3.13 on Windows; Chroma is pinned to **1.5.9** so a C++ compiler is not required for install)
2. [Ollama](https://ollama.com/) running locally

Pull models (names can be adjusted via env vars):

```powershell
ollama pull nomic-embed-text
ollama pull llama3.2
```

## Setup

From this folder (`FirstAIApp`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m rag_notes.check_env
```

`check_env` should report both models as `ok`. Exit code `2` means a model is missing (`ollama pull …`).

## Usage

1. Copy your study PDFs into `data\pdfs\`.
2. Build the index (rebuilds the collection each run unless you pass `--append`):

```powershell
python -m rag_notes.ingest
```

3. Ask a question:

```powershell
python -m rag_notes.query "What is the main idea of chapter 2?"
```

Show retrieved text snippets:

```powershell
python -m rag_notes.query "Your question" --show-context
```

## Environment variables

| Variable | Default | Purpose |
|----------|---------|--------|
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama base URL |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `OLLAMA_CHAT_MODEL` | `llama3.2` | Chat model |

## Learn the ideas

See [CONCEPTS.md](CONCEPTS.md) for RAG vocabulary and tuning notes.

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for full system diagrams (context, ingest, query, data model, and modules).
