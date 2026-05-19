# FirstAIApp — system architecture

Local **RAG** (Retrieval-Augmented Generation) over PDF study notes: **PyMuPDF** extracts text, **Ollama** produces embeddings and chat replies, **Chroma** stores vectors on disk.

---

## 1. System context

Who and what interacts with the system at runtime.

```mermaid
flowchart TB
  subgraph userLayer [User]
    Student[Student / learner]
  end

  subgraph appLayer [FirstAIApp on your PC]
    CLI[CLI scripts]
    RagPkg[rag_notes package]
    CLI --> RagPkg
  end

  subgraph dataLayer [Local data]
    PDFs["data/pdfs/*.pdf"]
    ChromaDB["data/chroma/ persistent store"]
  end

  subgraph ollamaLayer [Ollama daemon]
    EmbedAPI["/api/embeddings\nnomic-embed-text"]
    ChatAPI["/api/chat\nllama3.2"]
  end

  Student -->|"python -m rag_notes.ingest"| CLI
  Student -->|"python -m rag_notes.query"| CLI
  Student -->|"python -m rag_notes.check_env"| CLI

  RagPkg -->|read| PDFs
  RagPkg -->|read/write| ChromaDB
  RagPkg -->|HTTP 127.0.0.1:11434| EmbedAPI
  RagPkg -->|HTTP 127.0.0.1:11434| ChatAPI
```

| External system | Role |
|-----------------|------|
| **PDF files** | Source of truth for your notes (text layer required; scanned images need OCR). |
| **Ollama** | Local inference server: embedding vectors + chat completion. |
| **Chroma** | Embedded library; persists vectors + documents under `data/chroma/`. |

---

## 2. Logical layers

```mermaid
flowchart TB
  subgraph entry [Entry points CLI]
    check_env[check_env.py]
    ingest[ingest.py]
    query[query.py]
  end

  subgraph core [Domain pipeline]
    pdf_loader[pdf_loader.py]
    chunking[chunking.py]
    store[store.py]
  end

  subgraph integration [Integrations]
    ollama_client[ollama_client.py]
    config[config.py]
  end

  subgraph external [External runtimes]
    PyMuPDF[PyMuPDF fitz]
    ChromaLib[ChromaDB library]
    OllamaHTTP[Ollama HTTP API]
  end

  ingest --> pdf_loader --> chunking --> ollama_client --> store
  query --> store
  query --> ollama_client
  check_env --> ollama_client

  config -.->|paths and defaults| ingest
  config -.->|paths and defaults| query
  config -.->|OLLAMA_HOST models| ollama_client

  pdf_loader --> PyMuPDF
  store --> ChromaLib
  ollama_client --> OllamaHTTP
```

---

## 3. Module map

| Module | Responsibility |
|--------|----------------|
| [`config.py`](rag_notes/config.py) | Paths (`data/pdfs`, `data/chroma`), Ollama host/models, chunk size, top-k. |
| [`pdf_loader.py`](rag_notes/pdf_loader.py) | Open PDFs → `PageSpan` (text, page number, source path). |
| [`chunking.py`](rag_notes/chunking.py) | Split pages into overlapping `TextChunk` with stable `chunk_id`. |
| [`ollama_client.py`](rag_notes/ollama_client.py) | `embed_texts`, `chat`, `check_models` via httpx. |
| [`store.py`](rag_notes/store.py) | Chroma persistent client, collection lifecycle, batched `add`. |
| [`ingest.py`](rag_notes/ingest.py) | Offline pipeline: PDFs → index. |
| [`query.py`](rag_notes/query.py) | Online pipeline: question → retrieve → generate. |
| [`check_env.py`](rag_notes/check_env.py) | Preflight: Ollama up + models pulled. |

```mermaid
flowchart LR
  config[config]

  pdf_loader[pdf_loader]
  chunking[chunking]
  ollama[ollama_client]
  store[store]

  ingest[ingest]
  query[query]
  check[check_env]

  ingest --> pdf_loader --> chunking --> ollama --> store
  query --> store
  query --> ollama
  check --> ollama
  ingest --> config
  query --> config
  check --> config
```

---

## 4. Ingest pipeline (offline)

Run when PDFs change: `python -m rag_notes.ingest`

Default behavior: **rebuild** collection (delete + recreate). Use `--append` only for new chunk IDs.

```mermaid
sequenceDiagram
  participant User
  participant Ingest as ingest.py
  participant PDF as pdf_loader
  participant Chunk as chunking
  participant Ollama as Ollama embeddings
  participant Chroma as Chroma store

  User->>Ingest: run ingest
  Ingest->>PDF: load_pdf_folder data/pdfs
  PDF-->>Ingest: list PageSpan per page

  Ingest->>Chunk: chunk_page_spans size overlap
  Chunk-->>Ingest: list TextChunk with metadata

  loop each chunk text
    Ingest->>Ollama: POST /api/embeddings
    Ollama-->>Ingest: float vector
  end

  Ingest->>Chroma: reset_collection unless append
  Ingest->>Chroma: add ids documents embeddings metadatas
  Chroma-->>Ingest: persisted under data/chroma
  Ingest-->>User: chunk counts per file
```

```mermaid
flowchart LR
  A[PDF files] --> B[extract_pages per file]
  B --> C[PageSpan text page source]
  C --> D[chunk with overlap]
  D --> E[TextChunk + chunk_id]
  E --> F[Ollama embed each chunk]
  F --> G[Chroma collection study_notes]
```

**Chunk ID format:** `{absolute_path}#p{page}#{n}` — used as Chroma document id.

---

## 5. Query pipeline (online)

Run per question: `python -m rag_notes.query "..."`

```mermaid
sequenceDiagram
  participant User
  participant Query as query.py
  participant Ollama as Ollama
  participant Chroma as Chroma
  participant LLM as Ollama chat

  User->>Query: question + optional flags
  Query->>Ollama: embed question
  Ollama-->>Query: query vector

  Query->>Chroma: query top_k cosine
  Chroma-->>Query: documents metadatas distances

  Query->>Query: build context from snippets
  Query->>LLM: POST /api/chat system + user prompt
  LLM-->>Query: answer text

  Query-->>User: retrieval log + answer
```

```mermaid
flowchart TB
  Q[User question] --> QE[Embed question]
  QE --> VS[Vector similarity search in Chroma]
  VS --> TK[Top-k chunks + distances]
  TK --> CTX[Format context blocks]
  CTX --> PROMPT[System prompt + context + question]
  PROMPT --> GEN[Ollama chat model]
  GEN --> A[Answer printed to terminal]
```

**Prompt structure (conceptual):**

- **System:** answer only from context; admit ignorance if missing.
- **User:** `Context from notes:` + retrieved snippets + `Question:` + user text.

---

## 6. Data model in Chroma

Collection name (default): `study_notes`  
Space: **cosine** similarity (configured in `store.py`).

```mermaid
erDiagram
  COLLECTION ||--o{ DOCUMENT : contains
  DOCUMENT {
    string id "chunk_id"
    string document "chunk text"
    float_array embedding "from Ollama"
    string source "PDF path"
    int page "1-based page"
    string chunk_id "duplicate in metadata"
  }
```

| Field | Source | Used for |
|-------|--------|----------|
| `id` | `TextChunk.chunk_id` | Unique key; rebuild replaces collection. |
| `document` | Chunk text | Returned at query time as context. |
| `embedding` | Ollama `nomic-embed-text` | Similarity search vs question embedding. |
| `metadata.source` | PDF path | Logging / citations in CLI output. |
| `metadata.page` | Page number | Logging / citations. |

On disk: `data/chroma/` (SQLite + binary index files managed by Chroma; do not edit by hand).

---

## 7. Configuration and environment

```mermaid
flowchart LR
  subgraph env [Environment variables]
    HOST[OLLAMA_HOST]
    EMB[OLLAMA_EMBED_MODEL]
    CHAT[OLLAMA_CHAT_MODEL]
  end

  subgraph defaults [config.py defaults]
    PD[data/pdfs]
    CH[data/chroma]
    CS[chunk_size 900]
    OV[overlap 120]
    K[top_k 5]
  end

  env --> ollama_client
  defaults --> ingest
  defaults --> query
```

| Variable | Default | Effect |
|----------|---------|--------|
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | All Ollama HTTP calls |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Ingest + query embedding |
| `OLLAMA_CHAT_MODEL` | `llama3.2` | Answer generation |

CLI flags override chunk size, overlap, top-k, and paths without code changes.

---

## 8. Deployment view (single machine)

Everything runs on one Windows PC; no cloud API required for the core loop.

```mermaid
flowchart TB
  subgraph machine [Your computer]
    Python[Python 3.11+ venv]
    App[FirstAIApp rag_notes]
    OllamaProc[Ollama process :11434]
    Disk[(Disk)]
    Python --> App
    App --> OllamaProc
    App --> Disk
    Disk --> PDFDir[data/pdfs]
    Disk --> ChromaDir[data/chroma]
  end
```

**Typical workflow**

1. `check_env` — Ollama running, models present.  
2. Copy PDFs → `data/pdfs/`.  
3. `ingest` — build vector index.  
4. `query` — ask questions; use `--show-context` to debug retrieval.

---

## 9. Failure modes (architecture-relevant)

| Symptom | Layer | Cause |
|---------|-------|--------|
| `check_env` connection refused | Ollama | Daemon not running or wrong `OLLAMA_HOST`. |
| Ingest: no text | PDF | Scanned PDF without OCR. |
| Weak / wrong answers | Retrieval | Bad chunk size, wrong k, or embedding model changed after ingest. |
| Confident wrong answers | Generation | LLM ignored context; inspect `--show-context` distances. |

Re-ingest after changing **embedding model** or major chunk settings so vectors stay consistent.

---

## 10. Future extensions (not implemented)

Planned in the learning roadmap; would attach as new modules or branches:

```mermaid
flowchart LR
  Current[Current RAG] --> Hybrid[Hybrid BM25 + vector]
  Current --> Rerank[Re-ranker model]
  Current --> UI[Streamlit or web UI]
  Current --> OCR[OCR pipeline for scans]
  Current --> FT[Fine-tuning track separate]
```

See [CONCEPTS.md](CONCEPTS.md) for vocabulary and tuning, [README.md](README.md) for commands.
