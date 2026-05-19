# RAG concepts (local notes tutor)

## RAG vs fine-tuning

- **RAG (Retrieval-Augmented Generation)** keeps the LLM weights fixed. You store your notes as **chunks + embeddings** in a **vector database**. At question time you **retrieve** the most relevant chunks and **paste them into the prompt** as context. The model **generates** an answer conditioned on that context.
- **Fine-tuning / training** updates model weights using a dataset of examples. It is a different tool: higher cost, slower iteration, and not the default way to “use my PDFs” for Q&A.

For study notes, RAG is usually the right first architecture.

## Embeddings

An **embedding model** maps text to a fixed-length vector of floats. Similar meaning tends to produce vectors that are **close** under cosine similarity (or dot product, depending on setup). Your question and a relevant paragraph should land near each other in this space.

## Chunking

LLMs and embedding models work on limited spans of text. Long PDFs are split into **chunks** (e.g. 800 characters) with **overlap** (e.g. 120 characters) so ideas that span a boundary still appear whole in at least one chunk.

## Vector database

A **vector store** saves:

- the chunk text (or a reference to it),
- its embedding vector,
- **metadata** (source file, page, chunk id).

At query time it performs **similarity search** (often approximate) to return the top-k nearest chunks to the question embedding.

## Retrieval and augmentation

1. Embed the user question.
2. **Retrieve** top-k chunks from the store.
3. **Augment** the prompt: system rules + “Context:” + chunks + “Question:”.
4. **Generate** with the chat model.

That is the full RAG loop.

## Hallucinations and limits

RAG **reduces** guessing but does not guarantee truth. If retrieval misses the right chunk, the model may still answer confidently. Always inspect retrieved chunks while you are learning.

## Scanned PDFs

If a PDF is only images (no text layer), extractors return almost nothing. You need **OCR** (a separate pipeline).

## Glossary

| Term | Meaning |
|------|--------|
| Chunk | A small slice of your notes used as one retrieval unit. |
| Embedding | Vector representation of text for similarity search. |
| Top-k | Number of chunks retrieved for each question. |
| Vector DB | Database optimized for nearest-neighbor search over embeddings. |
| Metadata | Extra fields stored with each chunk (e.g. page number). |

## Tuning and failure modes (hands-on)

- **Chunk size**: Larger chunks keep more local context but blur many topics into one vector; smaller chunks retrieve more precisely but may miss definitions split across chunks. Try 600–1200 characters.
- **Overlap**: Increase overlap (e.g. 80–200) if answers often miss the sentence right on a chunk boundary.
- **Top-k**: Higher k brings more evidence (and noise); lower k is sharper. Try 3–8. Watch printed distances: if the best match is weak, the model may hallucinate—say “I don’t know” when context is empty or irrelevant.
- **Scanned PDFs**: If retrieval always returns garbage, check whether `pdftotext`-style extraction is empty; you may need OCR.
- **Models**: Mismatched embedding models between ingest and query breaks retrieval—always use the same `OLLAMA_EMBED_MODEL` for indexing and questions.

CLI flags map to these knobs: `python -m rag_notes.ingest --chunk-size … --overlap …` and `python -m rag_notes.query --top-k …`.
