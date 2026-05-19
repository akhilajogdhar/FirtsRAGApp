"""Retrieve top-k chunks and answer with a local Ollama chat model."""

from __future__ import annotations

import argparse
import sys

import httpx

from rag_notes.config import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_TOP_K,
)
from rag_notes.ollama_client import chat, embed_texts
from rag_notes.store import get_collection

SYSTEM_PROMPT = """You are a study assistant. Answer using ONLY the provided context from the user's notes.
If the context does not contain enough information, say you do not know and suggest what to look up.
Quote or paraphrase closely from the context when possible."""


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask questions over ingested PDF notes (RAG).")
    parser.add_argument("question", nargs="?", default="", help="Question text")
    parser.add_argument("-q", "--query", dest="query_flag", type=str, default="", help="Question text (alternative)")
    parser.add_argument("--chroma-dir", type=str, default=str(DEFAULT_CHROMA_DIR))
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--show-context", action="store_true", help="Print retrieved chunks and distances.")
    args = parser.parse_args()

    question = (args.question or args.query_flag).strip()
    if not question:
        print("Usage: python -m rag_notes.query \"Your question\"  (or use -q \"...\")", file=sys.stderr)
        return 2

    coll = get_collection(args.chroma_dir, args.collection)
    with httpx.Client() as client:
        q_emb = embed_texts(client, [question])[0]
        res = coll.query(query_embeddings=[q_emb], n_results=args.top_k, include=["documents", "metadatas", "distances"])

    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]

    print("--- Retrieval ---")
    for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
        src = meta.get("source", "?") if isinstance(meta, dict) else "?"
        page = meta.get("page", "?") if isinstance(meta, dict) else "?"
        print(f"[{i}] distance={dist!r}  source={src}  page={page}")
        if args.show_context:
            preview = (doc or "").replace("\n", " ").strip()
            print(f"    {preview[:500]}{'…' if len(preview) > 500 else ''}")

    context_blocks = []
    for i, doc in enumerate(docs, start=1):
        context_blocks.append(f"### Snippet {i}\n{doc}")
    context = "\n\n".join(context_blocks)

    user_content = f"Context from notes:\n{context}\n\nQuestion:\n{question}\n"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    with httpx.Client() as client:
        answer = chat(client, messages)

    print("\n--- Answer ---")
    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
