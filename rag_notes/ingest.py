"""Embed PDF chunks and store them in a local Chroma database."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import httpx

from rag_notes.chunking import chunk_page_spans
from rag_notes.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_PDFS_DIR,
)
from rag_notes.ollama_client import embed_texts
from rag_notes.pdf_loader import load_pdf_folder
from rag_notes.store import add_chunks, get_collection, reset_collection


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest PDFs into Chroma (Ollama embeddings).")
    parser.add_argument("--pdfs-dir", type=str, default=str(DEFAULT_PDFS_DIR))
    parser.add_argument("--chroma-dir", type=str, default=str(DEFAULT_CHROMA_DIR))
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    parser.add_argument(
        "--append",
        action="store_true",
        help="Add to an existing collection without deleting it first (fails if chunk ids already exist).",
    )
    args = parser.parse_args()

    pdf_dir = Path(args.pdfs_dir)
    spans = load_pdf_folder(pdf_dir)
    if not spans:
        print(
            f"No text extracted from PDFs in {pdf_dir}. "
            "Add .pdf files, or use OCR if they are scanned images.",
            file=sys.stderr,
        )
        return 2

    chunks = chunk_page_spans(spans, args.chunk_size, args.overlap)
    if not chunks:
        print("No chunks produced (empty text after extraction?).", file=sys.stderr)
        return 2

    by_source: dict[str, int] = defaultdict(int)
    for c in chunks:
        by_source[c.source] += 1
    print(f"Chunks: {len(chunks)} across {len(by_source)} file(s)")
    for src, n in sorted(by_source.items()):
        print(f"  {n:4d}  {src}")

    texts = [c.text for c in chunks]
    with httpx.Client() as client:
        embeddings = embed_texts(client, texts)

    coll = get_collection(args.chroma_dir, args.collection) if args.append else reset_collection(
        args.chroma_dir, args.collection
    )

    ids = [c.chunk_id for c in chunks]
    metadatas = [{"source": c.source, "page": c.page, "chunk_id": c.chunk_id} for c in chunks]
    add_chunks(coll, ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
    mode = "appended to" if args.append else "rebuilt"
    print(f"Indexed ({mode}) Chroma path={args.chroma_dir!r} collection={args.collection!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
