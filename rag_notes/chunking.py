from __future__ import annotations

from dataclasses import dataclass

from rag_notes.pdf_loader import PageSpan


@dataclass(frozen=True)
class TextChunk:
    text: str
    page: int
    source: str
    chunk_id: str


def chunk_page_spans(
    spans: list[PageSpan],
    chunk_size: int,
    chunk_overlap: int,
) -> list[TextChunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    chunks: list[TextChunk] = []
    for span in spans:
        full = " ".join(span.text.split())
        if not full:
            continue
        start = 0
        n = 0
        while start < len(full):
            end = min(len(full), start + chunk_size)
            piece = full[start:end].strip()
            if piece:
                cid = f"{span.source}#p{span.page}#{n}"
                chunks.append(TextChunk(text=piece, page=span.page, source=span.source, chunk_id=cid))
                n += 1
            if end >= len(full):
                break
            start = end - chunk_overlap
    return chunks
