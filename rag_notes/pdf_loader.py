from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import fitz  # pymupdf


@dataclass(frozen=True)
class PageSpan:
    text: str
    page: int
    source: str


def extract_pages(pdf_path: Path) -> list[PageSpan]:
    doc = fitz.open(pdf_path)
    spans: list[PageSpan] = []
    try:
        for i in range(doc.page_count):
            page = doc.load_page(i)
            text = page.get_text("text") or ""
            text = text.strip()
            if text:
                spans.append(PageSpan(text=text, page=i + 1, source=str(pdf_path.resolve())))
    finally:
        doc.close()
    return spans


def load_pdf_folder(pdf_dir: Path) -> list[PageSpan]:
    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"Not a directory: {pdf_dir}")
    spans: list[PageSpan] = []
    for path in sorted(pdf_dir.glob("*.pdf")):
        spans.extend(extract_pages(path))
    return spans
