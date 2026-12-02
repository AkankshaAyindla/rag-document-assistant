"""Chunking for the RAG document assistant.

Splits plain-text documents into overlapping chunks and tracks the
source page of every chunk so answers can cite ``(document, page)``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

PAGE_MARKER = re.compile(r"^---\s*PAGE\s+(\d+)\s*---\s*$", re.IGNORECASE | re.MULTILINE)


@dataclass(frozen=True)
class Document:
    """A single source document."""

    doc_id: str
    title: str
    text: str
    source: str = ""


@dataclass(frozen=True)
class Chunk:
    """One retrievable piece of a document, with its citation metadata."""

    doc_id: str
    title: str
    page: int
    chunk_index: int
    text: str

    def citation(self) -> str:
        """Return a short human-readable citation, e.g. ``Guide, p. 2``."""
        return f"{self.title}, p. {self.page}"


def split_pages(text: str) -> list[tuple[int, str]]:
    """Split ``text`` on ``--- PAGE N ---`` markers.

    Returns a list of ``(page_number, page_text)`` pairs. Text before the
    first marker is treated as page 1.
    """
    pages: list[tuple[int, str]] = []
    current_page = 1
    current_lines: list[str] = []
    for line in text.splitlines():
        match = PAGE_MARKER.match(line.strip())
        if match:
            pages.append((current_page, "\n".join(current_lines)))
            current_page = int(match.group(1))
            current_lines = []
        else:
            current_lines.append(line)
    pages.append((current_page, "\n".join(current_lines)))
    return [(page, body.strip()) for page, body in pages if body.strip()]


def chunk_text(text: str, max_chars: int = 800, overlap: int = 100) -> list[str]:
    """Split ``text`` into chunks of at most ``max_chars`` characters.

    Paragraphs are kept whole where possible; a single paragraph longer
    than ``max_chars`` is hard-split. Consecutive chunks share an
    ``overlap``-character tail so facts near a boundary are not lost.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap must be >= 0 and < max_chars")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current:
            chunks.append(current)
            current = ""

    for para in paragraphs:
        # Hard-split an oversized paragraph, flushing any pending chunk first
        # so chunks stay in document order.
        while len(para) > max_chars:
            flush()
            chunks.append(para[:max_chars])
            para = para[max_chars:]
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            flush()
            current = para
    flush()

    if overlap == 0:
        return chunks

    overlapped: list[str] = []
    for i, chunk in enumerate(chunks):
        if i == 0:
            overlapped.append(chunk)
        else:
            tail = chunks[i - 1][-overlap:]
            overlapped.append(f"{tail}\n\n{chunk}" if tail not in chunk else chunk)
    return overlapped


def chunk_document(doc: Document, max_chars: int = 800, overlap: int = 100) -> list[Chunk]:
    """Chunk a :class:`Document`, preserving page numbers."""
    chunks: list[Chunk] = []
    index = 0
    for page, page_text in split_pages(doc.text):
        for piece in chunk_text(page_text, max_chars=max_chars, overlap=overlap):
            chunks.append(
                Chunk(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    page=page,
                    chunk_index=index,
                    text=piece,
                )
            )
            index += 1
    return chunks


def chunk_documents(
    docs: list[Document], max_chars: int = 800, overlap: int = 100
) -> list[Chunk]:
    """Chunk every document in ``docs``."""
    all_chunks: list[Chunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, max_chars=max_chars, overlap=overlap))
    return all_chunks
