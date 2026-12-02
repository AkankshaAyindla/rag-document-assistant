"""Tests for document chunking."""

import pytest

from rag_assistant.chunking import Document, chunk_document, chunk_text, split_pages


def test_split_pages_tracks_page_numbers() -> None:
    """Text before the first marker is page 1; markers switch the page."""
    text = "Intro text.\n\n--- PAGE 2 ---\n\nSecond page text."
    pages = split_pages(text)
    assert pages == [(1, "Intro text."), (2, "Second page text.")]


def test_chunk_text_respects_max_chars() -> None:
    """No chunk exceeds ``max_chars``."""
    text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(5))
    chunks = chunk_text(text, max_chars=200, overlap=0)
    assert chunks
    assert all(len(c) <= 200 for c in chunks)


def test_chunk_text_overlap_shares_content() -> None:
    """Consecutive chunks share an overlap tail."""
    text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(3))
    chunks = chunk_text(text, max_chars=200, overlap=50)
    assert len(chunks) >= 2
    assert chunks[1].startswith(chunks[0][-50:])


def test_chunk_text_rejects_bad_params() -> None:
    """Invalid ``max_chars`` / ``overlap`` raise ValueError."""
    with pytest.raises(ValueError):
        chunk_text("hello", max_chars=0)
    with pytest.raises(ValueError):
        chunk_text("hello", max_chars=100, overlap=100)


def test_chunk_document_keeps_citations() -> None:
    """Chunks carry the document id, title, and page."""
    doc = Document(
        doc_id="guide",
        title="Member Guide",
        text="First page.\n\n--- PAGE 2 ---\n\nSecond page.",
    )
    chunks = chunk_document(doc)
    assert {c.page for c in chunks} == {1, 2}
    assert all(c.doc_id == "guide" and c.title == "Member Guide" for c in chunks)
    assert chunks[0].citation() == "Member Guide, p. 1"
