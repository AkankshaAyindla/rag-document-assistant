"""Tests for TF-IDF retrieval and reranking."""

import pytest

from rag_assistant.chunking import Document, chunk_documents
from rag_assistant.retrieval import Retriever, keyword_overlap

DOCS = [
    Document(doc_id="cats", title="Cats", text="Cats sleep for long hours. Cats love warm sunny windowsills."),
    Document(doc_id="dogs", title="Dogs", text="Dogs need daily walks. Dogs enjoy fetching balls in the park."),
    Document(doc_id="birds", title="Birds", text="Birds migrate south in winter. Birds sing at dawn."),
]


@pytest.fixture(scope="module")
def retriever() -> Retriever:
    """A small retriever over three toy documents."""
    return Retriever(chunk_documents(DOCS))


def test_search_returns_relevant_chunk_first(retriever: Retriever) -> None:
    """A query about walks should surface the dog chunk first."""
    results = retriever.search("daily walks for dogs", top_k=2)
    assert results
    assert results[0].chunk.doc_id == "dogs"
    assert results[0].score > 0


def test_search_empty_query_returns_nothing(retriever: Retriever) -> None:
    """An empty query retrieves nothing."""
    assert retriever.search("   ") == []


def test_search_needs_chunks() -> None:
    """A retriever cannot be built over zero chunks."""
    with pytest.raises(ValueError):
        Retriever([])


def test_keyword_overlap() -> None:
    """Overlap is the fraction of query tokens found in the chunk."""
    assert keyword_overlap("cats sleep", "Cats sleep all day") == 1.0
    assert keyword_overlap("cats sleep", "Dogs bark") == 0.0
    assert keyword_overlap("cats sleep soundly", "Cats sleep") == 2 / 3


def test_rerank_prefers_exact_keyword_match(retriever: Retriever) -> None:
    """Reranking keeps the exact-match chunk on top for a keyword query."""
    results = retriever.search_with_rerank("birds migrate south", top_k=1)
    assert results[0].chunk.doc_id == "birds"
