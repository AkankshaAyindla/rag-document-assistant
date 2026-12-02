"""Tests for the end-to-end RAG assistant and the mock LLM."""

from pathlib import Path

from rag_assistant.assistant import RAGAssistant, load_documents_from_dir
from rag_assistant.llm import MockLLM

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "docs"


def test_load_documents_from_dir() -> None:
    """The bundled synthetic docs load with titles from their first line."""
    docs = load_documents_from_dir(DATA_DIR)
    assert len(docs) == 4
    assert {d.doc_id for d in docs} == {
        "member-guide",
        "claims-handbook",
        "privacy-policy",
        "etl-runbook",
    }


def test_assistant_answers_with_citation() -> None:
    """A question about the Gold plan is answered with a citation."""
    assistant = RAGAssistant()
    assistant.ingest(load_documents_from_dir(DATA_DIR))
    result = assistant.ask("How much does the Gold plan cost per month?")
    assert "$480" in result.answer
    assert result.citations
    assert any("Member Guide" in c for c in result.citations)
    assert result.latency_ms > 0


def test_assistant_reports_empty_index() -> None:
    """Asking before ingest returns a clear message, not an error."""
    assistant = RAGAssistant()
    result = assistant.ask("Anything?")
    assert "No documents" in result.answer
    assert result.citations == []


def test_assistant_counts_docs_and_chunks() -> None:
    """Ingest returns the chunk count and updates the doc count."""
    assistant = RAGAssistant()
    docs = load_documents_from_dir(DATA_DIR)
    added = assistant.ingest(docs)
    assert added > 0
    assert assistant.doc_count == 4
    assert assistant.chunk_count == added


def test_mock_llm_says_when_it_does_not_know() -> None:
    """With no relevant context the mock LLM admits it, not invents."""
    llm = MockLLM()
    assert "could not find" in llm.generate("What is the capital of Mars?", []).lower()


def test_mock_llm_never_invents_without_context() -> None:
    """With unrelated chunks the mock LLM declines to answer."""
    from rag_assistant.chunking import Chunk

    chunk = Chunk(doc_id="x", title="X", page=1, chunk_index=0, text="Penguins eat fish.")
    answer = MockLLM().generate("What is the speed of light?", [chunk])
    assert "do not contain a direct answer" in answer
