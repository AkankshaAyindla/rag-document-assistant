"""Tests for the FastAPI service (in-process, via TestClient)."""

from fastapi.testclient import TestClient

from rag_assistant import api as api_module
from rag_assistant.assistant import RAGAssistant
from rag_assistant.llm import MockLLM

# Fresh assistant per test module so tests do not depend on startup state.
api_module.assistant = RAGAssistant(llm=MockLLM())
client = TestClient(api_module.app)


def test_health_reports_empty_index() -> None:
    """Health returns ok with zero documents before ingest."""
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["documents_indexed"] == 0


def test_ingest_then_ask() -> None:
    """Ingest a document, then ask a question grounded in it."""
    ingest = client.post(
        "/ingest",
        json={
            "documents": [
                {
                    "doc_id": "faq",
                    "title": "FAQ",
                    "text": "The office opens at 9 a.m. The office closes at 5 p.m.",
                }
            ]
        },
    )
    assert ingest.status_code == 200
    assert ingest.json()["chunks_added"] >= 1

    answer = client.post("/ask", json={"question": "When does the office open?"})
    assert answer.status_code == 200
    body = answer.json()
    assert "9 a.m." in body["answer"]
    assert body["citations"] == ["FAQ, p. 1"]
    assert body["retrieved"][0]["doc_id"] == "faq"


def test_ask_with_no_index_returns_400() -> None:
    """Asking with an empty index is a client error, not a crash."""
    api_module.assistant = RAGAssistant(llm=MockLLM())
    response = client.post("/ask", json={"question": "Hello?"})
    assert response.status_code == 400


def test_ask_rejects_empty_question() -> None:
    """FastAPI validation rejects an empty question (422)."""
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422
