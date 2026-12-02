"""FastAPI service for the RAG document assistant.

Endpoints:
- ``GET  /health`` — liveness plus index stats.
- ``POST /ingest`` — add documents (``{doc_id, title, text}``) to the index.
- ``POST /ask``    — ask a question; returns the answer with citations.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .assistant import RAGAssistant, load_documents_from_dir
from .chunking import Document
from .llm import get_llm

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "docs"

assistant = RAGAssistant()


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001
    """Index the bundled synthetic docs on startup (if present)."""
    if DATA_DIR.exists():
        assistant.ingest(load_documents_from_dir(DATA_DIR))
    yield


app = FastAPI(title="RAG Document Assistant", lifespan=lifespan)


class IngestDocument(BaseModel):
    """One document to add to the index."""

    doc_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)


class IngestRequest(BaseModel):
    """Payload for ``POST /ingest``."""

    documents: list[IngestDocument]


class AskRequest(BaseModel):
    """Payload for ``POST /ask``."""

    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=10)


class Citation(BaseModel):
    """One retrieved chunk, with its citation and score."""

    doc_id: str
    title: str
    page: int
    chunk_index: int
    score: float
    text: str


class AskResponse(BaseModel):
    """Response for ``POST /ask``."""

    question: str
    answer: str
    citations: list[str]
    retrieved: list[Citation]
    latency_ms: float


@app.get("/health")
def health() -> dict:
    """Liveness check with index statistics."""
    return {
        "status": "ok",
        "documents_indexed": assistant.doc_count,
        "chunks_indexed": assistant.chunk_count,
    }


@app.post("/ingest")
def ingest(request: IngestRequest) -> dict:
    """Chunk and index the supplied documents."""
    docs = [
        Document(doc_id=d.doc_id, title=d.title, text=d.text) for d in request.documents
    ]
    added = assistant.ingest(docs)
    return {
        "documents_added": len(docs),
        "chunks_added": added,
        "total_chunks": assistant.chunk_count,
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Answer a question from the indexed documents, with citations."""
    if assistant.chunk_count == 0:
        raise HTTPException(status_code=400, detail="No documents indexed yet.")
    result = assistant.ask(request.question, top_k=request.top_k)
    return AskResponse(
        question=result.question,
        answer=result.answer,
        citations=result.citations,
        retrieved=[
            Citation(
                doc_id=item.chunk.doc_id,
                title=item.chunk.title,
                page=item.chunk.page,
                chunk_index=item.chunk.chunk_index,
                score=round(item.score, 4),
                text=item.chunk.text,
            )
            for item in result.retrieved
        ],
        latency_ms=round(result.latency_ms, 2),
    )


def build_app(llm_provider: str | None = None) -> FastAPI:
    """Build the app, optionally swapping the LLM provider (used in tests)."""
    global assistant  # noqa: PLW0603
    if llm_provider is not None:
        import os

        os.environ["RAG_PROVIDER"] = llm_provider
    assistant = RAGAssistant(llm=get_llm())
    return app
