"""The RAG pipeline: ingest documents, retrieve, rerank, answer."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import Chunk, Document, chunk_documents
from .llm import BaseLLM, MockLLM
from .retrieval import Retriever, ScoredChunk


@dataclass
class Answer:
    """A grounded answer plus its evidence."""

    question: str
    answer: str
    citations: list[str]
    retrieved: list[ScoredChunk] = field(default_factory=list)
    latency_ms: float = 0.0


def load_documents_from_dir(directory: str | Path) -> list[Document]:
    """Load every ``.txt`` / ``.md`` file in ``directory`` as a Document.

    The file stem becomes the ``doc_id``; the first non-empty line becomes
    the title.
    """
    docs: list[Document] = []
    for path in sorted(Path(directory).glob("*")):
        if path.suffix.lower() not in {".txt", ".md"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        title = lines[0].lstrip("# ").strip() if lines else path.stem
        # Drop the "(SYNTHETIC DEMO DATA)" marker from citation titles.
        title = re.sub(r"\s*\(SYNTHETIC DEMO DATA\)\s*$", "", title)
        docs.append(Document(doc_id=path.stem, title=title, text=text, source=str(path)))
    return docs


class RAGAssistant:
    """End-to-end RAG: chunk -> TF-IDF retrieve -> rerank -> generate."""

    def __init__(self, llm: BaseLLM | None = None) -> None:
        self.llm: BaseLLM = llm or MockLLM()
        self._chunks: list[Chunk] = []
        self._retriever: Retriever | None = None

    @property
    def chunk_count(self) -> int:
        """Number of chunks currently indexed."""
        return len(self._chunks)

    @property
    def doc_count(self) -> int:
        """Number of distinct documents currently indexed."""
        return len({c.doc_id for c in self._chunks})

    def ingest(self, docs: list[Document]) -> int:
        """Chunk and index ``docs``. Returns the number of chunks added."""
        new_chunks = chunk_documents(docs)
        self._chunks.extend(new_chunks)
        if new_chunks:
            self._retriever = Retriever(self._chunks)
        return len(new_chunks)

    def ask(self, question: str, top_k: int = 5) -> Answer:
        """Answer ``question`` from the indexed documents."""
        started = time.perf_counter()
        if self._retriever is None:
            return Answer(
                question=question,
                answer="No documents have been ingested yet.",
                citations=[],
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        retrieved = self._retriever.search_with_rerank(question, top_k=top_k)
        contexts = [item.chunk for item in retrieved]
        answer_text = self.llm.generate(question, contexts)
        citations = list(dict.fromkeys(c.citation() for c in contexts))
        return Answer(
            question=question,
            answer=answer_text,
            citations=citations,
            retrieved=retrieved,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
