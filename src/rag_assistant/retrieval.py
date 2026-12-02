"""Retrieval: TF-IDF search plus a lightweight keyword reranker.

The retriever is intentionally dependency-light (scikit-learn TF-IDF,
no embedding model download) so the whole project runs offline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .chunking import Chunk

_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class ScoredChunk:
    """A chunk together with its retrieval score (0.0–1.0)."""

    chunk: Chunk
    score: float


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def keyword_overlap(query: str, chunk_text: str) -> float:
    """Fraction of distinct query tokens that appear in ``chunk_text``."""
    query_tokens = _tokens(query)
    if not query_tokens:
        return 0.0
    return len(query_tokens & _tokens(chunk_text)) / len(query_tokens)


class Retriever:
    """TF-IDF retriever over a fixed set of chunks."""

    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("Retriever needs at least one chunk")
        self.chunks = chunks
        self._vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        self._matrix = self._vectorizer.fit_transform([c.text for c in chunks])

    def search(self, query: str, top_k: int = 5) -> list[ScoredChunk]:
        """Return the ``top_k`` chunks by TF-IDF cosine similarity."""
        if not query.strip():
            return []
        query_vec = self._vectorizer.transform([query])
        scores = np.asarray((self._matrix @ query_vec.T).todense()).ravel()
        ranked = np.argsort(scores)[::-1][: max(top_k, 0)]
        return [
            ScoredChunk(chunk=self.chunks[i], score=float(scores[i]))
            for i in ranked
            if scores[i] > 0
        ]

    def search_with_rerank(
        self, query: str, top_k: int = 5, fetch_k: int = 10, alpha: float = 0.7
    ) -> list[ScoredChunk]:
        """Retrieve ``fetch_k`` candidates, then rerank.

        Final score = ``alpha * tfidf_score + (1 - alpha) * keyword_overlap``.
        The keyword term rewards chunks that literally contain the question's
        words, which fixes TF-IDF's tendency to favour long, vaguely related
        chunks over short, exact ones.
        """
        candidates = self.search(query, top_k=fetch_k)
        reranked = [
            ScoredChunk(
                chunk=item.chunk,
                score=alpha * item.score
                + (1 - alpha) * keyword_overlap(query, item.chunk.text),
            )
            for item in candidates
        ]
        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k]
