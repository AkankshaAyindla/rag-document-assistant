"""LLM providers for answer generation.

The default provider is a mock that composes an extractive answer from
the retrieved chunks — no API key, no network, fully offline. Real
providers (OpenAI, Anthropic) are opt-in via the ``RAG_PROVIDER`` and
``OPENAI_API_KEY`` / ``ANTHROPIC_API_KEY`` environment variables and are
only called when explicitly configured.
"""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod

import httpx

from .chunking import Chunk

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def _word_matches(query_word: str, word: str) -> bool:
    """True if the words are equal, or one is a prefix of the other.

    Catches simple inflections (``start`` / ``starts``) without a stemmer.
    """
    if query_word == word:
        return True
    if len(query_word) < 4 or len(word) < 4:
        return False
    return query_word.startswith(word) or word.startswith(query_word)


def _is_junk_sentence(sentence: str) -> bool:
    """True for header/decorative lines that are not real sentences."""
    return "===" in sentence or "---" in sentence or len(sentence) < 10


def _sentences(text: str) -> list[str]:
    """Split ``text`` into sentences.

    Standalone header paragraphs (a single short line with no
    sentence-ending punctuation, e.g. ``Pipeline Overview``) are dropped
    first. Splitting happens only where sentence-ending punctuation is
    followed by a capital letter, so abbreviations like ``a.m.`` stay
    intact.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    body_paragraphs = [
        p
        for p in paragraphs
        if "\n" in p or len(p) >= 60 or re.search(r"[.!?]", p)
    ]
    cleaned = "\n\n".join(body_paragraphs)
    return [s.strip() for s in _SENTENCE_BOUNDARY.split(cleaned) if s.strip()]


class BaseLLM(ABC):
    """Interface every answer-generation provider implements."""

    @abstractmethod
    def generate(self, question: str, contexts: list[Chunk]) -> str:
        """Draft an answer to ``question`` grounded in ``contexts``."""


class MockLLM(BaseLLM):
    """Offline extractive provider: answers from retrieved sentences only.

    Picks the sentences from the retrieved chunks that share the most
    words with the question and stitches them together with citations.
    It never invents facts — if no retrieved sentence is relevant it
    says so.
    """

    def generate(self, question: str, contexts: list[Chunk]) -> str:
        if not contexts:
            return (
                "I could not find any relevant information in the indexed "
                "documents to answer this question."
            )
        query_words = set(re.findall(r"[a-z0-9]+", question.lower()))
        scored: list[tuple[float, str, Chunk]] = []
        for chunk in contexts:
            for sentence in _sentences(chunk.text):
                if _is_junk_sentence(sentence):
                    continue
                words = set(re.findall(r"[a-z0-9]+", sentence.lower()))
                shared = sum(
                    1
                    for qw in query_words
                    if any(_word_matches(qw, w) for w in words)
                )
                if shared:
                    scored.append((shared / max(len(query_words), 1), sentence.strip(), chunk))
        if not scored:
            return (
                "The retrieved documents do not contain a direct answer to "
                "this question. Please try rephrasing it."
            )
        scored.sort(key=lambda item: item[0], reverse=True)
        seen: set[str] = set()
        parts: list[str] = []
        for _, sentence, chunk in scored[:3]:
            if sentence in seen:
                continue
            seen.add(sentence)
            parts.append(f"{sentence} [{chunk.citation()}]")
        return " ".join(parts)


class OpenAILLM(BaseLLM):
    """OpenAI chat-completions provider (opt-in, env var only)."""

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.api_key = os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self.model = model

    def generate(self, question: str, contexts: list[Chunk]) -> str:
        context_text = "\n\n".join(
            f"[{c.citation()}] {c.text}" for c in contexts
        )
        prompt = (
            "Answer the question using ONLY the context below. "
            "Cite sources inline as [Title, p. N]. If the context does not "
            f"contain the answer, say so.\n\nContext:\n{context_text}\n\n"
            f"Question: {question}"
        )
        response = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "messages": [{"role": "user", "content": prompt}]},
            timeout=60.0,
        )
        response.raise_for_status()
        return str(response.json()["choices"][0]["message"]["content"])


class AnthropicLLM(BaseLLM):
    """Anthropic messages provider (opt-in, env var only)."""

    def __init__(self, model: str = "claude-sonnet-4-20250514") -> None:
        self.api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self.model = model

    def generate(self, question: str, contexts: list[Chunk]) -> str:
        context_text = "\n\n".join(
            f"[{c.citation()}] {c.text}" for c in contexts
        )
        prompt = (
            "Answer the question using ONLY the context below. "
            "Cite sources inline as [Title, p. N]. If the context does not "
            f"contain the answer, say so.\n\nContext:\n{context_text}\n\n"
            f"Question: {question}"
        )
        response = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            json={
                "model": self.model,
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=60.0,
        )
        response.raise_for_status()
        blocks = response.json()["content"]
        return "".join(block.get("text", "") for block in blocks)


def get_llm() -> BaseLLM:
    """Build the provider named by ``RAG_PROVIDER`` (default ``mock``)."""
    provider = os.environ.get("RAG_PROVIDER", "mock").lower()
    if provider == "mock":
        return MockLLM()
    if provider == "openai":
        return OpenAILLM()
    if provider == "anthropic":
        return AnthropicLLM()
    raise ValueError(f"Unknown RAG_PROVIDER: {provider!r} (use mock, openai, anthropic)")
