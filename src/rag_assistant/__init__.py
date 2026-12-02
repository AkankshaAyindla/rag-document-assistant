"""RAG document assistant: chunking, TF-IDF retrieval + reranking, and
grounded Q&A with citations — offline by default (mock LLM)."""

from .assistant import Answer, RAGAssistant, load_documents_from_dir
from .chunking import Chunk, Document, chunk_document, chunk_documents
from .llm import AnthropicLLM, MockLLM, OpenAILLM, get_llm
from .retrieval import Retriever, ScoredChunk, keyword_overlap

__all__ = [
    "Answer",
    "AnthropicLLM",
    "Chunk",
    "Document",
    "MockLLM",
    "OpenAILLM",
    "RAGAssistant",
    "Retriever",
    "ScoredChunk",
    "chunk_document",
    "chunk_documents",
    "get_llm",
    "keyword_overlap",
    "load_documents_from_dir",
]

__version__ = "0.1.0"
