"""Command-line interface for the RAG document assistant.

Usage:
    python -m rag_assistant.cli ask "What is the claims deadline?"
    python -m rag_assistant.cli ingest data/docs
    python -m rag_assistant.cli serve
    python -m rag_assistant.cli evaluate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .assistant import RAGAssistant, load_documents_from_dir
from .llm import get_llm

DEFAULT_DOCS_DIR = Path(__file__).resolve().parents[2] / "data" / "docs"


def _build_assistant(docs_dir: Path) -> RAGAssistant:
    assistant = RAGAssistant(llm=get_llm())
    docs = load_documents_from_dir(docs_dir)
    assistant.ingest(docs)
    print(f"Indexed {assistant.doc_count} documents, {assistant.chunk_count} chunks.")
    return assistant


def cmd_ask(args: argparse.Namespace) -> int:
    """Ask one question and print the answer with citations."""
    assistant = _build_assistant(Path(args.docs_dir))
    result = assistant.ask(args.question, top_k=args.top_k)
    print(f"\nQ: {result.question}\n")
    print(f"A: {result.answer}\n")
    print("Sources:")
    for citation in result.citations:
        print(f"  - {citation}")
    print(f"\n({result.latency_ms:.1f} ms)")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    """Index a directory of documents and report the chunk count."""
    assistant = RAGAssistant(llm=get_llm())
    added = assistant.ingest(load_documents_from_dir(Path(args.docs_dir)))
    print(f"Ingested {assistant.doc_count} documents -> {added} chunks.")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Start the FastAPI server."""
    import uvicorn

    uvicorn.run(
        "rag_assistant.api:app",
        host=args.host,
        port=args.port,
        reload=False,
    )
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """Run the synthetic QA evaluation and print the results."""
    from scripts.evaluate import run_evaluation  # local import: script, not package

    results = run_evaluation(
        docs_dir=Path(args.docs_dir),
        qa_path=Path(args.qa_path),
        top_k=args.top_k,
    )
    print(json.dumps(results, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        prog="rag-assistant",
        description="RAG document Q&A: ask questions grounded in your documents.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Ask a question about the indexed documents.")
    ask.add_argument("question", help="The question to answer.")
    ask.add_argument("--docs-dir", default=str(DEFAULT_DOCS_DIR))
    ask.add_argument("--top-k", type=int, default=5)
    ask.set_defaults(func=cmd_ask)

    ingest = sub.add_parser("ingest", help="Index a directory of documents.")
    ingest.add_argument("docs_dir", nargs="?", default=str(DEFAULT_DOCS_DIR))
    ingest.set_defaults(func=cmd_ingest)

    serve = sub.add_parser("serve", help="Start the FastAPI server.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=cmd_serve)

    evaluate = sub.add_parser("evaluate", help="Run the QA-set evaluation.")
    evaluate.add_argument("--docs-dir", default=str(DEFAULT_DOCS_DIR))
    evaluate.add_argument(
        "--qa-path",
        default=str(Path(__file__).resolve().parents[2] / "data" / "qa.json"),
    )
    evaluate.add_argument("--top-k", type=int, default=5)
    evaluate.set_defaults(func=cmd_evaluate)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
