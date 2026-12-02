"""Evaluate the RAG pipeline on the bundled synthetic QA set.

Metrics:
- Retrieval recall@k: fraction of questions whose gold document appears
  in the top-k retrieved chunks.
- Answer accuracy: fraction of questions whose answer contains at least
  one of the expected answer keywords.
- Citation coverage: fraction of answers that cite at least one source.
- Mean latency in milliseconds.

Run:  python scripts/evaluate.py [--top-k 5]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_assistant.assistant import RAGAssistant, load_documents_from_dir  # noqa: E402


def run_evaluation(
    docs_dir: Path | None = None,
    qa_path: Path | None = None,
    top_k: int = 5,
) -> dict:
    """Run the QA evaluation and return a results dictionary."""
    docs_dir = docs_dir or ROOT / "data" / "docs"
    qa_path = qa_path or ROOT / "data" / "qa.json"

    assistant = RAGAssistant()
    assistant.ingest(load_documents_from_dir(docs_dir))
    qa_items = json.loads(qa_path.read_text(encoding="utf-8"))

    per_question: list[dict] = []
    for item in qa_items:
        started = time.perf_counter()
        result = assistant.ask(item["question"], top_k=top_k)
        latency_ms = (time.perf_counter() - started) * 1000

        retrieved_doc_ids = {sc.chunk.doc_id for sc in result.retrieved}
        recall_hit = item["gold_doc_id"] in retrieved_doc_ids
        answer_lower = result.answer.lower()
        keywords_hit = [
            kw for kw in item["expected_keywords"] if kw.lower() in answer_lower
        ]
        accuracy_hit = len(keywords_hit) > 0

        per_question.append(
            {
                "question": item["question"],
                "gold_doc_id": item["gold_doc_id"],
                "recall_at_k": recall_hit,
                "answer_correct": accuracy_hit,
                "keywords_found": keywords_hit,
                "citations": result.citations,
                "latency_ms": round(latency_ms, 1),
            }
        )

    total = len(per_question)
    return {
        "n_questions": total,
        "top_k": top_k,
        "documents_indexed": assistant.doc_count,
        "chunks_indexed": assistant.chunk_count,
        "retrieval_recall_at_k": round(
            sum(q["recall_at_k"] for q in per_question) / total, 3
        )
        if total
        else 0.0,
        "answer_accuracy": round(
            sum(q["answer_correct"] for q in per_question) / total, 3
        )
        if total
        else 0.0,
        "citation_coverage": round(
            sum(1 for q in per_question if q["citations"]) / total, 3
        )
        if total
        else 0.0,
        "mean_latency_ms": round(
            sum(q["latency_ms"] for q in per_question) / total, 1
        )
        if total
        else 0.0,
        "per_question": per_question,
    }


def main() -> int:
    """CLI entry point for the evaluation script."""
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", default=str(ROOT / "results" / "evaluation.json"))
    args = parser.parse_args()

    results = run_evaluation(top_k=args.top_k)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Questions:          {results['n_questions']}")
    print(f"Retrieval recall@{args.top_k}: {results['retrieval_recall_at_k']:.3f}")
    print(f"Answer accuracy:    {results['answer_accuracy']:.3f}")
    print(f"Citation coverage:  {results['citation_coverage']:.3f}")
    print(f"Mean latency:       {results['mean_latency_ms']} ms")
    print(f"Results written to: {output_path}")
    for q in results["per_question"]:
        mark = "✓" if q["recall_at_k"] and q["answer_correct"] else "✗"
        print(f"  {mark} {q['question']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
