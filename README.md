# RAG Document Assistant

Ask questions about a set of documents and get answers grounded in the
text — with citations to the exact source document and page. Runs fully
offline out of the box: chunking, TF-IDF retrieval + reranking, and a
mock LLM that composes extractive answers from retrieved sentences only.
Real OpenAI / Claude providers are opt-in via environment variables.

> **All demo data is synthetic.** The documents in `data/docs/` describe a
> fictional health plan, claims process, privacy policy, and ETL pipeline.
> No real company, person, or policy is represented, and no metrics here
> are anything but measured results on the bundled demo set (see
> [Measured results](#measured-results)).

## Why this matters in 2026

Retrieval-augmented generation is how most production LLM features
actually ship: a model is only as trustworthy as the documents behind
it. The hard parts are not the model call — they are **chunking that
preserves citations, retrieval that finds the right passage, and
evaluation that proves the answers are grounded**. This project is a
small, honest implementation of exactly that pipeline: no vector
database, no embedding download, no API key required, and every answer
traceable to a `(document, page)` citation.

## Architecture

![Architecture diagram](docs/architecture.svg)

1. **Chunking** (`src/rag_assistant/chunking.py`) — splits documents into
   overlapping chunks (800 chars, 100 overlap) and tracks the source
   page of every chunk via `--- PAGE N ---` markers.
2. **Retrieval** (`src/rag_assistant/retrieval.py`) — scikit-learn TF-IDF
   cosine similarity retrieves the top candidates; a keyword-overlap
   reranker (`0.7 * tfidf + 0.3 * keyword overlap`) promotes chunks that
   literally contain the question's words.
3. **Generation** (`src/rag_assistant/llm.py`) — the default mock LLM
   stitches the best-matching retrieved sentences together with inline
   citations. It never invents facts: with no relevant context it says
   so. OpenAI (`RAG_PROVIDER=openai`, `OPENAI_API_KEY`) and Anthropic
   (`RAG_PROVIDER=anthropic`, `ANTHROPIC_API_KEY`) providers are
   available as drop-in replacements.
4. **Orchestration** (`src/rag_assistant/assistant.py`) — `RAGAssistant`
   ties ingest → retrieve → rerank → generate together and reports
   latency.
5. **Interfaces** — a CLI (`src/rag_assistant/cli.py`) and a FastAPI
   service (`src/rag_assistant/api.py`) exposing `/health`, `/ingest`,
   and `/ask`.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .          # installs the `rag-assistant` CLI entry point
```

### CLI

```bash
# Ask a question about the bundled synthetic docs
rag-assistant ask "How much does the Gold plan cost per month?"

# Index your own documents (plain .txt / .md, page markers optional)
rag-assistant ingest /path/to/docs

# Run the evaluation on the synthetic QA set
rag-assistant evaluate

# Start the API server
rag-assistant serve            # http://127.0.0.1:8000
```

### API

```bash
uvicorn rag_assistant.api:app --host 127.0.0.1 --port 8000
```

| Endpoint | Method | Description |
| --- | --- | --- |
| `/health` | GET | Liveness + documents/chunks indexed |
| `/ingest` | POST | Add documents: `{"documents": [{"doc_id", "title", "text"}]}` |
| `/ask` | POST | Ask: `{"question": "...", "top_k": 5}` → answer, citations, retrieved chunks, latency |

## Sample output

```text
$ rag-assistant ask "What is the copay for a generic drug?"

Q: What is the copay for a generic drug?

A: A 90-day supply of maintenance medication is available through the
mail-order pharmacy program at a reduced copay of $25 for generic drugs.
[NorthStar Health Plan — Member Guide, p. 3] NorthStar covers generic
drugs with a $10 copay, preferred brand-name drugs with a $35 copay, and
non-preferred brand-name drugs with a $70 copay.
[NorthStar Health Plan — Member Guide, p. 3] Specialty drugs require
prior authorization and have a 25% coinsurance rate.
[NorthStar Health Plan — Member Guide, p. 3]

Sources:
  - NorthStar Health Plan — Member Guide, p. 3

(1.1 ms)
```

API example:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "How much does the Gold plan cost per month?"}'
```

```json
{
  "question": "How much does the Gold plan cost per month?",
  "answer": "The Bronze plan has a monthly premium of $210, the Silver plan costs $340 per month, and the Gold plan costs $480 per month. [NorthStar Health Plan — Member Guide, p. 1] ...",
  "citations": ["NorthStar Health Plan — Member Guide, p. 1"],
  "retrieved": [{"doc_id": "member-guide", "title": "NorthStar Health Plan — Member Guide", "page": 1, "chunk_index": 1, "score": 0.4864, "text": "..."}],
  "latency_ms": 2.86
}
```

## Measured results

Evaluation on the bundled synthetic QA set (`data/qa.json`, 10
questions over 4 documents / 16 chunks), run with
`python scripts/evaluate.py --top-k 5` on 2026-12-01:

| Metric | Result |
| --- | --- |
| Retrieval recall@5 (gold doc in top-5 chunks) | **1.000** (10/10) |
| Answer accuracy (expected keyword in answer) | **1.000** (10/10) |
| Citation coverage (answers citing ≥1 source) | **1.000** (10/10) |
| Mean end-to-end latency | **1.9 ms** (mock LLM, local TF-IDF) |

These numbers describe the demo set only — a 10-question synthetic
benchmark, not a claim about real-world accuracy. The evaluation script
(`scripts/evaluate.py`) writes the full per-question breakdown to
`results/evaluation.json` so any change to chunking, retrieval, or the
provider can be re-measured the same way.

## Tests

```bash
pytest -q
# 20 passed
```

Coverage: chunking (page tracking, size limits, overlap, bad params),
retrieval (ranking, reranking, empty query), the end-to-end assistant
(grounded answers, citations, empty index), the mock LLM (declines when
it does not know), and the API (health, ingest → ask, validation).

## Tech stack

- **Python 3.12**, typed code with docstrings throughout
- **scikit-learn** — TF-IDF retrieval (no embedding model to download)
- **FastAPI + Pydantic** — `/health`, `/ingest`, `/ask`
- **httpx** — optional OpenAI / Anthropic provider calls
- **pytest** — 20 tests; **matplotlib** — architecture diagram (SVG)

## Project structure

```text
rag-document-assistant/
├── app.py                    # uvicorn entry point
├── pyproject.toml            # packaging + `rag-assistant` CLI entry point
├── requirements.txt
├── LICENSE                   # MIT
├── README.md
├── data/
│   ├── docs/                 # 4 synthetic demo documents (.txt, page-marked)
│   └── qa.json               # 10-question synthetic QA set with gold docs
├── docs/
│   └── architecture.svg      # architecture diagram (generated, matplotlib)
├── results/
│   └── evaluation.json       # latest measured evaluation output
├── scripts/
│   ├── evaluate.py           # recall / accuracy / latency evaluation
│   └── make_diagram.py       # regenerates docs/architecture.svg
├── src/rag_assistant/
│   ├── __init__.py
│   ├── assistant.py          # RAG pipeline orchestration
│   ├── api.py                # FastAPI app
│   ├── chunking.py           # page-aware overlapping chunker
│   ├── cli.py                # ask / ingest / serve / evaluate
│   ├── llm.py                # mock + OpenAI + Anthropic providers
│   └── retrieval.py          # TF-IDF search + keyword reranker
└── tests/
    ├── conftest.py
    ├── test_api.py
    ├── test_assistant.py
    ├── test_chunking.py
    └── test_retrieval.py
```

## Limitations (honest notes)

- TF-IDF is lexical: it misses synonyms and paraphrases that an
  embedding retriever would catch. That is a deliberate trade-off for a
  zero-download, fully offline demo.
- The mock LLM is extractive, not generative — it quotes retrieved
  sentences rather than synthesising new text. Swap in a real provider
  with `RAG_PROVIDER=openai|anthropic` for fluent answers.
- The index is in-memory and rebuilt on startup; there is no
  persistence or multi-user state.

## License

MIT — © Akanksha Ayindla, 2026. See [LICENSE](LICENSE).
