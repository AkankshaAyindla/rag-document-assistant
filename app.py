"""Smoke-test entry point: run the API with uvicorn."""

import uvicorn

if __name__ == "__main__":
    uvicorn.run("rag_assistant.api:app", host="127.0.0.1", port=8000)
