"""HTTP API. Run with: uvicorn docqa.api:app --port 8000"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .agent import run_agent
from .baseline import answer_baseline
from .config import DOCS_DIR, INDEX_DIR
from .embeddings import Embedder, make_embedder
from .index import VectorIndex, build_index
from .llm import LLM, OllamaChat


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    mode: Literal["baseline", "agent"] = "baseline"


def create_app(docs_dir: str | Path | None = None, index_dir: str | Path | None = None,
               embedder: Embedder | None = None, llm: LLM | None = None) -> FastAPI:
    """Build the app; tests inject a HashingEmbedder, a FakeLLM and temporary folders."""
    docs_dir = Path(docs_dir or DOCS_DIR)
    index_dir = Path(index_dir or INDEX_DIR)
    embedder = embedder or make_embedder()
    llm = llm or OllamaChat()
    state: dict[str, VectorIndex | None] = {"index": None}  # loaded lazily, replaced by /ingest

    def get_index() -> VectorIndex:
        if state["index"] is None:
            if not (index_dir / "index.faiss").exists():
                raise HTTPException(status_code=409, detail="Index not built yet: call POST /ingest first.")
            state["index"] = VectorIndex.load(index_dir, embedder)
        return state["index"]

    app = FastAPI(title="doc-qa-rag-agent", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "index_ready": (index_dir / "index.faiss").exists()}

    @app.post("/ingest")
    def ingest() -> dict:
        index = build_index(docs_dir, index_dir, embedder)
        state["index"] = index
        return {"chunks": len(index.chunks), "documents": len({c.source for c in index.chunks})}

    @app.post("/ask")
    def ask(request: AskRequest) -> dict:
        index = get_index()
        if request.mode == "agent":
            result = run_agent(request.question, index, llm)
        else:
            result = answer_baseline(request.question, index, llm)
        return {"mode": request.mode, **asdict(result)}

    return app


app = create_app()
