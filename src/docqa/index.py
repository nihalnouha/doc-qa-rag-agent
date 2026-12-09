"""FAISS vector index over chunks, with save/load to a folder."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from .chunking import Chunk, chunk_documents
from .embeddings import Embedder
from .loaders import load_documents


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity in [-1, 1]


def normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalise rows so that inner product == cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(norms, 1e-12)).astype(np.float32)


class VectorIndex:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.index: faiss.IndexFlatIP | None = None
        self.chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vectors = normalize(self.embedder.embed([c.text for c in chunks]))
        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])  # exact search, fine for small corpora
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query: str, k: int = 4) -> list[SearchResult]:
        if self.index is None or not self.chunks:
            return []
        query_vector = normalize(self.embedder.embed([query]))
        scores, ids = self.index.search(query_vector, min(k, len(self.chunks)))
        return [SearchResult(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(folder / "index.faiss"))
        (folder / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], indent=2, ensure_ascii=False), encoding="utf-8")
        (folder / "meta.json").write_text(json.dumps({"embedder": self.embedder.name}), encoding="utf-8")

    @classmethod
    def load(cls, folder: str | Path, embedder: Embedder) -> "VectorIndex":
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if meta["embedder"] != embedder.name:
            raise ValueError(f"Index was built with {meta['embedder']!r}, not {embedder.name!r}: re-run ingest.")
        index = cls(embedder)
        index.index = faiss.read_index(str(folder / "index.faiss"))
        index.chunks = [Chunk(**c) for c in json.loads((folder / "chunks.json").read_text(encoding="utf-8"))]
        return index


def build_index(docs_dir: str | Path, index_dir: str | Path, embedder: Embedder,
                max_chars: int = 600, overlap: int = 80) -> VectorIndex:
    """Ingest pipeline: load files -> chunk -> embed -> save."""
    chunks = chunk_documents(load_documents(docs_dir), max_chars, overlap)
    index = VectorIndex(embedder)
    index.add(chunks)
    index.save(index_dir)
    return index
