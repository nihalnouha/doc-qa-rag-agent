"""Text embedders: a real one backed by Ollama and a deterministic offline one."""
from __future__ import annotations

import hashlib
import math
import os
import re
from typing import Protocol

import numpy as np
import requests

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:7b"

STOPWORDS = set(
    "a an and are as at be by can do does for from has have how in is it its of on or "
    "the this that to what when which with".split()
)


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return a float32 array of shape (len(texts), dim)."""
        ...


def tokenize(text: str) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()) if w not in STOPWORDS]
    bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])]
    return words + bigrams


class HashingEmbedder:
    """Bag-of-words "hashing trick": each token is hashed to one of `dim` buckets.

    No model and no network, so it is fast and fully deterministic. It only
    captures word overlap (no synonyms), which is enough for tests and works
    reasonably on small technical corpora with precise vocabulary.
    """

    name = "hashing"

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _bucket(self, token: str) -> tuple[int, float]:
        # md5 instead of hash(): Python's hash() changes between processes.
        h = int.from_bytes(hashlib.md5(token.encode()).digest()[:8], "little")
        sign = 1.0 if (h >> 63) & 1 else -1.0  # random sign reduces collision bias
        return h % self.dim, sign

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            counts: dict[str, int] = {}
            for token in tokenize(text):
                counts[token] = counts.get(token, 0) + 1
            for token, count in counts.items():
                bucket, sign = self._bucket(token)
                vectors[row, bucket] += sign * (1.0 + math.log(count))  # sublinear tf
        return vectors


class OllamaEmbedder:
    """Calls Ollama's /api/embed endpoint in batches."""

    name = "ollama"

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 batch_size: int = 16, timeout: float = 300):
        self.model = model or os.getenv("DOCQA_EMBED_MODEL") or os.getenv("DOCQA_MODEL", DEFAULT_MODEL)
        self.base_url = (base_url or os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL)).rstrip("/")
        self.batch_size = batch_size
        self.timeout = timeout

    def embed(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            resp = requests.post(f"{self.base_url}/api/embed",
                                 json={"model": self.model, "input": batch}, timeout=self.timeout)
            data = resp.json()
            if resp.status_code != 200 or "embeddings" not in data:
                raise RuntimeError(f"Ollama embedding failed for model {self.model!r}: {data.get('error', data)}")
            rows.extend(data["embeddings"])
        return np.asarray(rows, dtype=np.float32)


def make_embedder(name: str | None = None) -> Embedder:
    """Pick an embedder by name or from the DOCQA_EMBEDDER env var (default: hashing)."""
    name = (name or os.getenv("DOCQA_EMBEDDER", "hashing")).lower()
    if name == "hashing":
        return HashingEmbedder()
    if name == "ollama":
        return OllamaEmbedder()
    raise ValueError(f"Unknown embedder: {name!r} (use 'hashing' or 'ollama')")
