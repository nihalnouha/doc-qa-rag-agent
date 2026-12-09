"""Chat model clients: Ollama for real use, FakeLLM (scripted replies) for tests."""
from __future__ import annotations

import os
from typing import Protocol

import requests

from .embeddings import DEFAULT_MODEL, DEFAULT_OLLAMA_URL

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": "..."}


class LLM(Protocol):
    def chat(self, messages: list[Message], json_mode: bool = False) -> str: ...


class OllamaChat:
    def __init__(self, model: str | None = None, base_url: str | None = None, timeout: float = 600):
        self.model = model or os.getenv("DOCQA_MODEL", DEFAULT_MODEL)
        self.base_url = (base_url or os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL)).rstrip("/")
        self.timeout = timeout

    def chat(self, messages: list[Message], json_mode: bool = False) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0},  # deterministic, easier to evaluate
        }
        if json_mode:
            payload["format"] = "json"  # Ollama constrains the output to valid JSON
        resp = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["message"]["content"]


class FakeLLM:
    """Returns pre-written replies in order and records every prompt it receives."""

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[list[Message]] = []

    def chat(self, messages: list[Message], json_mode: bool = False) -> str:
        self.calls.append(messages)
        if not self.replies:
            raise RuntimeError("FakeLLM has no scripted replies left")
        return self.replies.pop(0)
