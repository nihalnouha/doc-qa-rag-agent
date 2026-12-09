"""Split documents into overlapping chunks.

Strategy:
1. Markdown headings are hard boundaries: a chunk never spans two sections.
2. Inside a section, text is split recursively on paragraphs, then lines,
   then sentences, then words, until every piece fits in `max_chars`.
3. Pieces are merged back greedily up to `max_chars`; each new chunk starts
   with the last `overlap` characters of the previous one.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .loaders import Document

HEADING = re.compile(r"\n(?=#{1,6} )")  # split *before* a heading line
SEPARATORS = [r"\n\s*\n", r"\n", r"(?<=[.!?])\s+", r"\s+"]


@dataclass
class Chunk:
    id: str  # e.g. "motor_m3_manual-p1-c3"
    source: str
    page: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _split_recursive(text: str, max_chars: int, level: int = 0) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    if level == len(SEPARATORS):  # no separator left: hard cut
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]
    pieces = []
    for part in re.split(SEPARATORS[level], text):
        if part.strip():
            pieces.extend(_split_recursive(part.strip(), max_chars, level + 1))
    return pieces


def _tail(text: str, overlap: int) -> str:
    """Last `overlap` characters of text, starting at a word boundary."""
    if overlap <= 0:
        return ""
    if len(text) <= overlap:
        return text
    tail = text[-overlap:]
    match = re.search(r"\s", tail)  # drop the first, probably cut, word
    return tail[match.end() :] if match else tail


def split_text(text: str, max_chars: int = 600, overlap: int = 80) -> list[str]:
    chunks: list[str] = []
    for section in HEADING.split(text):
        if not section.strip():
            continue
        current = ""
        for piece in _split_recursive(section.strip(), max_chars):
            if not current:
                current = piece
            elif len(current) + 1 + len(piece) <= max_chars:
                current = current + "\n" + piece
            else:
                chunks.append(current)
                current = (_tail(current, overlap) + "\n" + piece).strip()
        if current:
            chunks.append(current)
    return chunks


def chunk_documents(docs: list[Document], max_chars: int = 600, overlap: int = 80) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        stem = Path(doc.source).stem
        for n, text in enumerate(split_text(doc.text, max_chars, overlap)):
            chunks.append(Chunk(f"{stem}-p{doc.page}-c{n}", doc.source, doc.page, text))
    return chunks
