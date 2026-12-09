"""Load .md, .txt and .pdf files into Document objects (one per page)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

TEXT_SUFFIXES = {".md", ".txt"}


@dataclass
class Document:
    source: str  # file name, e.g. "motor_m3_manual.md"
    page: int  # 1-based; text files are a single page
    text: str


def load_file(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return [Document(path.name, 1, path.read_text(encoding="utf-8"))]
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        docs = []
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():  # skip empty / scanned pages
                docs.append(Document(path.name, number, text))
        return docs
    return []  # unsupported file type: ignore it


def load_documents(folder: str | Path) -> list[Document]:
    """Load every supported file in a folder, sorted by name for reproducibility."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Document folder not found: {folder}")
    docs: list[Document] = []
    for path in sorted(folder.iterdir()):
        if path.is_file():
            docs.extend(load_file(path))
    return docs
