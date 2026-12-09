"""Paths shared by the CLI and the API (overridable with environment variables)."""
import os

DOCS_DIR = os.getenv("DOCQA_DOCS_DIR", "data/docs")
INDEX_DIR = os.getenv("DOCQA_INDEX_DIR", "index")
