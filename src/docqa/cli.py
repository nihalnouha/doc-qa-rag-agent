"""Command line: `python -m docqa ingest` and `python -m docqa ask "..."`."""
from __future__ import annotations

import argparse
import time

from .agent import run_agent
from .baseline import answer_baseline
from .config import DOCS_DIR, INDEX_DIR
from .embeddings import make_embedder
from .index import VectorIndex, build_index
from .llm import OllamaChat


def print_trace(trace: list[dict]) -> None:
    for step in trace:
        print(f"--- step {step['step']}: {step['action']}")
        if step.get("thought"):
            print(f"  thought: {step['thought']}")
        if step["action"] == "search":
            print(f"  query:   {step['query']}")
            print(f"  new chunks: {step['new_chunks']} (duplicates skipped: {step['duplicates_skipped']})")
        elif step["action"] == "invalid":
            print(f"  error: {step['error']}  raw: {step['raw']!r}")
        else:
            print(f"  sources: {step['sources']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="docqa", description="Question answering over technical documents.")
    parser.add_argument("--index", default=INDEX_DIR, help="index folder")
    parser.add_argument("--embedder", default=None, help="hashing | ollama (default: $DOCQA_EMBEDDER or hashing)")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="build the index from a folder of documents")
    ingest.add_argument("--docs", default=DOCS_DIR)

    ask = sub.add_parser("ask", help="ask a question")
    ask.add_argument("question")
    ask.add_argument("--mode", choices=["baseline", "agent"], default="baseline")
    ask.add_argument("--k", type=int, default=None, help="chunks per search (default 4 baseline, 3 agent)")
    ask.add_argument("--max-steps", type=int, default=4)
    ask.add_argument("--show-trace", action="store_true")

    args = parser.parse_args(argv)
    embedder = make_embedder(args.embedder)

    if args.command == "ingest":
        index = build_index(args.docs, args.index, embedder)
        print(f"Indexed {len(index.chunks)} chunks from {len({c.source for c in index.chunks})} documents "
              f"into {args.index}/ (embedder: {embedder.name})")
        return

    index = VectorIndex.load(args.index, embedder)
    llm = OllamaChat()
    start = time.perf_counter()
    if args.mode == "agent":
        result = run_agent(args.question, index, llm, max_steps=args.max_steps, k=args.k or 3)
    else:
        result = answer_baseline(args.question, index, llm, k=args.k or 4)
    elapsed = time.perf_counter() - start

    if args.show_trace and result.trace:
        print_trace(result.trace)
        print()
    print(f"Answer: {result.answer}")
    print("Sources: " + (", ".join(s["id"] for s in result.sources) or "(none)"))
    print(f"[{args.mode} | model {llm.model} | {result.llm_calls} LLM call(s) | {elapsed:.1f} s]")
