"""Compare the single-pass baseline and the agent on eval/questions.jsonl.

Usage:  python scripts/evaluate.py [--modes baseline agent] [--limit N]

Metrics (averaged per mode):
- fact recall:    share of expected key facts found in the answer (answerable questions)
- source recall:  share of required documents among the cited sources (answerable questions)
- refusals:       unanswerable questions where the system said it does not know
- LLM calls and latency per question
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import time
from pathlib import Path

import requests

from docqa.agent import run_agent
from docqa.baseline import Answer, answer_baseline
from docqa.config import DOCS_DIR, INDEX_DIR
from docqa.embeddings import make_embedder
from docqa.index import build_index
from docqa.llm import OllamaChat

ROOT = Path(__file__).resolve().parent.parent
REFUSAL_MARKERS = ["don't know", "do not know", "not in the provided", "not mentioned",
                   "no information", "does not contain", "not contain", "cannot find", "not specified"]


def normalize(text: str) -> str:
    """Lowercase and drop spaces/commas so '4,000 h' matches '4000' and '15 g' matches '15g'."""
    return re.sub(r"[\s,]", "", text.lower())


def is_refusal(answer: str) -> bool:
    lowered = answer.lower().replace("’", "'")
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def score(question: dict, answer: str, sources: list[dict]) -> dict:
    if question["type"] == "unanswerable":
        return {"refused": is_refusal(answer)}
    facts = question["expected_facts"]
    found = [f for f in facts if normalize(f) in normalize(answer)]
    cited_docs = {s["source"] for s in sources}
    needed = question["sources"]
    return {"fact_recall": len(found) / len(facts),
            "source_recall": len([d for d in needed if d in cited_docs]) / len(needed),
            "missing_facts": [f for f in facts if f not in found]}


def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["type"] != "unanswerable"]
    unanswerable = [r for r in rows if r["type"] == "unanswerable"]

    def mean(values):
        return round(sum(values) / len(values), 3) if values else None

    return {"fact_recall": mean([r["fact_recall"] for r in answerable]),
            "fact_recall_single": mean([r["fact_recall"] for r in answerable if r["type"] == "single-hop"]),
            "fact_recall_multi": mean([r["fact_recall"] for r in answerable if r["type"] == "multi-hop"]),
            "source_recall": mean([r["source_recall"] for r in answerable]),
            "refusals": f"{sum(r['refused'] for r in unanswerable)}/{len(unanswerable)}",
            "errors": sum(r["answer"].startswith("ERROR") for r in rows),
            "avg_llm_calls": mean([r["llm_calls"] for r in rows]),
            "avg_latency_s": mean([r["latency_s"] for r in rows])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=str(ROOT / "eval" / "questions.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "eval" / "results.json"))
    parser.add_argument("--modes", nargs="+", default=["baseline", "agent"], choices=["baseline", "agent"])
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    args = parser.parse_args()

    questions = [json.loads(line) for line in Path(args.questions).read_text(encoding="utf-8").splitlines()
                 if line.strip()][: args.limit]
    embedder = make_embedder()
    index = build_index(ROOT / DOCS_DIR, ROOT / INDEX_DIR, embedder)  # always evaluate a fresh index
    llm = OllamaChat()

    results: dict[str, list[dict]] = {mode: [] for mode in args.modes}
    for q in questions:
        for mode in args.modes:
            start = time.perf_counter()
            try:
                if mode == "agent":
                    result = run_agent(q["question"], index, llm)
                else:
                    result = answer_baseline(q["question"], index, llm)
            except requests.RequestException as exc:  # e.g. Ollama timeout: score as a failed answer
                result = Answer(answer=f"ERROR: {exc.__class__.__name__}", sources=[])
            latency = time.perf_counter() - start
            row = {"id": q["id"], "type": q["type"], "question": q["question"], "answer": result.answer,
                   "sources": result.sources, "llm_calls": result.llm_calls, "latency_s": round(latency, 1),
                   **score(q, result.answer, result.sources)}
            if mode == "agent":
                row["trace"] = result.trace
            results[mode].append(row)
            print(f"[{mode:8}] {q['id']}  {latency:5.1f}s  {result.answer[:90]!r}", flush=True)

    summary = {mode: summarize(rows) for mode, rows in results.items()}
    meta = {"model": llm.model, "embedder": embedder.name, "date": dt.date.today().isoformat(),
            "hardware": "CPU", "questions": len(questions)}
    Path(args.out).write_text(json.dumps({"meta": meta, "summary": summary, "results": results}, indent=2),
                              encoding="utf-8")

    columns = ["fact_recall", "fact_recall_single", "fact_recall_multi", "source_recall",
               "refusals", "errors", "avg_llm_calls", "avg_latency_s"]
    print(f"\nmodel={meta['model']} embedder={meta['embedder']} date={meta['date']} CPU, {len(questions)} questions\n")
    print("| mode | " + " | ".join(columns) + " |")
    print("|---" * (len(columns) + 1) + "|")
    for mode, values in summary.items():
        print(f"| {mode} | " + " | ".join(str(values[c]) for c in columns) + " |")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
