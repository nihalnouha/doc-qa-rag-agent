"""Multi-step agent: the model decides to search again or to answer, step by step.

Loop (at most `max_steps` steps):
  step 1   search with the question itself (no LLM call needed)
  step 2.. ask the model for a JSON decision:
           - "search": run the query, add only *new* chunks to the evidence
           - "answer": stop and return the answer with the chunk ids it used
  invalid JSON is recorded in the trace and the model is told to fix it
  if no answer after max_steps: force a final answer from the evidence
"""
from __future__ import annotations

import json
import re

from .baseline import IDK, Answer
from .chunking import Chunk
from .index import VectorIndex
from .llm import LLM

SYSTEM_PROMPT = f"""You answer questions about technical documents by searching them.
Reply with ONE JSON object only, in one of these two forms:
{{"thought": "<short reasoning>", "action": "search", "query": "<search terms>"}}
{{"thought": "<short reasoning>", "action": "answer", "answer": "<final answer>", "sources": ["<chunk id>"]}}
Rules:
- A question may need facts from several documents. If a fact is missing from the evidence, search for it with specific terms (equipment names, line numbers, quantities).
- Never repeat a search that was already done.
- Answer only with facts found in the evidence and put the ids of the chunks you used in "sources".
- In the answer, state the specific values (numbers with units, equipment and line names) that support it.
- If the evidence does not contain the answer, answer exactly "{IDK}" with an empty sources list."""


def format_evidence(evidence: dict[str, Chunk]) -> str:
    if not evidence:
        return "(none yet)"
    return "\n\n".join(f"[{c.id}] ({c.source} p.{c.page})\n{c.text}" for c in evidence.values())


def build_messages(question: str, evidence: dict[str, Chunk], queries: list[str],
                   step: int, max_steps: int, error: str | None = None, final: bool = False) -> list[dict]:
    parts = [f"Question: {question}",
             f"Evidence gathered so far:\n{format_evidence(evidence)}",
             "Searches already done: " + "; ".join(f'"{q}"' for q in queries)]
    if error:
        parts.append(f"Your previous reply was invalid ({error}). Follow the JSON format exactly.")
    if final:
        parts.append('No searches are left. Reply now with action "answer", using only the evidence above.')
    else:
        parts.append(f"Step {step} of {max_steps}. Reply with one JSON object.")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "\n\n".join(parts)}]


def parse_decision(reply: str) -> tuple[dict | None, str | None]:
    """Return (decision, None) if the reply is a valid action, else (None, error message)."""
    try:
        data = json.loads(reply)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", reply, re.DOTALL)  # JSON wrapped in extra text?
        if not match:
            return None, "reply is not JSON"
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None, "reply is not valid JSON"
    if not isinstance(data, dict):
        return None, "reply must be a JSON object"
    if data.get("action") == "search" and str(data.get("query") or "").strip():
        return data, None
    if data.get("action") == "answer" and str(data.get("answer") or "").strip():
        return data, None
    return None, 'expected action "search" with a query, or "answer" with an answer'


def run_agent(question: str, index: VectorIndex, llm: LLM, max_steps: int = 4, k: int = 3) -> Answer:
    evidence: dict[str, Chunk] = {}  # chunk id -> chunk; insertion-ordered, no duplicates
    queries: list[str] = []
    trace: list[dict] = []
    llm_calls = 0

    def search(step: int, thought: str, query: str) -> None:
        # Look deeper than k so that a repeated or similar query still brings k *new* chunks.
        results = index.search(query, k + len(evidence))
        new_chunks = [r.chunk for r in results if r.chunk.id not in evidence][:k]
        duplicates = sum(1 for r in results[:k] if r.chunk.id in evidence)
        for chunk in new_chunks:
            evidence[chunk.id] = chunk
        queries.append(query)
        trace.append({"step": step, "thought": thought, "action": "search", "query": query,
                      "new_chunks": [c.id for c in new_chunks], "duplicates_skipped": duplicates})

    def finish(answer: str, source_ids: list) -> Answer:
        ids = [str(s).strip("[] ") for s in source_ids or []]
        sources = [{"id": i, "source": evidence[i].source, "page": evidence[i].page} for i in ids if i in evidence]
        return Answer(answer=answer.strip(), sources=sources, trace=trace, llm_calls=llm_calls)

    search(1, "Start by searching with the question itself.", question)
    error = None
    for step in range(2, max_steps + 1):
        reply = llm.chat(build_messages(question, evidence, queries, step, max_steps, error), json_mode=True)
        llm_calls += 1
        decision, error = parse_decision(reply)
        if decision is None:
            trace.append({"step": step, "action": "invalid", "error": error, "raw": reply[:300]})
        elif decision["action"] == "search":
            search(step, str(decision.get("thought", "")), str(decision["query"]))
        else:
            trace.append({"step": step, "thought": str(decision.get("thought", "")), "action": "answer",
                          "answer": decision["answer"], "sources": decision.get("sources", [])})
            return finish(str(decision["answer"]), decision.get("sources", []))

    # Max steps reached without an answer: force one from the gathered evidence.
    reply = llm.chat(build_messages(question, evidence, queries, max_steps, max_steps, final=True), json_mode=True)
    llm_calls += 1
    decision, error = parse_decision(reply)
    if decision is None or decision["action"] != "answer":
        decision = {"thought": "No valid final answer was produced.", "answer": IDK, "sources": []}
    trace.append({"step": max_steps + 1, "thought": str(decision.get("thought", "")), "action": "forced_answer",
                  "answer": decision["answer"], "sources": decision.get("sources", [])})
    return finish(str(decision["answer"]), decision.get("sources", []))
