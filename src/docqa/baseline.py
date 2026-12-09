"""Single-pass RAG: retrieve top-k chunks once, then answer from them."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .index import SearchResult, VectorIndex
from .llm import LLM

IDK = "I don't know based on the provided documents."

SYSTEM_PROMPT = f"""You are a careful technical assistant.
Answer the question using ONLY the context below. Do not use outside knowledge.
State the specific values (numbers with units, equipment and line names) that support the answer.
Cite every fact with its source in the form [source p.N], for example [motor_m3_manual.md p.1].
If the context does not contain the answer, reply exactly: "{IDK}\""""

CITATION = re.compile(r"\[([\w.\-]+) p\.(\d+)\]")


@dataclass
class Answer:
    answer: str
    sources: list[dict]  # cited chunks: id, source, page, score
    trace: list[dict] = field(default_factory=list)
    llm_calls: int = 0


def format_context(results: list[SearchResult]) -> str:
    return "\n\n".join(f"[{r.chunk.source} p.{r.chunk.page}]\n{r.chunk.text}" for r in results)


def build_messages(question: str, results: list[SearchResult]) -> list[dict]:
    user = f"Context:\n{format_context(results)}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def cited_chunks(answer: str, results: list[SearchResult]) -> list[SearchResult]:
    """Keep the retrieved chunks whose (source, page) is cited in the answer."""
    cited = {(src, int(page)) for src, page in CITATION.findall(answer)}
    return [r for r in results if (r.chunk.source, r.chunk.page) in cited]


def answer_baseline(question: str, index: VectorIndex, llm: LLM, k: int = 4) -> Answer:
    results = index.search(question, k)
    text = llm.chat(build_messages(question, results)).strip()
    sources = [{"id": r.chunk.id, "source": r.chunk.source, "page": r.chunk.page, "score": round(r.score, 3)}
               for r in cited_chunks(text, results)]
    return Answer(answer=text, sources=sources, llm_calls=1)
