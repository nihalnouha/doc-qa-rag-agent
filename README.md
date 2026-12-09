# doc-qa-rag-agent

Question answering over technical documents, built two ways and compared on the
same questions:

- **Baseline (single-pass RAG):** retrieve the top-k chunks once, ask the model
  to answer only from them and cite `[source p.N]`.
- **Agent (multi-step):** a small, explicit loop where the model decides at each
  step whether to search again (with its own query) or to answer, citing chunk
  ids. The full trace of steps is returned.

Everything is framework-free (no LangChain / LlamaIndex): loading, chunking,
embedding, the FAISS index, prompts and the agent loop are plain Python that can
be read top to bottom. The model runs locally through [Ollama](https://ollama.com)
(`qwen2.5:7b`).

The sample corpus in `data/docs/` is five short, fictional documents for an
industrial water-pumping station (pump P-200 datasheet, DN50/DN80 piping spec,
motor M3 manual, maintenance procedure, overpressure safety guideline). Some
questions can only be answered by combining two or three of them, for example
*"Can pump P-200 at its maximum discharge pressure feed the DN50 line safely?"*
(needs the pump's 9.5 bar, the line's 6 bar design pressure and the relief-valve
rule).

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        D[data/docs<br/>.md .txt .pdf] --> L[loaders.py<br/>Document: source, page, text]
        L --> C[chunking.py<br/>headings, paragraphs, size + overlap]
        C --> E[embeddings.py<br/>Embedder]
        E --> I[(index.py<br/>FAISS IndexFlatIP<br/>+ chunks.json)]
    end

    Q[Question] --> B1
    Q --> A1

    subgraph Baseline [Baseline: single pass]
        B1[search top-4] --> B2[prompt: answer ONLY from context,<br/>cite source p.N] --> B3[LLM] --> B4[answer + cited chunks]
    end

    subgraph Agent [Agent: max 4 steps]
        A1[step 1: search with the question] --> A2{LLM returns JSON}
        A2 -- "action: search" --> A3[search, add only new chunks<br/>to the scratchpad] --> A2
        A2 -- "action: answer" --> A4[answer + chunk ids + trace]
        A2 -- "invalid JSON" --> A5[record error, ask again] --> A2
        A2 -- "max steps reached" --> A6[forced final answer<br/>from gathered evidence] --> A4
    end

    I -.-> B1
    I -.-> A1
    I -.-> A3
```

| Module | Responsibility |
|---|---|
| `loaders.py` | Reads `.md`/`.txt` (one page) and `.pdf` (one `Document` per page, via pypdf). |
| `chunking.py` | Headings are hard boundaries; inside a section, recursive split on paragraphs, lines, sentences, words; greedy merge to ~600 chars with 80 chars of overlap. Chunk ids look like `motor_m3_manual-p1-c3`. |
| `embeddings.py` | `Embedder` protocol, `OllamaEmbedder` (`/api/embed`, batched) and `HashingEmbedder` (deterministic, offline). |
| `index.py` | FAISS inner-product index over L2-normalised vectors (= cosine similarity); save/load to a folder (`index.faiss`, `chunks.json`, `meta.json`). |
| `llm.py` | `LLM` protocol, `OllamaChat` (`/api/chat`, temperature 0, optional JSON mode) and `FakeLLM` (scripted replies for tests). |
| `baseline.py` | Single-pass RAG prompt and citation parsing. |
| `agent.py` | The agent loop, JSON parsing/validation, scratchpad deduplication, forced final answer. |
| `api.py` / `cli.py` | FastAPI app and command line. |

## Why an agent, and not only single-pass RAG?

Single-pass RAG embeds the question once. That works when one passage holds the
answer, but a multi-hop question such as *"What is the rated current of the
motor that drives pump P-200?"* needs two lookups: first find which motor drives
the pump (datasheet), then find that motor's current (motor manual). The second
query depends on the result of the first, so it cannot be written in advance.
The agent can issue it. The price is more LLM calls, more latency and more ways
to fail (bad JSON, looping), which is why the loop is bounded, validated and
fully traced. The evaluation below measures that trade-off instead of assuming it.

Design choices worth knowing:

- Step 1 of the agent is always a search with the raw question, so the model
  never answers from an empty scratchpad and one LLM call is saved.
- The model only ever sees one user message per step, rebuilt from the question,
  the deduplicated evidence and the list of searches done. The prompt therefore
  stays bounded, and the state is easy to print.
- A search returns the top-k chunks that are *not yet* in the scratchpad, so a
  repeated query brings new evidence instead of duplicates.
- Source ids returned by the model are checked against the gathered evidence;
  invented ids are dropped.
- If the evidence does not contain the answer, both modes must reply
  *"I don't know based on the provided documents."*

## Quickstart

Requires Python 3.11+ and, for live answers, a running Ollama.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

ollama pull qwen2.5:7b

python -m docqa ingest                      # builds ./index from data/docs
python -m docqa ask "What is the set pressure of relief valve PRV-12?"
python -m docqa ask "What is the rated current of the motor that drives pump P-200?" --mode agent --show-trace
```

Configuration (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `DOCQA_MODEL` | `qwen2.5:7b` | Ollama chat model |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `DOCQA_EMBEDDER` | `hashing` | `hashing` (offline) or `ollama` |
| `DOCQA_EMBED_MODEL` | value of `DOCQA_MODEL` | model used by `OllamaEmbedder` |
| `DOCQA_DOCS_DIR` / `DOCQA_INDEX_DIR` | `data/docs` / `index` | folders |

### API

```bash
uvicorn docqa.api:app --port 8000
curl -X POST localhost:8000/ingest
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Can the DN50 cooling line carry the rated flow of pump P-200?", "mode": "agent"}'
curl localhost:8000/health
```

`/ask` returns `answer`, `sources` (chunk id, file, page), `llm_calls` and, in
agent mode, the `trace`.

### Docker

```bash
docker build -t doc-qa-rag-agent .
docker run -p 8000:8000 doc-qa-rag-agent     # expects Ollama on the host (host.docker.internal:11434)
```

### Tests

```bash
pytest -q
```

The tests are fully offline (`HashingEmbedder` + `FakeLLM`) and cover chunking
(overlap, metadata), index save/load/search, the baseline prompt, the agent loop
(search then answer, deduplication, max-steps fallback, malformed-JSON recovery)
and the API through FastAPI's `TestClient`. CI runs them on Python 3.11.

## A real agent trace

Copied from a live run on 2026-12-09 (qwen2.5:7b on CPU, `HashingEmbedder`, see
Limitations), after the one improvement described below:

```text
$ python -m docqa ask "Can pump P-200 at its maximum discharge pressure feed the DN50 line safely?" --mode agent --show-trace
--- step 1: search
  thought: Start by searching with the question itself.
  query:   Can pump P-200 at its maximum discharge pressure feed the DN50 line safely?
  new chunks: ['safety_pressure_relief-p1-c2', 'safety_pressure_relief-p1-c1', 'pump_p200_datasheet-p1-c0'] (duplicates skipped: 0)
--- step 2: search
  thought: I need to find the maximum discharge pressure of pump P-200 and compare it with the design pressure of the DN50 line.
  query:   maximum discharge pressure of pump P-200
  new chunks: ['maintenance_procedure-p1-c3', 'pump_p200_datasheet-p1-c2', 'pump_p200_datasheet-p1-c1'] (duplicates skipped: 3)
--- step 3: search
  thought: Determine if the maximum discharge pressure of pump P-200 is safe for the DN50 line by comparing it to the line's design pressure.
  query:   design pressure DN50 line
  new chunks: ['piping_spec_dn50_dn80-p1-c3', 'piping_spec_dn50_dn80-p1-c2', 'safety_pressure_relief-p1-c4'] (duplicates skipped: 2)
--- step 4: answer
  thought: Determine if the pump's maximum discharge pressure exceeds the DN50 line's design pressure.
  sources: ['pump_p200_datasheet-p1-c2', 'piping_spec_dn50_dn80-p1-c3']

Answer: Yes, pump P-200 can safely feed the DN50 line at its maximum discharge pressure.
Sources: pump_p200_datasheet-p1-c2, piping_spec_dn50_dn80-p1-c3
[agent | model qwen2.5:7b | 3 LLM call(s) | 204.7 s]
```

What this trace shows, honestly:

- **Retrieval worked.** The agent wrote two targeted queries and gathered exactly
  the two facts it needed: the pump's hydraulic data (`pump_p200_datasheet-p1-c2`,
  max discharge pressure 9.5 bar) and the DN50 line spec
  (`piping_spec_dn50_dn80-p1-c3`, design pressure 6 bar).
- **The final reasoning is wrong.** 9.5 bar is above 6 bar, so the correct answer
  is "no, not without the PRV-12 relief valve set at 6 bar". The 7B model cited the
  right chunks and still drew the wrong conclusion. A trace makes this kind of
  error visible: the failure is in generation, not retrieval.

**The one improvement made.** The first live run of the same question (before
the change) looped: the model repeated the query
`maximum discharge pressure of pump P-200` three times, each search returned only
chunks already in the scratchpad (`new chunks: [] (duplicates skipped: 3)`), and a
final answer had to be forced after 4 steps. Two changes were then made once,
before the evaluation below: (1) a search now returns the top-k chunks *not yet*
in the scratchpad, so a repeated query digs deeper instead of returning nothing;
(2) both prompts ask the model to state the supporting values with units.

## Evaluation

`eval/questions.jsonl` holds 12 questions: 5 single-hop, 5 multi-hop (two or
three documents needed) and 2 unanswerable ones (purchase price, motor
manufacturer), where the right behaviour is to say the answer is not in the
documents. `scripts/evaluate.py` runs both modes on every question and scores:

- **fact recall**: share of expected key facts (e.g. `9.5 bar`, `33 A`) found in the answer;
- **source recall**: share of the required documents among the cited sources;
- **refusals**: unanswerable questions where the system said it does not know;
- **errors**, average **LLM calls** and **latency** per question.

Real output of one run (qwen2.5:7b via Ollama, `HashingEmbedder`, CPU only, Ollama
shared with other jobs, 2026-12-09). Full answers and agent traces are in
[`eval/results.json`](eval/results.json).

```bash
python scripts/evaluate.py
```

| mode | fact recall | fact recall (single-hop) | fact recall (multi-hop) | source recall | refusals | errors | avg LLM calls | avg latency (s) |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.767 | 0.8 | 0.733 | 0.617 | 2/2 | 0 | 1.0 | 28.5 |
| agent | 0.55 | 0.4 | 0.7 | 0.517 | 2/2 | 1 | 1.333 | 159.783 |

The one agent error is an Ollama read timeout (600 s per call) on question `s4`,
which failed after 1333 s while the shared CPU server was busy. It counts as a wrong answer and
dominates the agent's average latency: over the 11 questions without error the
agent averaged 1.45 LLM calls and 53.1 s (computed from `eval/results.json`).
An earlier attempt of the same run crashed on a similar timeout before writing
any results; the script now records such errors instead of stopping.

**Reading the results honestly.** On this small set, with this model and this
retriever, the agent does **not** beat the single-pass baseline:

- Both modes refused correctly on the 2 unanswerable questions.
- The agent usually answered after a single decision (`search` then `answer`);
  it searched again only on the hardest multi-hop questions (`m3`, `m4`, `m5`).
- Where the agent helped: on `m3` ("Can the DN50 line carry the rated flow of
  P-200?") the baseline said "I don't know", while the agent searched twice and
  answered correctly "No" (scored 0 because it omitted the numbers 42 and 18).
- Where it hurt: on `s5` (seal replacement interval) the agent answered "I don't
  know" while the baseline found 8000 h; on `s1` the agent cited the datasheet but
  never stated the 9.5 bar value (the baseline refused: the hashing retriever
  ranked the datasheet title chunk above its performance table).
- String matching overrates some answers: on `m5` both modes contain the right
  numbers (fact recall 1.0 / 0.67) but conclude that the DN50 line is safe, which
  is wrong (9.5 bar > 6 bar design pressure). The 7B model retrieves the right
  facts but compares them badly.
- Source recall for the baseline counts every chunk from a cited file; for the
  agent it counts only the chunk ids the model chose to list, and the model
  often listed fewer than it used.

## Limitations

- **Embeddings.** The plan was to use `qwen2.5:7b` for embeddings as well. On the
  machine used here (Ollama 0.40, CPU), `/api/embed` with `qwen2.5:7b` returns
  *"This server does not support embeddings"*, so all live results in this README use the
  offline `HashingEmbedder` (hashed bag of words and bigrams). It matches words,
  not meaning, so retrieval fails when a question uses different vocabulary than
  the documents. `OllamaEmbedder` is implemented and selectable with
  `DOCQA_EMBEDDER=ollama`, but needs an embedding-capable model
  (e.g. `DOCQA_EMBED_MODEL=nomic-embed-text`); it was not evaluated here.
- **Small evaluation set.** 12 hand-written questions over 5 fictional documents.
  The numbers show behaviour, not statistically solid differences.
- **String-match scoring.** Key-fact recall checks that strings such as `9.5 bar`
  appear in the answer; it does not check that the reasoning is correct. Refusal
  detection is keyword based.
- **Latency.** A 7B model on CPU takes tens of seconds per call, and the agent makes
  several calls per question.
- **PDF support** is basic text extraction (no OCR, no tables).

## Next steps

- Evaluate a real embedding model (e.g. `nomic-embed-text`) against the hashing
  baseline, and add hybrid search (BM25 + vectors).
- Add a re-ranking step and a retrieval-only metric (recall@k) to separate
  retrieval errors from generation errors.
- Use an LLM-as-judge or human labels in addition to string matching, on a larger
  question set.
- Stream agent steps over the API (server-sent events) so the trace can be watched live.

## License

MIT, see [LICENSE](LICENSE).
