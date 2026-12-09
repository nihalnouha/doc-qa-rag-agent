import json

from fastapi.testclient import TestClient

from docqa.api import create_app
from docqa.embeddings import HashingEmbedder
from docqa.llm import FakeLLM


def make_client(docs_dir, tmp_path, replies):
    app = create_app(docs_dir, tmp_path / "api_index", HashingEmbedder(), FakeLLM(replies))
    return TestClient(app)


def test_health_and_ask_before_ingest(docs_dir, tmp_path):
    client = make_client(docs_dir, tmp_path, [])
    assert client.get("/health").json() == {"status": "ok", "index_ready": False}
    assert client.post("/ask", json={"question": "anything"}).status_code == 409


def test_ingest_then_ask_baseline_and_agent(docs_dir, tmp_path):
    agent_reply = json.dumps({"thought": "found it", "action": "answer", "answer": "8 bar", "sources": []})
    client = make_client(docs_dir, tmp_path, ["8 bar [pump_x1.md p.1]", agent_reply])

    ingest = client.post("/ingest").json()
    assert ingest["documents"] == 2 and ingest["chunks"] >= 4

    baseline = client.post("/ask", json={"question": "Max pressure of X-1?", "mode": "baseline"}).json()
    assert baseline["answer"].startswith("8 bar") and baseline["sources"][0]["source"] == "pump_x1.md"

    agent = client.post("/ask", json={"question": "Max pressure of X-1?", "mode": "agent"}).json()
    assert agent["answer"] == "8 bar"
    assert [s["action"] for s in agent["trace"]] == ["search", "answer"]


def test_ask_validates_mode(docs_dir, tmp_path):
    client = make_client(docs_dir, tmp_path, [])
    assert client.post("/ask", json={"question": "x", "mode": "magic"}).status_code == 422
