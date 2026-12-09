import json

from docqa.agent import parse_decision, run_agent
from docqa.baseline import IDK, answer_baseline
from docqa.llm import FakeLLM


def search(query, thought="need more"):
    return json.dumps({"thought": thought, "action": "search", "query": query})


def answer(text, sources):
    return json.dumps({"thought": "done", "action": "answer", "answer": text, "sources": sources})


def test_baseline_prompt_has_context_and_citation_rule(index):
    llm = FakeLLM(["The rated current is 21 A [motor_mx.txt p.1]."])
    result = answer_baseline("What is the rated current of motor MX?", index, llm, k=2)
    system, user = llm.calls[0][0]["content"], llm.calls[0][1]["content"]
    assert "ONLY the context" in system and "[source p.N]" in system and IDK in system
    assert "Rated current: 21 A" in user and "[motor_mx.txt p.1]" in user
    assert result.sources and all(s["source"] == "motor_mx.txt" for s in result.sources)
    assert result.llm_calls == 1


def test_baseline_without_citation_returns_no_sources(index):
    result = answer_baseline("Price of pump X-1?", index, FakeLLM([IDK]))
    assert result.answer == IDK and result.sources == []


def test_agent_searches_then_answers(index):
    motor_chunk = index.search("Rated current: 21 A", k=1)[0].chunk.id
    llm = FakeLLM([search("motor MX rated current"), answer("21 A", [motor_chunk, "made-up-id"])])
    result = run_agent("What current does the motor of pump X-1 draw?", index, llm, max_steps=4)
    assert [s["action"] for s in result.trace] == ["search", "search", "answer"]
    assert result.answer == "21 A"
    assert [s["id"] for s in result.sources] == [motor_chunk]  # unknown ids are dropped
    assert result.llm_calls == 2


def test_agent_does_not_add_duplicate_chunks(index):
    question = "What is the maximum discharge pressure of pump X-1?"
    llm = FakeLLM([search(question), answer("8 bar", [])])
    result = run_agent(question, index, llm, k=2)
    first, second = result.trace[0], result.trace[1]
    assert len(first["new_chunks"]) == 2
    # The repeated query skips the 2 known chunks and brings the next 2 best ones instead.
    assert second["duplicates_skipped"] == 2
    assert len(second["new_chunks"]) == 2 and not set(first["new_chunks"]) & set(second["new_chunks"])
    evidence_prompt = llm.calls[1][1]["content"]
    for chunk_id in first["new_chunks"] + second["new_chunks"]:
        assert evidence_prompt.count(f"[{chunk_id}]") == 1


def test_agent_forces_answer_after_max_steps(index):
    llm = FakeLLM([search("grease"), search("bearings"), answer("Every 3000 hours.", [])])
    result = run_agent("How often is motor MX regreased?", index, llm, max_steps=3)
    assert [s["action"] for s in result.trace] == ["search", "search", "search", "forced_answer"]
    assert "No searches are left" in llm.calls[-1][1]["content"]
    assert result.answer == "Every 3000 hours."


def test_agent_says_idk_when_forced_answer_is_unusable(index):
    llm = FakeLLM([search("price"), "not json at all"])
    result = run_agent("What does pump X-1 cost?", index, llm, max_steps=2)
    assert result.answer == IDK and result.sources == []


def test_agent_recovers_from_malformed_json(index):
    llm = FakeLLM(["Sure! Here is my answer", 'Thinking... {"action": "answer", "answer": "8 bar", "sources": []} done'])
    result = run_agent("Maximum pressure of pump X-1?", index, llm)
    assert result.trace[1]["action"] == "invalid"
    assert "previous reply was invalid" in llm.calls[1][1]["content"]
    assert result.answer == "8 bar"


def test_parse_decision_rejects_incomplete_actions():
    assert parse_decision('{"action": "search", "query": ""}')[0] is None
    assert parse_decision('{"action": "fly"}')[0] is None
    assert parse_decision("[1, 2]")[0] is None
    assert parse_decision('{"action": "search", "query": "seal"}')[0]["query"] == "seal"
