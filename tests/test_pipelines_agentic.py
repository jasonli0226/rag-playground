"""Tests for the agentic pipeline (LLM controller loop)."""

import json

import pytest

from ragdemo.pipelines import agentic
from ragdemo.pipelines.agentic import ControllerError, run_loop


def llm(responses):
    """Fake LLM: maps prompt hash stub to scripted JSON lines in order."""
    calls = {"n": 0}

    def fake(prompt, config=None):
        i = calls["n"]
        calls["n"] += 1
        return responses[i]

    return fake, calls


ROW = ("c1", "p1", "s1", 1.0, "text one")


def test_decide_needs_retrieval_then_searches_once():
    responses = [
        json.dumps({"action": "search", "query": "positional encodings",
                    "reason": "need evidence"}),
        json.dumps({"action": "answer", "enough": True}),
    ]
    fake, calls = llm(responses)
    searches = []

    def hybrid_fn(q, k):
        searches.append(q)
        return [ROW]

    result, trace = run_loop("Q?", k=2, hybrid_fn=hybrid_fn, llm_fn=fake,
                             first_search_is_question=False)
    assert searches == ["positional encodings"]
    assert [r[0] for r in result] == ["c1"]
    assert len(trace["steps"]) == 1
    assert calls["n"] == 2


def test_reformulates_when_evidence_insufficient():
    responses = [
        json.dumps({"action": "search", "query": "BERT architecture",
                    "reason": "first try"}),
        json.dumps({"action": "search", "query": "Transformer positional encodings",
                    "reason": "need the token position detail"}),
        json.dumps({"action": "answer", "enough": True}),
    ]
    fake, _ = llm(responses)
    searches = []

    def hybrid_fn(q, k):
        searches.append(q)
        return [ROW]

    _result, trace = run_loop("Q?", k=2, hybrid_fn=hybrid_fn, llm_fn=fake,
                              first_search_is_question=False)
    assert searches == ["BERT architecture", "Transformer positional encodings"]
    assert len(trace["steps"]) == 2


def test_step_limit_four_searches():
    responses = [json.dumps({"action": "search", "query": f"q{i}",
                             "reason": "not enough"})
                 for i in range(4)]
    responses.append(json.dumps({"action": "answer", "enough": True}))
    fake, _ = llm(responses)
    searches = []

    def hybrid_fn(q, k):
        searches.append(q)
        return [ROW]

    run_loop("Q?", k=2, hybrid_fn=hybrid_fn, llm_fn=fake)
    assert len(searches) == 4


def test_dedupes_chunks_across_steps_and_keeps_first_rank():
    responses = [
        json.dumps({"action": "search", "query": "a"}),
        json.dumps({"action": "search", "query": "b"}),
        json.dumps({"action": "answer", "enough": True}),
    ]
    fake, _ = llm(responses)
    rows_a = [("c1", "p", "s", 1.0, "t1"), ("c2", "p", "s", 0.9, "t2")]
    rows_b = [("c3", "p", "s", 1.0, "t3"), ("c1", "p", "s", 0.8, "t1")]
    result, trace = run_loop(
        "Q?", k=2, hybrid_fn=lambda q, k: rows_a if q == "a" else rows_b,
        llm_fn=fake, first_search_is_question=False)
    # c1 keeps its first-step rank; c3 (new) comes before the duplicate c1
    assert [r[0] for r in result] == ["c1", "c3"]
    assert len(trace["chunks_seen"]) == 3


def test_final_selection_respects_k():
    responses = [
        json.dumps({"action": "search", "query": "a"}),
        json.dumps({"action": "answer", "enough": True}),
    ]
    fake, _ = llm(responses)
    rows = [(f"c{i}", "p", "s", 1.0, "t") for i in range(5)]
    result, _trace = run_loop("Q?", k=4,
                             hybrid_fn=lambda q, k: rows, llm_fn=fake)
    assert len(result) == 4


def test_first_search_uses_the_question_verbatim():
    responses = [
        json.dumps({"action": "search", "query": "reformulated query",
                    "reason": "want different words"}),
        json.dumps({"action": "answer", "enough": True}),
    ]
    fake, _ = llm(responses)
    searches = []

    def hybrid_fn(q, k):
        searches.append(q)
        return [ROW]

    run_loop("the actual question?", k=2, hybrid_fn=hybrid_fn, llm_fn=fake)
    # step 1 searches the question as given; the controller's paraphrase
    # can be worse than the question itself
    assert searches == ["the actual question?"]


def test_trace_records_everything():
    responses = [
        json.dumps({"action": "search", "query": "a", "reason": "why"}),
        json.dumps({"action": "answer", "enough": True}),
    ]
    fake, _ = llm(responses)
    _result, trace = run_loop("Q?", k=2,
                              hybrid_fn=lambda q, k: [ROW], llm_fn=fake,
                              first_search_is_question=False)
    step = trace["steps"][0]
    assert step["query"] == "a"
    assert step["reason"] == "why"
    assert [c["chunk_id"] for c in step["retrieved"]] == ["c1"]
    assert trace["chunks_seen"] == [{"chunk_id": "c1", "step": 1, "rank": 1}]
    assert trace["searches"] == 1


def test_unparseable_llm_output_raises():
    fake, _ = llm(["not json at all"])
    with pytest.raises(ControllerError):
        run_loop("Q?", k=2, hybrid_fn=lambda q, k: [ROW], llm_fn=fake)


def test_unknown_action_raises():
    fake, _ = llm([json.dumps({"action": "dance"})])
    with pytest.raises(ControllerError):
        run_loop("Q?", k=2, hybrid_fn=lambda q, k: [ROW], llm_fn=fake)


def test_no_retrieval_needed():
    responses = [json.dumps({"action": "answer", "enough": True,
                             "note": "chatty question"})]
    fake, calls = llm(responses)
    searches = []

    def hybrid_fn(q, k):
        searches.append(q)
        return []

    result, trace = run_loop("hi", k=2, hybrid_fn=hybrid_fn, llm_fn=fake)
    assert searches == []
    assert result == []
    assert trace["steps"] == []
    assert calls["n"] == 1


def test_llm_unreachable_raises(monkeypatch):
    # no fake: real path, config points nowhere
    monkeypatch.setenv("RAGDEMO_LLM_BASE_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("RAGDEMO_LLM_API_KEY", "x")
    monkeypatch.setenv("RAGDEMO_LLM_MODEL", "m")
    with pytest.raises(ControllerError):
        agentic.retrieve("Q?", k=2)
