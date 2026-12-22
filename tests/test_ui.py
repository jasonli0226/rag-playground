"""Tests for the local question UI (DESIGN §7.1)."""

import json
import urllib.request

import pytest

from rag_playground import ui

ROW = ("c1", "p1", "s1", 1.0, "text one")
ROWS = [("c1", "p1", "s1", 1.0, "t1"), ("c2", "p2", "s2", 0.8, "t2")]


@pytest.fixture
def server(monkeypatch, tmp_path):
    """A UI server on an ephemeral port with faked pipelines."""
    questions_file = tmp_path / "questions.yaml"
    questions_file.write_text(
        "questions:\n"
        "  - id: Q1\n"
        "    question: known question\n"
        "    gold: [c1]\n")
    monkeypatch.setattr(ui, "QUESTIONS_PATH", questions_file)
    monkeypatch.setattr(ui, "PIPELINES", {
        "naive": lambda q, k, **kw: ROWS,
        "hybrid": lambda q, k, **kw: ROWS,
        "graphrag": lambda q, k, **kw: ROWS,
        "agentic": lambda q, k, **kw: (ROWS, {
            "steps": [{"query": q, "query_source": "question",
                       "reason": "", "retrieved": []}],
            "chunks_seen": [{"chunk_id": "c1", "step": 1, "rank": 1}],
            "searches": 2, "stopped_by": "controller"}),
        "advanced": lambda q, k, **kw: ROWS,
    })
    monkeypatch.setattr(ui.generate, "load_config",
                        lambda: {"model": "m", "api_key": "k",
                                 "base_url": "http://x", "temperature": 0.0})
    monkeypatch.setattr(ui.generate, "answer", lambda q, ev, cfg=None: {
        "text": "ans", "model": "m", "usage": {}})
    httpd = ui.make_server(("127.0.0.1", 0))
    import threading
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def get(url):
    with urllib.request.urlopen(url) as r:
        return r.status, r.read()


def post(url, body):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return r.status, json.loads(r.read())


def test_index_page_served(server):
    status, body = get(server + "/")
    assert status == 200
    html = body.decode()
    assert "question" in html.lower()


def test_ask_runs_all_five_types(server):
    _, data = post(server + "/api/ask", {"question": "q?"})
    assert set(data["results"]) == {"naive", "advanced", "hybrid",
                                    "graphrag", "agentic"}


def test_ask_result_shape(server):
    _, data = post(server + "/api/ask", {"question": "q?"})
    row = data["results"]["naive"]
    assert row["evidence"][0]["chunk_id"] == "c1"
    assert row["evidence"][0]["paper"] == "p1"
    assert "retrieval_seconds" in row
    assert row["answer"]["text"] == "ans"
    assert "steps" in row


def test_ask_typed_question_has_no_gold(server):
    _, data = post(server + "/api/ask", {"question": "my own question"})
    assert data["gold"] is None
    for row in data["results"].values():
        assert "gold_hit" not in row


def test_ask_provided_question_shows_gold(server):
    _, data = post(server + "/api/ask", {"question": "known question"})
    assert data["gold"]["id"] == "Q1"
    assert data["results"]["naive"]["gold_hit"] is True
    assert data["results"]["naive"]["gold_ranks"] == {"c1": 1}


def test_agentic_steps_come_from_trace(server):
    _, data = post(server + "/api/ask", {"question": "q?"})
    assert data["results"]["agentic"]["steps"] == 2
    assert data["results"]["naive"]["steps"] == 1


def test_one_pipeline_failure_does_not_kill_the_run(server, monkeypatch):
    def boom(q, k, **kw):
        raise RuntimeError("db down")

    monkeypatch.setattr(ui.PIPELINES["hybrid"], "__self__", boom,
                        raising=False)
    monkeypatch.setitem(ui.PIPELINES, "hybrid", boom)
    _, data = post(server + "/api/ask", {"question": "q?"})
    assert "error" in data["results"]["hybrid"]
    assert data["results"]["naive"]["evidence"][0]["chunk_id"] == "c1"


def test_empty_question_rejected(server):
    with pytest.raises(urllib.error.HTTPError) as exc:
        post(server + "/api/ask", {"question": "  "})
    assert exc.value.code == 400


def test_malformed_json_rejected(server):
    req = urllib.request.Request(
        server + "/api/ask", data=b"not json",
        headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req)
    assert exc.value.code == 400


def test_questions_endpoint_lists_provided_questions(server):
    _status, body = get(server + "/api/questions")
    data = json.loads(body)
    assert data == [{"id": "Q1", "question": "known question"}]
