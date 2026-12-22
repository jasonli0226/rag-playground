"""Tests for the compare runner and ask CLI subcommand."""

import json

from rag_playground import cli, compare


def run_cli(*argv):
    import sys

    argv_backup = sys.argv
    sys.argv = ["rag_playground", *argv]
    try:
        cli.main()
    finally:
        sys.argv = argv_backup


def test_load_questions_defaults():
    questions = compare.load_questions()
    assert [q["id"] for q in questions] == ["Q1", "Q2", "Q3", "Q4", "Q5"]


def test_gold_metrics(tmp_path):
    q = {"id": "Q1", "gold": ["a", "b"]}
    results = [("a", "p", "s", 1.0, "t"), ("c", "p", "s", 0.5, "t")]
    hit, ranks = compare.gold_metrics(q, results)
    assert hit is False  # only 'a' present, 'b' missing
    assert ranks == {"a": 1}


def test_gold_hit_all_present():
    q = {"id": "Q2", "gold": ["a"]}
    hit, ranks = compare.gold_metrics(q, [("a", "p", "s", 1.0, "t")])
    assert hit is True
    assert ranks == {"a": 1}


def test_compare_writes_report_and_trace(tmp_path, monkeypatch):

    question_data = {"id": "Q1", "question": "q1", "gold": []}

    def fake_load_questions():
        return [question_data]

    def fake_retrieve(q, k):
        return [("a", "p", "s", 1.0, "t")]

    def fake_answer(question, evidence, config=None):
        return {"text": "ans", "model": "m", "usage": {"prompt_tokens": 1,
                "completion_tokens": 2}}

    monkeypatch.setattr(compare, "load_questions", fake_load_questions)
    monkeypatch.setattr(compare, "PIPELINES", {"naive": fake_retrieve})
    monkeypatch.setattr(compare.generate, "load_config",
                        lambda: {"model": "m", "api_key": "k",
                                 "base_url": "http://x", "temperature": 0.0})
    monkeypatch.setattr(compare.generate, "answer", fake_answer)
    compare.run(out_dir=tmp_path)
    trace = json.loads((tmp_path / "trace.json").read_text())
    assert trace["config"]["model"] == "m"
    row = trace["runs"][0]
    assert row["question_id"] == "Q1" and row["type"] == "naive"
    assert row["answer"]["text"] == "ans"
    assert row["evidence"][0]["chunk_id"] == "a"
    report = (tmp_path / "report.md").read_text()
    assert "Q1" in report and "naive" in report


def test_compare_skips_generation_without_config(tmp_path, monkeypatch):
    def fake_load_questions():
        return [{"id": "Q1", "question": "q1", "gold": []}]

    def fake_retrieve(q, k):
        return [("a", "p", "s", 1.0, "t")]

    monkeypatch.setattr(compare, "load_questions", fake_load_questions)
    monkeypatch.setattr(compare, "PIPELINES", {"naive": fake_retrieve})
    monkeypatch.setattr(compare.generate, "load_config",
                        lambda: (_ for _ in ()).throw(SystemExit(1)))
    compare.run(out_dir=tmp_path)
    trace = json.loads((tmp_path / "trace.json").read_text())
    assert trace["runs"][0]["answer"] is None


def test_compare_generation_failure_does_not_abort_run(tmp_path, monkeypatch):
    from rag_playground import generate as generate_mod

    def fake_load_questions():
        return [{"id": "Q1", "question": "q1", "gold": []},
                {"id": "Q2", "question": "q2", "gold": []}]

    def fake_retrieve(q, k):
        return []

    def flaky_answer(question, evidence, config=None):
        if question == "q1":
            raise generate_mod.GenerationError("endpoint timed out")
        return {"text": "ok", "model": "m", "usage": {}}

    monkeypatch.setattr(compare, "load_questions", fake_load_questions)
    monkeypatch.setattr(compare, "PIPELINES", {"naive": fake_retrieve})
    monkeypatch.setattr(compare.generate, "load_config",
                        lambda: {"model": "m", "api_key": "k",
                                 "base_url": "http://x", "temperature": 0.0})
    monkeypatch.setattr(compare.generate, "answer", flaky_answer)
    compare.run(out_dir=tmp_path)
    trace = json.loads((tmp_path / "trace.json").read_text())
    assert "generation failed" in trace["runs"][0]["answer"]["text"]
    assert trace["runs"][1]["answer"]["text"] == "ok"


def test_graphrag_pipeline_registered(monkeypatch, capsys):
    from rag_playground import cli as cli_mod

    monkeypatch.setitem(
        cli_mod.PIPELINES, "graphrag",
        lambda q, k, **kw: [("g_1", "p", "s", 0.9, "t")])
    run_cli("pipeline", "--type", "graphrag", "--question", "q",
            "--k", "3")
    assert "g_1" in capsys.readouterr().out


def test_agentic_pipeline_registered(monkeypatch, capsys):
    from rag_playground import cli as cli_mod

    monkeypatch.setitem(
        cli_mod.PIPELINES, "agentic",
        lambda q, k, **kw: [("a_1", "p", "s", 0.9, "t")])
    run_cli("pipeline", "--type", "agentic", "--question", "q",
            "--k", "3")
    assert "a_1" in capsys.readouterr().out


def test_cli_ask_dispatch(monkeypatch, capsys):
    rows = [("a", "p1", "s", 0.9, "text about the answer")]

    def fake_retrieve(q, k, **kw):
        assert q == "some question"
        return rows

    def fake_answer(question, evidence, config=None):
        assert evidence == rows
        return {"text": "the answer", "model": "m",
                "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

    monkeypatch.setattr(cli, "PIPELINES", {"naive": fake_retrieve})
    monkeypatch.setattr(cli.rag_playground.generate, "answer", fake_answer)
    monkeypatch.setattr(cli.rag_playground.generate, "load_config",
                        lambda: {"model": "m", "api_key": "k",
                                 "base_url": "http://x", "temperature": 0.0})
    run_cli("ask", "--type", "naive", "--question", "some question")
    out = capsys.readouterr().out
    assert "the answer" in out
