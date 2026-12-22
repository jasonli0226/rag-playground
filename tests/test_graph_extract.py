"""Tests for graph edge extraction and graph_edges.yaml loading."""

import pytest

from rag_playground import graph_extract, index


def test_edges_yaml_round_trip(tmp_path):
    edges = [
        {"source": "ViT", "relation": "builds_on", "target": "Transformer",
         "source_chunk": "2010.11929_16", "source_paper": "2010.11929",
         "status": "kept"},
    ]
    path = tmp_path / "graph_edges.yaml"
    graph_extract.write_edges(path, edges, model="test-model")
    loaded = graph_extract.load_edges(path)
    assert loaded["extraction_model"] == "test-model"
    assert loaded["edges"] == edges


def test_extract_chunk_edges_prompts_llm_and_parses(monkeypatch):
    captured = {}

    def fake_answer(question, evidence=None, config=None):
        captured["prompt"] = question
        return {"text": (
            '[{"source": "ViT", "relation": "builds_on", "target": '
            '"Transformer", "source_chunk": "2010.11929_16", '
            '"source_paper": "2010.11929"}]'
        ), "model": "test-model", "usage": {}}

    monkeypatch.setattr(graph_extract, "answer", fake_answer)
    chunk = {"id": "2010.11929_16", "paper_arxiv_id": "2010.11929",
             "section": "3.1", "text": "we follow the original Transformer"}
    edges = graph_extract.extract_chunk_edges(chunk)
    assert edges == [
        {"source": "ViT", "relation": "builds_on", "target": "Transformer",
         "source_chunk": "2010.11929_16", "source_paper": "2010.11929",
         "status": "kept"},
    ]
    assert "Transformer" in captured["prompt"]
    assert captured["prompt"].index("2010.11929_16") < len(captured["prompt"])


def test_extract_chunk_edges_tolerates_markdown_fences(monkeypatch):
    def fake_answer(question, evidence=None, config=None):
        return {"text": (
            "Here are the edges:\n```json\n"
            '[{"source": "A", "relation": "uses", "target": "B"}]\n'
            "```"
        ), "model": "m", "usage": {}}

    monkeypatch.setattr(graph_extract, "answer", fake_answer)
    chunk = {"id": "c_0", "paper_arxiv_id": "p", "section": "1", "text": "t"}
    assert graph_extract.extract_chunk_edges(chunk) == [
        {"source": "A", "relation": "uses", "target": "B",
         "source_chunk": "c_0", "source_paper": "p", "status": "kept"},
    ]


def test_extract_chunk_edges_skips_invalid_relation(monkeypatch):
    def fake_answer(question, evidence=None, config=None):
        return {"text": (
            '[{"source": "A", "relation": "loves", "target": "B"}, '
            '{"source": "A", "relation": "uses", "target": "B"}]'
        ), "model": "m", "usage": {}}

    monkeypatch.setattr(graph_extract, "answer", fake_answer)
    chunk = {"id": "c_0", "paper_arxiv_id": "p", "section": "1", "text": "t"}
    edges = graph_extract.extract_chunk_edges(chunk)
    assert [e["relation"] for e in edges] == ["uses"]


def test_extract_chunk_edges_raises_clear_error_on_prose(monkeypatch):
    def fake_answer(question, evidence=None, config=None):
        return {"text": "no edges found here", "model": "m", "usage": {}}

    monkeypatch.setattr(graph_extract, "answer", fake_answer)
    chunk = {"id": "c_0", "paper_arxiv_id": "p", "section": "1", "text": "t"}
    with pytest.raises(graph_extract.ExtractionError, match="c_0"):
        graph_extract.extract_chunk_edges(chunk)


def test_extract_chunk_edges_retries_once_on_unparseable(monkeypatch):
    replies = ['{"source": "A" broken', '[]']
    calls = []

    def fake_answer(question, evidence=None, config=None):
        calls.append("retry" if "not parseable" in question else "first")
        return {"text": replies.pop(0), "model": "m", "usage": {}}

    monkeypatch.setattr(graph_extract, "answer", fake_answer)
    chunk = {"id": "c_0", "paper_arxiv_id": "p", "section": "1", "text": "t"}
    assert graph_extract.extract_chunk_edges(chunk) == []
    assert calls == ["first", "retry"]


def test_extract_chunk_edges_raises_after_two_failures(monkeypatch):
    def fake_answer(question, evidence=None, config=None):
        return {"text": "broken", "model": "m", "usage": {}}

    monkeypatch.setattr(graph_extract, "answer", fake_answer)
    chunk = {"id": "c_0", "paper_arxiv_id": "p", "section": "1", "text": "t"}
    with pytest.raises(graph_extract.ExtractionError, match="c_0"):
        graph_extract.extract_chunk_edges(chunk)


def test_run_extracts_all_chunks_and_writes_file(tmp_path, monkeypatch):
    chunks = [
        {"id": "a_0", "paper_arxiv_id": "a", "section": "1", "text": "x"},
        {"id": "b_1", "paper_arxiv_id": "b", "section": "2", "text": "y"},
    ]
    seen = []

    def fake_answer(question, evidence=None, config=None):
        seen.append(question)
        return {"text": "[]", "model": "test-model", "usage": {}}

    monkeypatch.setattr(graph_extract, "answer", fake_answer)
    monkeypatch.setattr(index, "load_chunks", lambda: chunks)
    path = tmp_path / "graph_edges.yaml"
    graph_extract.run(path=path, model="test-model")
    assert len(seen) == 2
    loaded = graph_extract.load_edges(path)
    assert loaded["extraction_model"] == "test-model"
    assert loaded["edges"] == []


def test_run_skips_reference_chunks(tmp_path, monkeypatch):
    chunks = [
        {"id": "a_0", "paper_arxiv_id": "a", "section": "1", "text": "x"},
        {"id": "a_9", "paper_arxiv_id": "a", "section": "References",
         "text": "bibliography lines"},
    ]
    seen = []

    def fake_answer(question, evidence=None, config=None):
        seen.append(chunk_id(question))
        return {"text": "[]", "model": "test-model", "usage": {}}

    def chunk_id(prompt):
        for line in prompt.splitlines():
            if line.startswith("Chunk "):
                return line.split()[1]
        return None

    monkeypatch.setattr(graph_extract, "answer", fake_answer)
    monkeypatch.setattr(index, "load_chunks", lambda: chunks)
    path = tmp_path / "graph_edges.yaml"
    graph_extract.run(path=path, model="test-model")
    assert seen == ["a_0"]


def test_write_edges_refuses_to_shrink_existing_file(tmp_path):
    path = tmp_path / "graph_edges.yaml"
    graph_extract.write_edges(path, [
        {"source": "A", "relation": "uses", "target": "B",
         "source_chunk": "c1", "source_paper": "p", "status": "kept"},
    ], model="m")
    with pytest.raises(ValueError, match="refusing to write"):
        graph_extract.write_edges(path, [], model="m")
    # equal-count overwrite is the normal per-batch write path
    graph_extract.write_edges(path, [
        {"source": "A", "relation": "uses", "target": "C",
         "source_chunk": "c1", "source_paper": "p", "status": "kept"},
    ], model="m")
    assert len(graph_extract.load_edges(path)["edges"]) == 1


def test_run_scoped_resume_preserves_out_of_scope_edges(tmp_path, monkeypatch):
    """Resuming a run scoped to one paper must keep the other papers'
    edges on disk: in-memory state must never shrink below the file."""
    existing = [
        {"source": "A", "relation": "uses", "target": "x",
         "source_chunk": "a_1", "source_paper": "A", "status": "kept"},
        {"source": "B", "relation": "uses", "target": "y",
         "source_chunk": "b_1", "source_paper": "B", "status": "kept"},
    ]
    path = tmp_path / "graph_edges.yaml"
    graph_extract.write_edges(path, existing, model="m")

    # only paper A is in scope; chunk a_1 is already done -> no new calls
    monkeypatch.setattr(index, "load_chunks", lambda: [
        {"id": "a_1", "paper_arxiv_id": "A", "section": "1", "text": "t"},
        {"id": "b_1", "paper_arxiv_id": "B", "section": "1", "text": "t"},
    ])
    graph_extract.run(path=path, papers=["A"], model="m")
    loaded = graph_extract.load_edges(path)["edges"]
    assert {e["source_chunk"] for e in loaded} == {"a_1", "b_1"}


def test_run_batch_packs_chunks_into_one_call(tmp_path, monkeypatch):
    chunks = [
        {"id": f"p_{i}", "paper_arxiv_id": "p", "section": "1", "text": "t"}
        for i in range(5)
    ]
    prompts = []

    def fake_answer(question, evidence=None, config=None):
        prompts.append(question)
        # one edge per chunk, tagged with the right chunk id
        lines = [l for l in question.splitlines() if l.startswith("Chunk ")]
        parts = ", ".join(
            f'{{"source": "S{i}", "relation": "uses", "target": "T{i}", '
            f'"source_chunk": "{l.split()[1]}"}}'
            for i, l in enumerate(lines))
        return {"text": f"[{parts}]", "model": "m", "usage": {}}

    monkeypatch.setattr(graph_extract, "answer", fake_answer)
    monkeypatch.setattr(index, "load_chunks", lambda: chunks)
    path = tmp_path / "graph_edges.yaml"
    graph_extract.run(path=path, model="m", batch_size=4)
    assert len(prompts) == 2  # 5 chunks -> batches of 4 then 1
    loaded = graph_extract.load_edges(path)
    assert len(loaded["edges"]) == 5
    assert {e["source_chunk"] for e in loaded["edges"]} == {
        "p_0", "p_1", "p_2", "p_3", "p_4"}


def test_run_resumes_from_partial_output(tmp_path, monkeypatch):
    """Extraction over 2224 chunks is slow and costs money: a crash must
    not lose finished chunks, so the run skips chunks already in the file."""
    chunks = [
        {"id": "a_0", "paper_arxiv_id": "a", "section": "1", "text": "x"},
        {"id": "b_0", "paper_arxiv_id": "b", "section": "1", "text": "y"},
    ]
    seen = []

    def fake_answer(question, evidence=None, config=None):
        seen.append(question.split("Chunk ")[1].split()[0])
        if len(seen) == 2:
            raise RuntimeError("crash mid-run")
        return {"text": (
            '[{"source": "X", "relation": "uses", "target": "Y"}]'
        ), "model": "test-model", "usage": {}}

    monkeypatch.setattr(graph_extract, "answer", fake_answer)
    monkeypatch.setattr(index, "load_chunks", lambda: chunks)
    path = tmp_path / "graph_edges.yaml"
    try:
        graph_extract.run(path=path, model="test-model")
    except RuntimeError:
        pass
    assert seen == ["a_0", "b_0"]

    # second run picks up where the first stopped
    def working_answer(question, evidence=None, config=None):
        seen.append(question.split("Chunk ")[1].split()[0] + "!")
        return {"text": "[]", "model": "test-model", "usage": {}}

    monkeypatch.setattr(graph_extract, "answer", working_answer)
    graph_extract.run(path=path, model="test-model")
    assert seen[-1] == "b_0!"
    loaded = graph_extract.load_edges(path)
    assert loaded["edges"] == [
        {"source": "X", "relation": "uses", "target": "Y",
         "source_chunk": "a_0", "source_paper": "a", "status": "kept"},
    ]
