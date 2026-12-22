"""Test for the graph-extract CLI subcommand."""

from rag_playground import graph_extract, index
from tests.test_compare import run_cli


def test_cli_graph_extract_dispatch(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(index, "load_chunks",
                        lambda: [{"id": "a_0", "paper_arxiv_id": "a",
                                  "section": "1", "text": "x"}])
    monkeypatch.setattr(graph_extract, "answer",
                        lambda q, evidence=None, config=None: {
                            "text": "[]", "model": "test-model",
                            "usage": {}})
    run_cli("graph-extract", "--out", str(tmp_path / "edges.yaml"))
    assert (tmp_path / "edges.yaml").exists()
