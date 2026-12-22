"""Tests for the search command (vector and BM25 modes)."""

import json

import pytest

from rag_playground import search as search_mod

CHUNKS = [
    {"id": "1706.03762_0", "paper_arxiv_id": "1706.03762",
     "section": "abstract", "text": "attention is all you need", "ordinal": 0},
    {"id": "1810.04805_0", "paper_arxiv_id": "1810.04805",
     "section": "1 Introduction", "text": "BERT_LARGE outperforms", "ordinal": 0},
    {"id": "1601.06705_0", "paper_arxiv_id": "1601.06705",
     "section": "3 Model", "text": "ViT-L/16 is a variant", "ordinal": 0},
]


@pytest.fixture
def cache(tmp_path, monkeypatch):
    (tmp_path / "chunks.jsonl").write_text(
        "".join(json.dumps(c) + "\n" for c in CHUNKS)
    )
    monkeypatch.setattr(search_mod, "CACHE_DIR", tmp_path)
    return tmp_path


def test_cli_lists_new_subcommands():
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["uv", "run", "python", "-m", "rag_playground", "--help"],
        capture_output=True, text=True, cwd=root, check=False,
    )
    assert result.returncode == 0
    for name in ("index", "search"):
        assert name in result.stdout


def test_search_vector_topn(cache, capsys, monkeypatch):
    rows = [
        ("1810.04805_0", "1810.04805", "1 Introduction", 0.92, "BERT_LARGE outperforms"),
        ("1706.03762_0", "1706.03762", "abstract", 0.81, "attention is all you need"),
        ("1601.06705_0", "1601.06705", "3 Model", 0.71, "ViT-L/16 is a variant"),
    ]

    class FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class FakeConn:
        def cursor(self):
            cur = FakeCursor()
            cur.execute = lambda sql, params=None: recorded.append(sql)
            cur.fetchall = lambda: rows[:2]
            return cur

    recorded = []
    monkeypatch.setattr(search_mod, "open_conn", lambda: FakeConn())
    monkeypatch.setattr(search_mod, "query_embedder", lambda q: [1.0, 0.0])
    monkeypatch.setattr(search_mod, "SEARCH_N", 2)
    search_mod.run("attention", n=2, mode="vector")
    out = capsys.readouterr().out
    lines = [l for l in out.splitlines() if l.strip()]
    assert len(lines) == 2
    assert lines[0].startswith("1810.04805_0")
    assert "1810.04805" in lines[0]
    assert "0.92" in lines[0]
    # cosine similarity printed, not distance
    assert "0.08" not in lines[0]
    sql = "\n".join(recorded)
    assert "<=>" in sql
    assert "LIMIT" in sql


def test_search_bm25_topn(cache, capsys, monkeypatch):
    index = {
        "ids": ["1706.03762_0", "1810.04805_0", "1601.06705_0"],
        "tokenized_corpus": [
            search_mod.tokenize("attention is all you need"),
            search_mod.tokenize("BERT_LARGE outperforms"),
            search_mod.tokenize("ViT-L/16 is a variant"),
        ],
        "bm25": None,
    }
    monkeypatch.setattr(search_mod, "load_index", lambda: index)
    monkeypatch.setattr(search_mod, "rank", lambda d, q: [
        ("1601.06705_0", 3.5), ("1706.03762_0", 0.5)])
    search_mod.run("ViT-L/16", n=5, mode="bm25")
    out = capsys.readouterr().out
    lines = [l for l in out.splitlines() if l.strip()]
    assert lines[0].startswith("1601.06705_0")
    assert "3.5" in lines[0]
    assert len(lines) == 2


def test_rank_drops_zero_scores(cache):
    index = {
        "ids": ["a", "b", "c"],
        "tokenized_corpus": [["x"], ["x"], ["y"]],
        "bm25": None,
    }
    # real rank path: use a stub bm25 whose get_scores returns mixed scores
    class FakeBM25:
        def get_scores(self, tokens):
            return [2.0, 0.0, 0.5]

    index["bm25"] = FakeBM25()
    ranked = search_mod.rank(index, "x")
    assert ranked == [("a", 2.0), ("c", 0.5)]


def test_search_missing_index_fails_clearly(cache, capsys):
    with pytest.raises(SystemExit):
        search_mod.run("q", n=5, mode="bm25")
    assert "bm25.pkl" in capsys.readouterr().err.lower()


def test_search_missing_or_empty_chunks_table_fails(cache, monkeypatch, capsys):
    class FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class EmptyConn:
        def cursor(self):
            cur = FakeCursor()
            cur.execute = lambda sql, params=None: None
            cur.fetchall = list
            return cur

    monkeypatch.setattr(search_mod, "open_conn", lambda: EmptyConn())
    monkeypatch.setattr(search_mod, "query_embedder", lambda q: [1.0])
    with pytest.raises(SystemExit):
        search_mod.run("q", n=5, mode="vector")
    err = capsys.readouterr().err.lower()
    assert "empty" in err or "no chunks" in err


def test_search_unreachable_db_fails(cache, monkeypatch, capsys):
    monkeypatch.setattr(
        search_mod, "open_conn",
        lambda: (_ for _ in ()).throw(ConnectionError("refused")))
    monkeypatch.setattr(search_mod, "query_embedder", lambda q: [1.0])
    with pytest.raises(SystemExit):
        search_mod.run("q", n=5, mode="vector")
    assert "refused" in capsys.readouterr().err or \
        "unreachable" in capsys.readouterr().err


def test_invalid_mode_rejected(cache):
    import sys

    from rag_playground.cli import main
    argv = sys.argv
    sys.argv = ["rag_playground", "search", "q", "--mode", "hybrid"]
    try:
        with pytest.raises(SystemExit):
            main()
    finally:
        sys.argv = argv


def test_chunk_ids_stable_order(cache):
    from rag_playground.bm25 import build
    built = build(CHUNKS, lambda tok: tok)
    assert built["ids"] == [c["id"] for c in CHUNKS]


def test_search_n_bound(cache, capsys, monkeypatch):
    index = {
        "ids": ["1706.03762_0", "1810.04805_0"],
        "tokenized_corpus": [["attention"], ["bert"]],
        "bm25": None,
    }
    monkeypatch.setattr(search_mod, "load_index", lambda: index)
    monkeypatch.setattr(search_mod, "rank", lambda d, q: [
        ("1706.03762_0", 1.0), ("1810.04805_0", 0.5)])
    # n above corpus size returns all
    search_mod.run("q", n=99, mode="bm25")
    assert len([l for l in capsys.readouterr().out.splitlines() if l.strip()]) == 2
    # n <= 0 errors
    with pytest.raises(SystemExit):
        search_mod.run("q", n=0, mode="bm25")
    assert "--n" in capsys.readouterr().err
