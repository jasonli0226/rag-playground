"""Tests for search.with_metadata and the cross-encoder reranker."""

import json

import pytest

from rag_playground import search as search_mod

CHUNKS = [
    {"id": "1706.03762_0", "paper_arxiv_id": "1706.03762",
     "section": "abstract", "text": "attention is all you need", "ordinal": 0},
    {"id": "1810.04805_0", "paper_arxiv_id": "1810.04805",
     "section": "1 Introduction", "text": "BERT_LARGE outperforms", "ordinal": 0},
]


@pytest.fixture
def cache(tmp_path, monkeypatch):
    (tmp_path / "chunks.jsonl").write_text(
        "".join(json.dumps(c) + "\n" for c in CHUNKS)
    )
    monkeypatch.setattr(search_mod, "CACHE_DIR", tmp_path)
    return tmp_path


def test_with_metadata_enriches_bm25_pairs(cache):
    rows = search_mod.with_metadata([("1810.04805_0", 3.5)])
    assert rows == [
        ("1810.04805_0", "1810.04805", "1 Introduction", 3.5,
         "BERT_LARGE outperforms"),
    ]


def test_with_metadata_missing_chunks_jsonl(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(search_mod, "CACHE_DIR", tmp_path)
    with pytest.raises(SystemExit):
        search_mod.with_metadata([("1706.03762_0", 1.0)])
    assert "chunks.jsonl" in capsys.readouterr().err


def test_with_metadata_stale_pickle(cache, capsys):
    with pytest.raises(SystemExit):
        search_mod.with_metadata([("9999.99999_9", 1.0)])
    assert "stale" in capsys.readouterr().err


def test_rerank_orders_by_scorer():
    from rag_playground.rerank import rerank

    chunks = [
        ("a", "p1", "s", 0.9, "first"),
        ("b", "p2", "s", 0.8, "second"),
    ]
    scores = {("question", "second"): 0.99, ("question", "first"): 0.10}
    scored = rerank("question", chunks, model_fn=lambda q, texts: [
        scores[(q, t)] for t in texts])
    assert [c[0] for c in scored] == ["b", "a"]
    assert scored[0][3] == 0.99


def test_crossencoder_revision_pinned():
    from rag_playground import rerank as rerank_mod

    assert rerank_mod.MODEL_ID == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert isinstance(rerank_mod.MODEL_REVISION, str)
    assert len(rerank_mod.MODEL_REVISION) == 40
