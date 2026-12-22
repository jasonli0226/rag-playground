"""Tests for the hybrid retrieval pipeline (RRF fusion)."""

import pytest

from rag_playground.pipelines import hybrid

VEC = [
    ("a", "p1", "s", 0.9, "text a"),
    ("b", "p1", "s", 0.8, "text b"),
    ("c", "p2", "s", 0.7, "text c"),
]
BM25_PAIRS = [("c", 4.0), ("a", 2.0), ("d", 1.0)]
META = {
    "a": {"id": "a", "paper_arxiv_id": "p1", "section": "s", "text": "text a"},
    "b": {"id": "b", "paper_arxiv_id": "p1", "section": "s", "text": "text b"},
    "c": {"id": "c", "paper_arxiv_id": "p2", "section": "s", "text": "text c"},
    "d": {"id": "d", "paper_arxiv_id": "p2", "section": "s", "text": "text d"},
}


def row(cid):
    m = META[cid]
    return (cid, m["paper_arxiv_id"], m["section"], None, m["text"])


def fake_vector(q, n):
    return VEC[:n]


def fake_bm25(q, n):
    return BM25_PAIRS[:n]


@pytest.fixture
def metadata(monkeypatch):
    monkeypatch.setattr(hybrid, "with_metadata", lambda pairs: [
        (cid, META[cid]["paper_arxiv_id"], META[cid]["section"], score,
         META[cid]["text"]) for cid, score in pairs])


def test_hybrid_rrf_known_case(metadata):
    # vector ranks: a=1, b=2, c=3; bm25 ranks: c=1, a=2, d=3
    # RRF: a = 1/61 + 1/62; c = 1/63 + 1/61; b = 1/62; d = 1/63
    expected = {
        "a": 1 / 61 + 1 / 62,
        "c": 1 / 63 + 1 / 61,
        "b": 1 / 62,
        "d": 1 / 63,
    }
    got = hybrid.retrieve("q", 4, search_fn=fake_vector, bm25_fn=fake_bm25)
    scores = {r[0]: r[3] for r in got}
    assert set(scores) == {"a", "c", "b", "d"}
    for cid, s in scores.items():
        assert s == pytest.approx(expected[cid])
    assert [r[0] for r in got] == ["a", "c", "b", "d"]


def test_hybrid_candidates_limit(metadata):
    seen = {}

    def spy_vector(q, n):
        seen["vector"] = n
        return VEC[:n]

    def spy_bm25(q, n):
        seen["bm25"] = n
        return BM25_PAIRS[:n]

    hybrid.retrieve("q", 2, search_fn=spy_vector, bm25_fn=spy_bm25,
                    candidates=2)
    assert seen == {"vector": 2, "bm25": 2}


def test_hybrid_bm25_empty_side(metadata):
    got = hybrid.retrieve("q", 2, search_fn=fake_vector, bm25_fn=lambda q, n: [])
    assert [r[0] for r in got] == ["a", "b"]


def test_hybrid_tiebreak_lexicographic(metadata):
    # construct a genuine tie: both chunks rank 1 on one side and 2 on the other
    vec = [("b", "p1", "s", 0.9, "text b"), ("a", "p1", "s", 0.8, "text a")]
    pairs = [("a", 1.0), ("b", 1.0)]
    got = hybrid.retrieve("q", 2, search_fn=lambda q, n: vec[:n],
                          bm25_fn=lambda q, n: pairs[:n])
    # identical RRF scores -> lexicographic chunk_id order
    assert [r[0] for r in got] == ["a", "b"]


def test_hybrid_k_nonpositive_errors(metadata):
    with pytest.raises(SystemExit):
        hybrid.retrieve("q", 0, search_fn=fake_vector, bm25_fn=fake_bm25)


def test_hybrid_k_exceeds_available(metadata):
    got = hybrid.retrieve("q", 99, search_fn=fake_vector, bm25_fn=fake_bm25)
    assert len(got) == 4
