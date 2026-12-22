"""Tests for the advanced retrieval pipeline (cross-encoder rerank)."""

import pytest

from rag_playground.pipelines import advanced

VEC = [
    ("a", "p1", "s", 0.9, "text a"),
    ("b", "p1", "s", 0.8, "text b"),
    ("c", "p2", "s", 0.7, "text c"),
]


def fake_vector(q, n):
    return VEC[:n]


def test_advanced_reranks_candidates():
    calls = {}

    def fake_rerank(question, chunks, model_fn=None):
        calls["chunks"] = [c[0] for c in chunks]
        order = {"c": 0.99, "a": 0.5, "b": 0.1}
        return [(*c[:3], order[c[0]], c[4]) for c in chunks]

    got = advanced.retrieve("q", 2, search_fn=fake_vector, rerank_fn=fake_rerank)
    # all candidates went to the reranker
    assert calls["chunks"] == ["a", "b", "c"]
    # top-k by rerank score, rerank score in the score field
    assert [(r[0], r[3]) for r in got] == [("c", 0.99), ("a", 0.5)]


def test_advanced_candidates_default_and_override():
    seen = {}

    def spy_rerank(question, chunks, model_fn=None):
        seen["n"] = len(chunks)
        return [(*c[:3], 1.0, c[4]) for c in chunks]

    advanced.retrieve("q", 1, search_fn=fake_vector, rerank_fn=spy_rerank)
    assert seen["n"] == 3
    advanced.retrieve("q", 1, search_fn=fake_vector, rerank_fn=spy_rerank,
                      candidates=2)
    assert seen["n"] == 2


def test_advanced_k_nonpositive_errors():
    with pytest.raises(SystemExit):
        advanced.retrieve("q", 0, search_fn=fake_vector)


def test_advanced_k_exceeds_available():
    got = advanced.retrieve("q", 99, search_fn=fake_vector,
                            rerank_fn=lambda q, chunks, model_fn=None: [
                                (*c[:3], 1.0, c[4]) for c in chunks])
    assert len(got) == 3
