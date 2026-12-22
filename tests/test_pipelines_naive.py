"""Tests for the naive retrieval pipeline."""

import pytest

from rag_playground.pipelines import naive

VECTOR_ROWS = [
    ("1706.03762_0", "1706.03762", "abstract", 0.91, "attention is all you need"),
    ("1810.04805_0", "1810.04805", "1 Introduction", 0.82, "BERT_LARGE outperforms"),
    ("1601.06705_0", "1601.06705", "3 Model", 0.70, "ViT-L/16 is a variant"),
]


def fake_vector_search(query, n):
    return VECTOR_ROWS[:n]


def test_naive_returns_vector_topk():
    assert naive.retrieve("attention", 2, search_fn=fake_vector_search) == VECTOR_ROWS[:2]


def test_naive_k_exceeds_available_returns_all():
    assert naive.retrieve("attention", 99, search_fn=fake_vector_search) == VECTOR_ROWS


def test_naive_k_nonpositive_errors():
    with pytest.raises(SystemExit):
        naive.retrieve("attention", 0, search_fn=fake_vector_search)
