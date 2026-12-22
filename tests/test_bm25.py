"""Tests for the BM25 tokenizer and index persistence."""

from rag_playground.bm25 import tokenize


def test_tokenizer_keeps_identifiers_whole():
    tokens = tokenize("ViT-L/16 and BERT_LARGE embeddings")
    assert "vit-l/16" in tokens
    assert "bert_large" in tokens
    # parts are emitted alongside the whole identifier
    assert {"vit", "l", "16"} <= set(tokens)
    assert {"bert", "large"} <= set(tokens)
    # parts come first, whole identifier appended after
    assert tokens.index("bert") < tokens.index("bert_large")
    assert tokens == [t.lower() for t in tokens]


def test_tokenizer_pure_digits_kept():
    tokens = tokenize("arXiv 1706.03762 has 7 pages")
    assert "1706" in tokens
    assert "03762" in tokens
    assert "7" in tokens


def test_tokenizer_no_duplicate_emission():
    # the whole-identifier form is emitted once even when it occurs twice
    tokens = tokenize("1706.03762 and 1706.03762")
    assert tokens.count("1706.03762") == 1


def test_tokenizer_keeps_term_frequency():
    tokens = tokenize("attention attention attention")
    assert tokens.count("attention") == 3


def test_tokenizer_uppercase_without_digits():
    tokens = tokenize("BERT_LARGE")
    assert tokens == ["bert", "large", "bert_large"]