"""Naive retrieval pipeline: top-k vector search."""

from __future__ import annotations

import sys

from rag_playground.search import vector_search


def retrieve(question: str, k: int, *, search_fn=vector_search):
    if k <= 0:
        print("error: --k must be positive", file=sys.stderr)
        raise SystemExit(1)
    return search_fn(question, k)
