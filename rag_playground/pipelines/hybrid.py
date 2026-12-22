"""Hybrid retrieval pipeline: RRF fusion of vector and BM25 rankings."""

from __future__ import annotations

import sys

from rag_playground.search import bm25_search, vector_search, with_metadata

RRF_K = 60


def rrf_fuse(lists):
    """Fuse ranked id lists with Reciprocal Rank Fusion (1-based ranks)."""
    scores = {}
    for ranked in lists:
        for pos, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + pos)
    return scores


def retrieve(question: str, k: int, *, search_fn=vector_search,
             bm25_fn=bm25_search, candidates: int = 50):
    if k <= 0:
        print("error: --k must be positive", file=sys.stderr)
        raise SystemExit(1)
    vec = search_fn(question, candidates)
    bm25_rows = with_metadata(bm25_fn(question, candidates))
    fused = rrf_fuse([[row[0] for row in vec], [row[0] for row in bm25_rows]])
    # ties broken by lexicographic chunk_id for a stable order
    order = sorted(fused, key=lambda cid: (-fused[cid], cid))
    meta = {row[0]: row for row in vec}
    for cid, paper, section, score, text in bm25_rows:
        meta.setdefault(cid, (cid, paper, section, score, text))
    return [(*meta[cid][:3], fused[cid], meta[cid][4]) for cid in order[:k]]
