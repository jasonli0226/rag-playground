"""Advanced retrieval pipeline: vector candidates + cross-encoder rerank."""

from __future__ import annotations

import sys

from rag_playground.rerank import cross_encoder, rerank
from rag_playground.search import vector_search


def _model_fn(question: str, texts: list[str]) -> list[float]:
    model = cross_encoder()
    return [float(s) for s in model.predict([(question, t) for t in texts])]


def retrieve(question: str, k: int, *, search_fn=vector_search,
             rerank_fn=rerank, candidates: int = 25):
    if k <= 0:
        print("error: --k must be positive", file=sys.stderr)
        raise SystemExit(1)
    cand = search_fn(question, candidates)
    scored = rerank_fn(question, cand, model_fn=_model_fn)
    # rerank_fn only scores; ordering and top-k are the pipeline's job
    return sorted(scored, key=lambda row: -row[3])[:k]
