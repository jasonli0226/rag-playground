"""Cross-encoder reranking for the advanced pipeline."""

from __future__ import annotations

MODEL_ID = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# Pinned like the embedder in rag_playground.index; resolve at first real run
# and record in README.
MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"  # ms-marco-MiniLM-L-6-v2 main, resolved from HF hub 2026-12-28


def rerank(question: str, chunks, model_fn):
    """Score (question, chunk_text) pairs and return chunks best-first.

    `model_fn(question, texts) -> list[float]` is injectable for tests;
    the real one wraps a CrossEncoder.
    """
    texts = [c[4] for c in chunks]
    scores = model_fn(question, texts)
    ranked = sorted(zip(chunks, scores), key=lambda pair: -pair[1])
    # rerank score replaces the vector score in the chunk row
    return [(c[0], c[1], c[2], score, c[4]) for c, score in ranked]


def cross_encoder():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(MODEL_ID, revision=MODEL_REVISION)
