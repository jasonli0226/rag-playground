"""Search command: query the pgvector index or the BM25 index."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ragdemo.bm25 import load, tokenize

CACHE_DIR = Path("corpus/cache")
BM25_PATH = CACHE_DIR / "bm25.pkl"
SEARCH_N = 5


def open_conn():
    from ragdemo import db

    return db.connect_with_dim_check()


def query_embedder(query: str) -> list[float]:
    from ragdemo.index import embedder

    return embedder([query])[0]


def vector_search(query: str, n: int) -> list[tuple]:
    try:
        conn = open_conn()
    except Exception as exc:
        print(f"error: database unreachable: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    embedding = query_embedder(query)
    with conn.cursor() as cur:
        cur.execute(
            """SELECT id, paper_arxiv_id, section, 1 - (embedding <=> %s) AS score, text
               FROM chunks
               ORDER BY embedding <=> %s
               LIMIT %s""",
            (embedding, embedding, n),
        )
        rows = cur.fetchall()
    if not rows:
        print("error: chunks table is empty — run `index` first", file=sys.stderr)
        raise SystemExit(1)
    return rows


def load_index() -> dict:
    if not BM25_PATH.exists():
        print(
            f"error: {BM25_PATH} not found — run `index` first", file=sys.stderr
        )
        raise SystemExit(1)
    return load(BM25_PATH)


def bm25_search(query: str, n: int) -> list[tuple]:
    index = load_index()
    return rank(index, query)[:n]


def rank(index: dict, query: str) -> list[tuple]:
    """Rank matching chunks for a query; (chunk_id, score), best first.

    Zero-score (non-matching) chunks are dropped so small corpora do not
    pad results with unrelated text.
    """
    tokens = tokenize(query)
    scores = index["bm25"].get_scores(tokens)
    ranked = sorted(zip(index["ids"], scores), key=lambda p: -p[1])
    return [(cid, s) for cid, s in ranked if s > 0]


def run(query: str, n: int, mode: str) -> None:
    if n <= 0:
        print("error: --n must be positive", file=sys.stderr)
        raise SystemExit(1)
    if mode == "vector":
        results = vector_search(query, n)
    else:
        results = bm25_search(query, n)
    for chunk_id, paper, section, score, text in _with_text(results, mode):
        snippet = text[:120].replace("\n", " ")
        print(f"{chunk_id}  {paper}  {section}  {score:.4f}  {snippet}")


def _with_text(results, mode: str):
    if mode == "vector":
        return results
    # BM25 results carry (id, score); metadata comes from chunks.jsonl
    meta = {c["id"]: c for c in _load_chunks_for_metadata()}
    out = []
    for chunk_id, score in results:
        chunk = meta.get(chunk_id)
        if chunk is None:
            print(
                "error: bm25.pkl is stale relative to chunks.jsonl — "
                "re-run `index`",
                file=sys.stderr,
            )
            raise SystemExit(1)
        out.append((chunk_id, chunk["paper_arxiv_id"], chunk["section"], score, chunk["text"]))
    return out


def _load_chunks_for_metadata() -> list[dict]:
    path = CACHE_DIR / "chunks.jsonl"
    if not path.exists():
        print(f"error: {path} not found — run `ingest` first", file=sys.stderr)
        raise SystemExit(1)
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]
