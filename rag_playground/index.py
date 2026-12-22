"""Index command: embed chunks, insert into pgvector, build BM25."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from rag_playground import db
from rag_playground.bm25 import build, save

CACHE_DIR = Path("corpus/cache")

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"  # all-MiniLM-L6-v2 main, resolved 2026-12-29 after the old pin 404'd (repo force-updated)


def open_conn():
    return db.connect_with_dim_check()


def embedder(texts):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_ID, revision=MODEL_REVISION)
    return model.encode(texts, normalize_embeddings=True).tolist()


_LEADING_NUM_RE = re.compile(r"^(?:\d+(?:\.\d+)*|[a-z]\.|[ivxlcdm]+)\s*[.:)]?\s*")


def is_reference_section(section: str) -> bool:
    lowered = _LEADING_NUM_RE.sub("", section.strip().lower(), count=1)
    lowered = lowered.strip().rstrip(".: ").strip()
    return lowered.startswith(("references", "bibliography", "reference list"))


def load_chunks() -> list[dict]:
    path = CACHE_DIR / "chunks.jsonl"
    if not path.exists():
        print(f"error: {path} not found — run `ingest` first", file=sys.stderr)
        raise SystemExit(1)
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def run() -> int:
    chunks = load_chunks()
    kept = [c for c in chunks if not is_reference_section(c.get("section", ""))]
    excluded = len(chunks) - len(kept)
    print(f"excluded {excluded} reference-section chunk(s)")

    texts = [c["text"] for c in kept]
    embeddings = embedder(texts)

    conn = open_conn()
    db.apply_schema(conn)
    # build BM25 before committing pgvector: a pickle-write failure then
    # rolls back the DB instead of leaving fresh vectors with a stale BM25
    index = build(kept, _bm25_cls())
    save(index, CACHE_DIR / "bm25.pkl")
    try:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE chunks")
            for chunk, emb in zip(kept, embeddings):
                cur.execute(
                    """INSERT INTO chunks (id, paper_arxiv_id, section, ordinal, text, embedding)
                       VALUES (%s, %s, %s, %s, %s, %s)""",
                    (chunk["id"], chunk["paper_arxiv_id"], chunk["section"],
                     chunk["ordinal"], chunk["text"], emb),
                )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    print(f"indexed {len(kept)} chunks (pgvector + BM25)")
    return len(kept)


def _bm25_cls():
    from rank_bm25 import BM25Okapi

    return BM25Okapi


if __name__ == "__main__":
    run()
