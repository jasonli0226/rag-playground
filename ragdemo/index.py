"""Index command: embed chunks, insert into pgvector, build BM25."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ragdemo import db
from ragdemo.bm25 import build, save

CACHE_DIR = Path("corpus/cache")

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "b25d303664d7aa3c9d6b2a5f15b57a1f60e0c8b7"  # all-MiniLM-L6-v2 main


def open_conn():
    return db.connect_with_dim_check()


def embedder(texts):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_ID, revision=MODEL_REVISION)
    return model.encode(texts, normalize_embeddings=True).tolist()


def is_reference_section(section: str) -> bool:
    lowered = section.strip().lower()
    # strip a leading section number like "6 ", "6. ", "a. ", "i. ";
    # letters here are roman-numeral markers (i, v, x), so "a." keeps
    # its letter but still loses the ". " — handled by the "." branch
    if len(lowered) > 1 and lowered[0].isdigit() and lowered[1] in ". " or len(lowered) > 2 and lowered[0] in "ivx" and lowered[1] in ". " or len(lowered) > 2 and lowered[0].isalpha() and lowered[1] == ".":
        lowered = lowered[2:]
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

    index = build(kept, _bm25_cls())
    save(index, CACHE_DIR / "bm25.pkl")
    print(f"indexed {len(kept)} chunks (pgvector + BM25)")
    return len(kept)


def _bm25_cls():
    from rank_bm25 import BM25Okapi

    return BM25Okapi


if __name__ == "__main__":
    run()
