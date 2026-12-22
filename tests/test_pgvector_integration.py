"""Opt-in integration test against a real pgvector database.

Run only when RAGDEMO_PGVECTOR_TEST=1 and the compose database is up:

    RAGDEMO_PGVECTOR_TEST=1 uv run pytest -m pgvector
"""

import os

import pytest

pytestmark = pytest.mark.pgvector

requires_db = pytest.mark.skipif(
    os.environ.get("RAGDEMO_PGVECTOR_TEST") != "1",
    reason="set RAGDEMO_PGVECTOR_TEST=1 with docker compose up to run",
)


@pytest.fixture
def conn():
    from ragdemo import db

    if not db.database_url():
        pytest.skip("no DATABASE_URL")
    c = db.connect()
    db.apply_schema(c)
    yield c
    with c.cursor() as cur:
        cur.execute("TRUNCATE TABLE chunks")
    c.commit()


@requires_db
def test_pgvector_integration_roundtrip(conn):
    from ragdemo import db

    db.check_embedding_dim(conn)
    vec = [0.1] * db.EMBEDDING_DIM
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO chunks (id, paper_arxiv_id, section, ordinal, text, embedding)
               VALUES (%s, %s, %s, %s, %s, %s)""",
            ("test_0", "9999.99999", "test section", 0, "embedding round trip", vec),
        )
    conn.commit()
    with conn.cursor() as cur:
        cur.execute(
            """SELECT id, paper_arxiv_id, section, text,
                      1 - (embedding <=> %s) AS score
               FROM chunks ORDER BY embedding <=> %s LIMIT 1""",
            (vec, vec),
        )
        row = cur.fetchone()
    assert row is not None
    assert row[0] == "test_0"
    assert row[1] == "9999.99999"
    assert row[2] == "test section"
    assert row[3] == "embedding round trip"
    assert row[4] == pytest.approx(1.0, abs=1e-6)
