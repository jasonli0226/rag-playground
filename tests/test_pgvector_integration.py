"""Opt-in integration test against a real pgvector database.

Run only when RAGPLAYGROUND_PGVECTOR_TEST=1 and the compose database is up:

    RAGPLAYGROUND_PGVECTOR_TEST=1 uv run pytest -m pgvector
"""

import os

import pytest

pytestmark = pytest.mark.pgvector

requires_db = pytest.mark.skipif(
    os.environ.get("RAGPLAYGROUND_PGVECTOR_TEST") != "1",
    reason="set RAGPLAYGROUND_PGVECTOR_TEST=1 with docker compose up to run",
)


@pytest.fixture
def conn():
    from rag_playground import db

    if not db.database_url():
        pytest.skip("no DATABASE_URL")
    c = db.connect()
    db.apply_schema(c)
    # Tests assume an empty table; the real index may be loaded.
    with c.cursor() as cur:
        cur.execute("TRUNCATE TABLE chunks")
    c.commit()
    yield c
    with c.cursor() as cur:
        cur.execute("TRUNCATE TABLE chunks")
    c.commit()


@requires_db
def test_pgvector_integration_roundtrip(conn):
    from rag_playground import db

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
                      1 - (embedding <=> %s::vector) AS score
               FROM chunks ORDER BY embedding <=> %s::vector LIMIT 1""",
            (vec, vec),
        )
        row = cur.fetchone()
    assert row is not None
    assert row[0] == "test_0"
    assert row[1] == "9999.99999"
    assert row[2] == "test section"
    assert row[3] == "embedding round trip"
    assert row[4] == pytest.approx(1.0, abs=1e-6)


@requires_db
def test_vector_search_casts_query_to_vector(conn):
    # pgvector has no <=> operator for float lists; the query must be
    # cast to vector for the search to run at all (regression for the
    # "operator does not exist: vector <=> double precision[]" failure).
    from rag_playground import db
    from rag_playground.search import vector_search

    db.check_embedding_dim(conn)
    vec = [1.0] + [0.0] * (db.EMBEDDING_DIM - 1)
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO chunks (id, paper_arxiv_id, section, ordinal, text, embedding)
               VALUES (%s, %s, %s, %s, %s, %s)""",
            ("test_1", "8888.88888", "cast test", 0, "cast regression", vec),
        )
    conn.commit()
    rows = vector_search("anything", 1)
    assert len(rows) == 1
    assert rows[0][0] == "test_1"
