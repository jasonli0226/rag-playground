"""Tests for the Postgres schema and connection handling."""

import pytest

from rag_playground import db


class FakeCursor:
    def __init__(self, recorder):
        self.recorder = recorder

    def execute(self, sql):
        self.recorder.append(sql)

    def fetchone(self):
        return ("vector(384)",)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeConn:
    def __init__(self):
        self.queries = []
        self.committed = False

    def cursor(self):
        return FakeCursor(self.queries)

    def commit(self):
        self.committed = True


def test_schema_sql_creates_chunks_table():
    conn = FakeConn()
    db.apply_schema(conn)
    sql = "\n".join(conn.queries)
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "CREATE TABLE IF NOT EXISTS chunks" in sql
    for col in ("id", "paper_arxiv_id", "section", "ordinal", "text", "embedding"):
        assert col in sql
    assert "vector(384)" in sql
    assert "UNIQUE (paper_arxiv_id, ordinal)" in sql


def test_index_unreachable_db_fails(monkeypatch):
    monkeypatch.setattr(db, "connect", lambda: (_ for _ in ()).throw(ConnectionError("refused")))
    with pytest.raises(ConnectionError):
        db.connect_with_dim_check()


def test_index_dim_conflict_fails():
    class BadDimCursor(FakeCursor):
        def fetchone(self):
            return ("vector(768)",)

    class BadDimConn(FakeConn):
        def cursor(self):
            return BadDimCursor(self.queries)

    with pytest.raises(db.DimConflict) as exc:
        db.check_embedding_dim(BadDimConn())
    assert "384" in str(exc.value)
    assert "768" in str(exc.value)
