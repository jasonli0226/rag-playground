"""Postgres connection and pgvector schema for the chunk index."""

from __future__ import annotations

import os

EMBEDDING_DIM = 384  # all-MiniLM-L6-v2

DEFAULT_DATABASE_URL = "postgres://rag_playground:rag_playground@localhost:5432/rag_playground"

SCHEMA_SQL = [
    "CREATE EXTENSION IF NOT EXISTS vector",
    """
    CREATE TABLE IF NOT EXISTS chunks (
        id text PRIMARY KEY,
        paper_arxiv_id text NOT NULL,
        section text NOT NULL DEFAULT '',
        ordinal int NOT NULL,
        text text NOT NULL,
        embedding vector(384) NOT NULL,
        UNIQUE (paper_arxiv_id, ordinal)
    )
    """,
]


class DimConflict(RuntimeError):
    pass


def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


def connect():
    import psycopg

    return psycopg.connect(database_url())


def check_embedding_dim(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """SELECT format_type(a.atttypid, a.atttypmod)
               FROM pg_attribute a
               WHERE a.attrelid = to_regclass('chunks')
                 AND a.attname = 'embedding'"""
        )
        row = cur.fetchone()
    if row is None:
        return  # table does not exist yet
    found = int(row[0].removeprefix("vector(").removesuffix(")"))
    if found != EMBEDDING_DIM:
        raise DimConflict(
            f"chunks.embedding dim {found} != expected {EMBEDDING_DIM}"
        )


def apply_schema(conn) -> None:
    with conn.cursor() as cur:
        for sql in SCHEMA_SQL:
            cur.execute(sql)
    conn.commit()


def connect_with_dim_check():
    conn = connect()
    check_embedding_dim(conn)
    return conn
