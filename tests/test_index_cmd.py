"""Tests for the index command (embed, insert, BM25 build)."""

import json

import pytest

from rag_playground import index as index_mod

CHUNKS = [
    {"id": "1706.03762_0", "paper_arxiv_id": "1706.03762",
     "section": "abstract", "text": "attention is all you need", "ordinal": 0},
    {"id": "1706.03762_1", "paper_arxiv_id": "1706.03762",
     "section": "6 References", "text": "vaswani et al 2014", "ordinal": 1},
    {"id": "1810.04805_0", "paper_arxiv_id": "1810.04805",
     "section": "1 Introduction", "text": "BERT_LARGE outperforms", "ordinal": 0},
]


@pytest.fixture
def cache(tmp_path, monkeypatch):
    (tmp_path / "chunks.jsonl").write_text(
        "".join(json.dumps(c) + "\n" for c in CHUNKS)
    )
    monkeypatch.setattr(index_mod, "CACHE_DIR", tmp_path)
    return tmp_path


def fake_embed(texts):
    return [[float(len(t)), 0.0, 1.0] for t in texts]


class RecordingCursor:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.conn.queries.append(sql if params is None else (sql, params))


class RecordingConn:
    def __init__(self):
        self.queries = []
        self.commits = 0

    def cursor(self):
        return RecordingCursor(self)

    def commit(self):
        self.commits += 1


def test_index_embeds_all_chunks(cache, monkeypatch):
    conn = RecordingConn()
    monkeypatch.setattr(index_mod, "open_conn", lambda: conn)
    monkeypatch.setattr(index_mod, "embedder", fake_embed)
    count = index_mod.run()
    assert count == 2  # reference chunk excluded
    inserts = [q for q in conn.queries if isinstance(q, tuple)]
    assert len(inserts) == 2
    sql, params = inserts[0]
    assert "INSERT INTO chunks" in sql
    assert params[0] == "1706.03762_0"
    assert params[-1] == fake_embed(["attention is all you need"])[0]


def test_index_excludes_references_and_counts(cache, capsys, monkeypatch):
    conn = RecordingConn()
    monkeypatch.setattr(index_mod, "open_conn", lambda: conn)
    monkeypatch.setattr(index_mod, "embedder", fake_embed)
    index_mod.run()
    out = capsys.readouterr().out
    assert "1" in out and "reference" in out.lower()
    inserted_ids = [q[1][0] for q in conn.queries if isinstance(q, tuple)]
    assert "1706.03762_1" not in inserted_ids


def test_index_writes_bm25_pickle(cache, monkeypatch):
    conn = RecordingConn()
    monkeypatch.setattr(index_mod, "open_conn", lambda: conn)
    monkeypatch.setattr(index_mod, "embedder", fake_embed)
    index_mod.run()
    path = cache / "bm25.pkl"
    assert path.exists()
    # separate load, as a later process would
    import pickle
    d = pickle.loads(path.read_bytes())
    assert d["ids"] == ["1706.03762_0", "1810.04805_0"]
    assert "bm25" in d and "tokenized_corpus" in d


def test_index_rebuild_is_atomic(cache, monkeypatch):
    conn = RecordingConn()
    monkeypatch.setattr(index_mod, "open_conn", lambda: conn)
    monkeypatch.setattr(index_mod, "embedder", fake_embed)
    index_mod.run()
    index_mod.run()
    sqls = [q if isinstance(q, str) else q[0] for q in conn.queries]
    joined = "\n".join(sqls)
    assert "TRUNCATE TABLE chunks" in joined
    # apply_schema commits once, the refill once — two commits per run
    assert conn.commits == 4


def test_index_missing_chunks_file_fails(cache, monkeypatch):
    (cache / "chunks.jsonl").unlink()
    with pytest.raises(SystemExit):
        index_mod.run()


def test_index_applies_schema_before_inserts(cache, monkeypatch):
    conn = RecordingConn()
    monkeypatch.setattr(index_mod, "open_conn", lambda: conn)
    monkeypatch.setattr(index_mod, "embedder", fake_embed)
    index_mod.run()
    sqls = [q if isinstance(q, str) else q[0] for q in conn.queries]
    joined = "\n".join(sqls)
    assert joined.index("CREATE TABLE IF NOT EXISTS chunks") < joined.index("TRUNCATE TABLE chunks")
    assert joined.index("CREATE TABLE IF NOT EXISTS chunks") < joined.index("INSERT INTO chunks")


def test_index_rolls_back_on_insert_failure(cache, monkeypatch):
    class FailingCursor(RecordingCursor):
        def __init__(self, conn):
            super().__init__(conn)
            self.inserts = 0

        def execute(self, sql, params=None):
            if sql.startswith("INSERT INTO chunks"):
                self.inserts += 1
                if self.inserts == 2:
                    raise RuntimeError("disk full")
            super().execute(sql, params)

    class FailingConn(RecordingConn):
        def cursor(self):
            return FailingCursor(self)

        def rollback(self):
            self.rollbacks += 1

    conn = FailingConn()
    conn.rollbacks = 0
    monkeypatch.setattr(index_mod, "open_conn", lambda: conn)
    monkeypatch.setattr(index_mod, "embedder", fake_embed)
    with pytest.raises(RuntimeError):
        index_mod.run()
    # schema commit happened (apply_schema), but the refill transaction
    # never reached commit — no TRUNCATE commit after the schema one
    assert conn.commits == 1
    assert conn.rollbacks == 1
    sqls = [q if isinstance(q, str) else q[0] for q in conn.queries]
    inserts = [s for s in sqls if s.startswith("INSERT INTO chunks")]
    assert len(inserts) == 1  # first insert ran, second raised


@pytest.mark.parametrize("section,excluded", [
    ("6 References", True),
    ("6. References", True),
    ("10 References", True),
    ("10. References", True),
    ("iv. References", True),
    ("REFERENCES", True),
    ("References and Further Reading", True),
    ("Bibliography", True),
    ("references", True),
    ("a. References", True),
    ("i. references", True),
    ("2 Related Work", False),
    ("reference architectures", False),
    ("cross-references in the text", False),
    ("1 Introduction", False),
])
def test_reference_section_predicate(section, excluded):
    assert index_mod.is_reference_section(section) is excluded
