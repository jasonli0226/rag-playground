"""Tests for the index command (embed, insert, BM25 build)."""

import json

import pytest

from ragdemo import index as index_mod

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
    first_run = conn.queries[:]
    sqls = [q if isinstance(q, str) else q[0] for q in first_run]
    assert "TRUNCATE TABLE chunks" in "\n".join(sqls)
    assert conn.commits == 2


def test_index_missing_chunks_file_fails(cache, monkeypatch):
    (cache / "chunks.jsonl").unlink()
    with pytest.raises(SystemExit):
        index_mod.run()


@pytest.mark.parametrize("section,excluded", [
    ("6 References", True),
    ("6. References", True),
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
