"""Tests for rag_playground.ingest with an injected text extractor."""

import json

import pytest

from rag_playground import ingest


def fake_extract(pdf_path):
    """Two-page fake: a heading page then a long body page."""
    if "nopaper" in str(pdf_path):
        return []
    return [
        {"size": 14.0, "text": "3 Method"},
        {
            "size": 10.0,
            "text": "word " * 300,  # 1500 chars, forces splitting
        },
    ]


def read_chunks(tmp_path):
    lines = (tmp_path / "chunks.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_ingest_writes_chunks(tmp_path):
    pdf = tmp_path / "1706.03762.pdf"
    pdf.write_bytes(b"%PDF")
    ingest.ingest_pdf(pdf, tmp_path / "chunks.jsonl", fake_extract)
    chunks = read_chunks(tmp_path)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert set(chunk) == {"id", "paper_arxiv_id", "section", "text", "ordinal"}
        assert chunk["text"].strip()
        assert chunk["paper_arxiv_id"] == "1706.03762"
        assert chunk["id"] == f"1706.03762_{chunk['ordinal']}"
    assert chunks[0]["section"] == "3 Method"
    assert chunks[1]["section"] == "3 Method"


def test_chunk_sizes_and_overlap(tmp_path):
    pdf = tmp_path / "1706.03762.pdf"
    pdf.write_bytes(b"%PDF")
    ingest.ingest_pdf(pdf, tmp_path / "chunks.jsonl", fake_extract)
    chunks = read_chunks(tmp_path)
    body = [c for c in chunks if c["ordinal"] > 0]
    assert body, "long body page must produce at least one fixed chunk"
    for chunk in body:
        assert len(chunk["text"]) <= ingest.CHUNK_SIZE + ingest.CHUNK_OVERLAP
    if len(body) >= 2:
        first, second = body[0], body[1]
        # second chunk starts inside the tail region of the first
        tail = first["text"][-ingest.CHUNK_OVERLAP:]
        assert second["text"].strip()[:20] in tail or first["text"].endswith(
            second["text"].strip()[:20]
        )


def test_ingest_missing_cache(tmp_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        ingest.run(cache_dir=tmp_path / "missing", out_path=tmp_path / "chunks.jsonl")
    assert excinfo.value.code == 1
    assert "cache" in capsys.readouterr().out.lower()
