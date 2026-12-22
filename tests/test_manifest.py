"""Tests for corpus/manifest.yaml and rag_playground.models."""

import re
from pathlib import Path

import yaml

from rag_playground.models import Paper, load_manifest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "corpus" / "manifest.yaml"

ARXIV_ID = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$")


def load_raw() -> list[dict]:
    return yaml.safe_load(MANIFEST.read_text())["papers"]


def test_manifest_has_15_valid_papers():
    papers = load_manifest(MANIFEST)
    assert len(papers) == 15
    for paper in papers:
        assert isinstance(paper, Paper)
        assert ARXIV_ID.match(paper.arxiv_id)
        assert str(paper.pdf_url).endswith(paper.arxiv_id)
        assert paper.title
        assert paper.authors
        assert 2010 <= paper.year <= 2026
        assert "nonexclusive-distrib" in paper.license


def test_manifest_ids_unique():
    ids = [p["arxiv_id"] for p in load_raw()]
    assert len(ids) == len(set(ids))


def test_manifest_stores_no_abstracts():
    for entry in load_raw():
        assert "abstract" not in entry
        assert "excerpt" not in entry
