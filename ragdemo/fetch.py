"""Fetch papers listed in corpus/manifest.yaml into corpus/cache/."""

import sys
from pathlib import Path

import httpx
import yaml

from ragdemo.models import load_manifest

CACHE_DIR = Path("corpus/cache")


def fetch_papers(client: httpx.Client, cache_dir: Path) -> list[tuple[str, str]]:
    """Download missing PDFs; return (arxiv_id, url) pairs that failed."""
    failures: list[tuple[str, str]] = []
    cache_dir.mkdir(parents=True, exist_ok=True)
    for paper in load_manifest():
        dest = cache_dir / f"{paper.arxiv_id}.pdf"
        if dest.exists():
            continue
        try:
            response = client.get(paper.pdf_url)
            response.raise_for_status()
            dest.write_bytes(response.content)
        except httpx.HTTPError as exc:
            failures.append((paper.arxiv_id, paper.pdf_url))
            print(f"FAILED {paper.arxiv_id} {paper.pdf_url}: {exc}")
    return failures


def run() -> None:
    with httpx.Client(follow_redirects=True, timeout=60) as client:
        failures = fetch_papers(client, CACHE_DIR)
    if failures:
        print(f"{len(failures)} paper(s) could not be fetched:")
        for arxiv_id, url in failures:
            print(f"  {arxiv_id} {url}")
        sys.exit(1)
