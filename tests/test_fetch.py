"""Tests for rag_playground.fetch with an injected httpx client."""

import httpx
import pytest

from rag_playground import fetch
from rag_playground.models import load_manifest

MANIFEST = load_manifest()


class FakeClient:
    """Serves bytes for arxiv_ids in `ok`, raises HTTPError otherwise."""

    def __init__(self, ok: set[str]):
        self.ok = ok
        self.requested: list[str] = []

    def get(self, url: str) -> httpx.Response:
        arxiv_id = str(url).rsplit("/", 1)[-1]
        self.requested.append(arxiv_id)
        if arxiv_id in self.ok:
            return httpx.Response(
                200,
                content=b"%PDF-fake",
                request=httpx.Request("GET", str(url)),
            )
        return httpx.Response(
            404, request=httpx.Request("GET", str(url))
        ).raise_for_status()



def test_fetch_downloads_missing(tmp_path):
    client = FakeClient(ok={p.arxiv_id for p in MANIFEST})
    failures = fetch.fetch_papers(client, tmp_path)
    assert failures == []
    assert len(list(tmp_path.glob("*.pdf"))) == 15


def test_fetch_skips_existing(tmp_path):
    existing = tmp_path / "1706.03762.pdf"
    existing.write_bytes(b"old")
    client = FakeClient(ok={p.arxiv_id for p in MANIFEST if p.arxiv_id != "1706.03762"})
    failures = fetch.fetch_papers(client, tmp_path)
    assert failures == []
    assert "1706.03762" not in client.requested
    assert existing.read_bytes() == b"old"


def test_fetch_reports_failures(tmp_path, capsys):
    client = FakeClient(ok=set())  # every URL fails
    failures = fetch.fetch_papers(client, tmp_path)
    assert len(failures) == 15
    ids = {arxiv_id for arxiv_id, _ in failures}
    assert "1706.03762" in ids
    out = capsys.readouterr().out
    assert "1706.03762" in out
    assert "https://arxiv.org/pdf/1706.03762" in out


def test_fetch_run_exits_nonzero_on_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(
        fetch.httpx,
        "Client",
        lambda **kwargs: _FailingContext(),
    )
    with pytest.raises(SystemExit) as excinfo:
        fetch.run()
    assert excinfo.value.code == 1


class _FailingContext:
    def __enter__(self):
        return FakeClient(ok=set())

    def __exit__(self, *args):
        return False
