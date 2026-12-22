"""Tests for the pipeline CLI subcommand."""

import sys

import pytest

from rag_playground import cli


def run_cli(*argv):
    argv_backup = sys.argv
    sys.argv = ["rag_playground", *argv]
    try:
        cli.main()
    finally:
        sys.argv = argv_backup


def test_cli_lists_pipeline_subcommand():
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["uv", "run", "python", "-m", "rag_playground", "--help"],
        capture_output=True, text=True, cwd=root, check=False,
    )
    assert result.returncode == 0
    assert "pipeline" in result.stdout


def test_cli_invalid_pipeline_type_rejected():
    with pytest.raises(SystemExit):
        run_cli("pipeline", "--type", "nonexistent", "--question", "q")


def test_cli_pipeline_k_nonpositive_errors(monkeypatch, capsys):
    from rag_playground.pipelines import naive

    monkeypatch.setattr(
        cli, "PIPELINES",
        {"naive": naive.retrieve},
    )
    with pytest.raises(SystemExit):
        run_cli("pipeline", "--type", "naive", "--question", "q", "--k", "0")
    assert "--k" in capsys.readouterr().err


def test_cli_pipeline_rejects_candidates_for_naive(monkeypatch, capsys):
    from rag_playground.pipelines import naive

    monkeypatch.setattr(cli, "PIPELINES", {"naive": naive.retrieve})
    with pytest.raises(SystemExit):
        run_cli("pipeline", "--type", "naive", "--question", "q",
                "--candidates", "2")
    assert "--candidates" in capsys.readouterr().err


def test_cli_pipeline_candidates_dispatch(monkeypatch):
    seen = {}

    def spy(q, k, **kwargs):
        seen.update(q=q, k=k, **kwargs)
        return []

    monkeypatch.setattr(cli, "PIPELINES", {"hybrid": spy})
    run_cli("pipeline", "--type", "hybrid", "--question", "q", "--k", "5",
            "--candidates", "7")
    assert seen == {"q": "q", "k": 5, "candidates": 7}


def test_cli_pipeline_dispatch_and_output(monkeypatch, capsys):
    rows = [("a", "p1", "s", 0.9, "some text here")]
    monkeypatch.setattr(cli, "PIPELINES", {
        "naive": lambda q, k, **kw: rows,
    })
    run_cli("pipeline", "--type", "naive", "--question", "q", "--k", "1")
    out = capsys.readouterr().out
    assert out.startswith("a  p1  s  0.9")
    assert "some text here" in out
