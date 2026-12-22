"""Tests for the project scaffold: CLI entry, compose file, gitignore."""

import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_cli_help_lists_subcommands():
    result = subprocess.run(
        ["uv", "run", "python", "-m", "rag_playground", "--help"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    assert result.returncode == 0
    for name in ("fetch", "ingest"):
        assert name in result.stdout


def test_compose_has_pgvector():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    services = compose["services"]
    db = services["db"]
    assert db["image"].startswith("pgvector/")


def test_cache_ignored():
    result = subprocess.run(
        ["git", "check-ignore", "corpus/cache/foo.pdf"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0
