"""Tests for .env loading of the generation config."""

import pytest

from rag_playground import generate


def test_dotenv_file_populates_config(tmp_path, monkeypatch):
    monkeypatch.delenv("RAGPLAYGROUND_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("RAGPLAYGROUND_LLM_API_KEY", raising=False)
    (tmp_path / ".env").write_text(
        "RAGPLAYGROUND_LLM_BASE_URL=https://openrouter.ai/api/v1\n"
        "RAGPLAYGROUND_LLM_API_KEY=sk-test\n"
    )
    monkeypatch.chdir(tmp_path)
    config = generate.load_config()
    assert config["base_url"] == "https://openrouter.ai/api/v1"
    assert config["api_key"] == "sk-test"


def test_real_env_wins_over_dotenv_file(tmp_path, monkeypatch):
    monkeypatch.setenv("RAGPLAYGROUND_LLM_API_KEY", "from-env")
    (tmp_path / ".env").write_text(
        "RAGPLAYGROUND_LLM_BASE_URL=https://openrouter.ai/api/v1\n"
        "RAGPLAYGROUND_LLM_API_KEY=from-file\n"
    )
    monkeypatch.chdir(tmp_path)
    config = generate.load_config()
    assert config["api_key"] == "from-env"


def test_missing_dotenv_still_clear_error(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("RAGPLAYGROUND_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("RAGPLAYGROUND_LLM_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        generate.load_config()
    assert "RAGPLAYGROUND_LLM" in capsys.readouterr().err
