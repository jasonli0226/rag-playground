"""Tests for the generation slice: config check, LLM client, ask command."""

from pathlib import Path

import pytest
import yaml

from rag_playground import generate


def test_missing_env_vars_fail_with_clear_error(tmp_path, monkeypatch, capsys):
    # run outside the repo so a developer's real .env cannot satisfy config
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RAGPLAYGROUND_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("RAGPLAYGROUND_LLM_API_KEY", raising=False)
    monkeypatch.delenv("RAGPLAYGROUND_LLM_MODEL", raising=False)
    with pytest.raises(SystemExit):
        generate.load_config()
    assert "RAGPLAYGROUND_LLM" in capsys.readouterr().err


def test_config_defaults_model_pin_and_temp(monkeypatch):
    monkeypatch.setenv("RAGPLAYGROUND_LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("RAGPLAYGROUND_LLM_API_KEY", "sk-test")
    monkeypatch.delenv("RAGPLAYGROUND_LLM_MODEL", raising=False)
    config = generate.load_config()
    assert config["model"] == "deepseek/deepseek-v4.1-flash-1017"
    assert config["temperature"] == 0.0


def test_generate_answer_posts_chat_completion(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured.update(url=url, json=json)
        payload = {"choices": [{"message": {"content": "Adam, 4000 steps"}}],
                   "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        return FakeResponse(payload)

    monkeypatch.setenv("RAGPLAYGROUND_LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("RAGPLAYGROUND_LLM_API_KEY", "sk-test")
    monkeypatch.setattr(generate.http, "post", fake_post)
    answer = generate.answer("Q", evidence=[("c1", "p", "s", 0.9, "text")])
    assert answer["text"] == "Adam, 4000 steps"
    assert answer["usage"] == {"prompt_tokens": 10, "completion_tokens": 5}
    assert captured["url"].endswith("/chat/completions")
    messages = captured["json"]["messages"]
    assert captured["json"]["temperature"] == 0.0
    assert "text" in messages[-1]["content"]


def test_generate_empty_content_is_clear_error(monkeypatch):
    monkeypatch.setenv("RAGPLAYGROUND_LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("RAGPLAYGROUND_LLM_API_KEY", "sk-test")
    monkeypatch.setattr(
        generate.http, "post",
        lambda *a, **kw: FakeResponse(
            {"choices": [{"message": {"content": None}}]}),
    )
    with pytest.raises(generate.GenerationError, match="empty completion"):
        generate.answer("Q", evidence=[])


def test_generate_error_is_clear(monkeypatch):
    monkeypatch.setenv("RAGPLAYGROUND_LLM_BASE_URL", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("RAGPLAYGROUND_LLM_API_KEY", "sk-test")
    monkeypatch.setattr(
        generate.http, "post",
        lambda *a, **kw: FakeResponse({"error": {"message": "nope"}}),
    )
    with pytest.raises(generate.GenerationError, match="nope"):
        generate.answer("Q", evidence=[])


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx

            raise httpx.HTTPStatusError(
                f"{self.status_code}", request=None, response=None
            )

    def json(self):
        return self._payload


def test_questions_yaml_loads_and_anchors_exist():
    path = Path("questions/questions.yaml")
    data = yaml.safe_load(path.read_text())
    questions = data["questions"]
    assert [q["id"] for q in questions] == ["Q1", "Q2", "Q3", "Q4", "Q5"]
    chunks_path = Path("corpus/cache/chunks.jsonl")
    if not chunks_path.exists():
        # chunks.jsonl is gitignored; this check needs a local ingest
        pytest.skip("corpus/cache/chunks.jsonl not ingested on this machine")
    chunk_ids = {
        line.split('"id": "')[1].split('"')[0]
        for line in chunks_path.read_text().splitlines()
    }
    for q in questions:
        assert q["gold"], f"{q['id']} has no gold evidence"
        missing = [c for c in q["gold"] if c not in chunk_ids]
        assert not missing, f"{q['id']} gold chunks not in corpus: {missing}"
