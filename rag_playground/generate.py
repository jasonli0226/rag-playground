"""LLM answer generation over retrieved evidence.

Config comes from the environment: RAGPLAYGROUND_LLM_BASE_URL,
RAGPLAYGROUND_LLM_API_KEY, RAGPLAYGROUND_LLM_MODEL. Values are read from the real
environment first, then from a gitignored .env in the working directory.
A missing value stops the run with a clear message; model outputs are
never faked.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx
from dotenv import load_dotenv

http = httpx

MODEL_PIN = "deepseek/deepseek-v4.1-flash-1017"
DEFAULT_TEMPERATURE = 0.0
TIMEOUT = 120.0
EVIDENCE_HEADER = "Retrieved evidence:"


class GenerationError(RuntimeError):
    """The LLM endpoint rejected the request or returned no answer."""


def load_config() -> dict:
    # real environment variables win over .env (override=False)
    load_dotenv(Path(".env"), override=False)
    base_url = os.environ.get("RAGPLAYGROUND_LLM_BASE_URL")
    api_key = os.environ.get("RAGPLAYGROUND_LLM_API_KEY")
    model = os.environ.get("RAGPLAYGROUND_LLM_MODEL", MODEL_PIN)
    missing = [
        name
        for name, value in [
            ("RAGPLAYGROUND_LLM_BASE_URL", base_url),
            ("RAGPLAYGROUND_LLM_API_KEY", api_key),
        ]
        if not value
    ]
    if missing:
        print(
            "error: generation needs "
            f"{', '.join(missing)} set in the environment",
            file=sys.stderr,
        )
        raise SystemExit(1)
    return {
        "base_url": base_url,
        "api_key": api_key,
        "model": model,
        "temperature": DEFAULT_TEMPERATURE,
    }


def build_prompt(question: str, evidence: list[tuple]) -> str:
    lines = [EVIDENCE_HEADER]
    for chunk_id, paper, section, _score, text in evidence:
        lines.append(f"[{chunk_id}] {paper} ({section}): {text}")
    lines.append(f"\nQuestion: {question}")
    lines.append(
        "Answer the question using only the evidence above. "
        "Cite chunk IDs you used, like [chunk_id]."
    )
    return "\n".join(lines)


def chat(messages: list[dict], config: dict) -> tuple[str, dict]:
    """POST a chat-completions request; return (text, usage).

    Raises GenerationError on transport, HTTP, shape, or empty-completion
    failures so callers share one error path.
    """
    try:
        response = httpx.post(
            f"{config['base_url'].rstrip('/')}/chat/completions",
            headers={"Authorization": f"Bearer {config['api_key']}"},
            json={
                "model": config["model"],
                "temperature": config["temperature"],
                "messages": messages,
            },
            timeout=TIMEOUT,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise GenerationError(f"LLM request failed: {exc}") from exc
    payload = response.json()
    if payload.get("error"):
        raise GenerationError(payload["error"].get("message", "unknown error"))
    try:
        text = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        # keys only, not the payload: error bodies can echo request context
        raise GenerationError(
            f"unexpected response shape, top-level keys: {list(payload)}"
        ) from exc
    if text is None:
        # providers return a choice with no content on truncation or refusal
        raise GenerationError(
            "empty completion from endpoint "
            f"(choice keys: {list(payload['choices'][0])})"
        )
    return text, payload.get("usage", {})


def answer(question: str, evidence: list[tuple] | None = None,
           config: dict | None = None) -> dict:
    evidence = evidence or []
    config = config or load_config()
    text, usage = chat(
        [{"role": "user", "content": build_prompt(question, evidence)}],
        config)
    return {
        "text": text,
        "model": config["model"],
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        },
    }
