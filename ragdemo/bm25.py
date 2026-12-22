"""BM25 tokenizer and index persistence.

Tokenizer choice (recorded per DESIGN.md §5.3): lowercase, maximal
alphanumeric runs; identifier-style tokens joined by `.`, `-`, `/`, `_`
are additionally emitted whole (split runs first, then the whole
identifier), so a query like `ViT-L/16` matches exactly while its parts
still match ordinary text.
"""

from __future__ import annotations

import re
from pathlib import Path

_SPLIT_RE = re.compile(r"[A-Za-z0-9]+")
# a whole identifier must contain a separator char and a digit
_IDENT_RE = re.compile(r"[A-Za-z0-9]+(?:[./_-][A-Za-z0-9]+)+")


def _is_identifier_with_digit(token: str) -> bool:
    return bool(_IDENT_RE.fullmatch(token)) and any(c.isdigit() for c in token)


def _is_identifier(token: str) -> bool:
    return bool(_IDENT_RE.fullmatch(token))


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()

    def add(tok: str) -> None:
        if tok and tok not in seen:
            seen.add(tok)
            tokens.append(tok)

    lowered = text.lower()
    for run in _SPLIT_RE.findall(lowered):
        add(run)

    for match in _IDENT_RE.finditer(lowered):
        whole = match.group(0)
        if _is_identifier(whole):
            # part runs already added above; the whole identifier is
            # appended after them (order does not affect BM25 scoring,
            # but keeps exact-identifier terms identifiable)
            add(whole)
    return tokens


def build(chunks: list[dict], bm25_cls) -> dict:
    """Build the index dict; `bm25_cls` is rank_bm25.BM25Okapi (injected)."""
    ids = [c["id"] for c in chunks]
    tokenized = [tokenize(c["text"]) for c in chunks]
    return {"ids": ids, "tokenized_corpus": tokenized, "bm25": bm25_cls(tokenized)}


def save(index: dict, path: Path) -> None:
    import pickle

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(index))


def load(path: Path) -> dict:
    import pickle

    return pickle.loads(path.read_bytes())
