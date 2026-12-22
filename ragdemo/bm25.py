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
# a whole identifier: runs joined by `.`, `-`, `/`, `_`
_IDENT_RE = re.compile(r"[A-Za-z0-9]+(?:[./_-][A-Za-z0-9]+)+")


def tokenize(text: str) -> list[str]:
    """Split text into BM25 terms.

    Lowercase maximal alphanumeric runs, plus the whole identifier for
    tokens joined by `.`, `-`, `/`, `_` (e.g. `vit-l/16`). Ordinary runs
    keep their natural multiplicity; the whole-identifier form is
    emitted at most once per chunk so BM25 term frequency comes from the
    real text, not from our identifier rule.
    """
    tokens = _SPLIT_RE.findall(text.lower())
    identifiers: set[str] = set()

    for match in _IDENT_RE.finditer(text.lower()):
        whole = match.group(0)
        if whole not in identifiers:
            identifiers.add(whole)
            tokens.append(whole)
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
