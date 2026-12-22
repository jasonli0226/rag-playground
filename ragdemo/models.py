"""Bibliographic models and manifest loading."""

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, HttpUrl


class Paper(BaseModel):
    arxiv_id: str
    title: str
    authors: list[str]
    year: int
    license: str
    pdf_url: HttpUrl


MANIFEST_PATH = Path("corpus/manifest.yaml")


@lru_cache
def load_manifest(path: Path = MANIFEST_PATH) -> list[Paper]:
    data = yaml.safe_load(path.read_text())
    return [Paper.model_validate(entry) for entry in data["papers"]]
