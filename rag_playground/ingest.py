"""Extract text from cached PDFs and write chunks to JSONL."""

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rag_playground.models import load_manifest

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
MIN_CHUNK_CHARS = 80

Page = dict[str, Any]
ExtractFn = Callable[[Path], list[Page]]


def split_fixed(text: str) -> list[str]:
    """Split text into ~CHUNK_SIZE chunks with ~CHUNK_OVERLAP of overlap,
    breaking at whitespace."""
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + CHUNK_SIZE - CHUNK_OVERLAP, end)
            if cut > start:
                end = cut
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start = end if end > start else start + 1
        if end >= len(text):
            break
    return chunks


def extract_pages(pdf_path: Path) -> list[Page]:
    """Real extraction via pymupdf; one dict per text block."""
    import pymupdf

    pages: list[Page] = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            blocks = page.get_text("dict")["blocks"]
            for block in blocks:
                lines: list[str] = []
                size = 0.0
                for line in block.get("lines", []):
                    text = "".join(span["text"] for span in line["spans"]).strip()
                    if text:
                        lines.append(text)
                        size = max(size, max(span["size"] for span in line["spans"]))
                if lines:
                    pages.append({"size": size, "text": "\n".join(lines)})
    return pages


def page_to_chunks(
    pages: list[Page], paper_arxiv_id: str, heading_size: float = 12.0
) -> list[dict[str, Any]]:
    """Turn ordered pages into chunk records; larger text starts a section."""
    chunks: list[dict[str, Any]] = []
    ordinal = 0
    section = "front matter"
    for page in pages:
        if page["size"] >= heading_size and len(page["text"]) < 100:
            section = page["text"].replace("\n", " ")
            continue
        if page["size"] >= heading_size and len(page["text"]) >= 100:
            pieces = [page["text"]]
        else:
            pieces = split_fixed(page["text"])
        for piece in pieces:
            chunks.append(
                {
                    "id": f"{paper_arxiv_id}_{ordinal}",
                    "paper_arxiv_id": paper_arxiv_id,
                    "section": section,
                    "text": piece,
                    "ordinal": ordinal,
                }
            )
            ordinal += 1
    return chunks


def ingest_pdf(pdf_path: Path, out_path: Path, extract: ExtractFn) -> list[dict]:
    pages = extract(pdf_path)
    arxiv_id = pdf_path.stem
    chunks = page_to_chunks(pages, arxiv_id)
    chunks = [
        c
        for c in chunks
        if len(c["text"]) >= MIN_CHUNK_CHARS and any(ch.isalnum() for ch in c["text"])
    ]
    chunks = [
        {**c, "ordinal": i, "id": f"{arxiv_id}_{i}"} for i, c in enumerate(chunks)
    ]
    with out_path.open("a") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return chunks


def run(
    cache_dir: Path = Path("corpus/cache"),
    out_path: Path = Path("corpus/cache/chunks.jsonl"),
    extract: ExtractFn = extract_pages,
) -> None:
    pdfs = sorted(cache_dir.glob("*.pdf"))
    expected = {paper.arxiv_id for paper in load_manifest()}
    missing = expected - {pdf.stem for pdf in pdfs}
    if not pdfs or missing == expected:
        print(f"No cached PDFs found in {cache_dir}; run `rag_playground fetch` first.")
        sys.exit(1)
    if missing:
        print(f"Warning: {len(missing)} manifest paper(s) not in cache: {sorted(missing)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.unlink(missing_ok=True)
    empty: list[str] = []
    for pdf in pdfs:
        if not ingest_pdf(pdf, out_path, extract):
            empty.append(pdf.stem)
    if empty:
        print(f"Warning: no text extracted from: {empty}")
