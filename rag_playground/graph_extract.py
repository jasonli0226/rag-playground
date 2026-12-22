"""LLM extraction of graph edges, saved once to corpus/graph_edges.yaml.

Per DESIGN §5.4: extraction happens at build time only; every run loads
the committed file, so the graph is identical from run to run and
extraction costs nothing per run. The file holds names and relations,
not paper text.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

from rag_playground.generate import answer

EDGES_PATH = Path("corpus/graph_edges.yaml")


def write_edges(path: Path, edges: list[dict], model: str) -> None:
    existing = 0
    if path.exists():
        existing = len(load_edges(path).get("edges", []))
        if existing > len(edges):
            # refuse to shrink: a partial in-memory list must not clobber
            # more complete on-disk state (crash or merge bug protection)
            raise ValueError(
                f"refusing to write {len(edges)} edges over {existing} "
                f"in {path}"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(
        {"extraction_model": model, "edges": edges},
        sort_keys=False, allow_unicode=True,
    ))


def load_edges(path: Path = EDGES_PATH) -> dict:
    return yaml.safe_load(path.read_text())


VALID_RELATIONS = {
    "introduces", "builds_on", "uses", "cites", "evaluated_on", "variant_of",
}


class ExtractionError(RuntimeError):
    """The LLM reply for a chunk could not be parsed into edges."""


def parse_edges(text: str, chunk_id: str) -> list:
    # replies may wrap the JSON array in prose or markdown fences
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1:
        raise ExtractionError(
            f"chunk {chunk_id}: no JSON array in reply: {text[:120]!r}"
        )
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ExtractionError(
            f"chunk {chunk_id}: unparseable JSON in reply: {exc}"
        ) from exc


def build_prompt(body: str, batch: bool) -> str:
    prompt = (
        "You are building a knowledge graph of deep learning papers.\n"
        "From the chunk(s) below, extract entities (papers, "
        "architectures, models, methods, components, datasets) and the "
        "relations between them. Allowed relations: "
        f"{', '.join(sorted(VALID_RELATIONS))}.\n"
        "cites: paper -> paper. introduces: paper -> architecture or "
        "method. builds_on / uses: architecture -> architecture or method. "
        "evaluated_on: model -> dataset. variant_of: model variant -> model "
        "(for example ViT-L/16 -> ViT).\n"
        'Reply with only a JSON array of objects with keys "source", '
        '"relation", "target"'
        + (', "source_chunk" (the exact chunk ID the edge came from)'
           if batch else "")
        + '. Use short canonical names ("Transformer", "ResNet"). '
        "Empty array if nothing applies.\n\n" + body
    )
    return prompt


def _ask(prompt: str, label: str) -> list:
    result = answer(prompt)
    try:
        return parse_edges(result["text"], label)
    except ExtractionError:
        # one bounded retry with a stricter instruction; two failures stop
        result = answer(
            prompt + "\n\nYour previous reply was not parseable JSON. "
            "Reply with ONLY a JSON array, no prose, no markdown fences."
        )
        return parse_edges(result["text"], label)


def extract_batch_edges(chunks: list[dict]) -> list[dict]:
    """Extract edges from several chunks in one LLM call."""
    blocks = []
    for chunk in chunks:
        blocks.append(
            f'Chunk {chunk["id"]} of paper {chunk["paper_arxiv_id"]} '
            f'(section {chunk["section"]}):\n{chunk["text"]}'
        )
    edges = _ask(build_prompt("\n\n".join(blocks), batch=True), chunks[0]["id"])
    out = []
    valid_chunks = {c["id"] for c in chunks}
    for e in edges:
        if e.get("relation") not in VALID_RELATIONS:
            continue
        if e.get("source_chunk") not in valid_chunks:
            # misattributed edge: drop it rather than guess its source
            continue
        chunk = next(c for c in chunks if c["id"] == e["source_chunk"])
        out.append({
            "source": e["source"],
            "relation": e["relation"],
            "target": e["target"],
            "source_chunk": chunk["id"],
            "source_paper": chunk["paper_arxiv_id"],
            "status": "kept",
        })
    return out


def extract_chunk_edges(chunk: dict) -> list[dict]:
    """Extract edges from one chunk; each edge gets this chunk's ID."""
    edges = _ask(build_prompt(
        f'Chunk {chunk["id"]} of paper {chunk["paper_arxiv_id"]} '
        f'(section {chunk["section"]}):\n{chunk["text"]}', batch=False),
        chunk["id"])
    out = []
    for e in edges:
        if e.get("relation") not in VALID_RELATIONS:
            continue
        out.append({
            "source": e["source"],
            "relation": e["relation"],
            "target": e["target"],
            "source_chunk": chunk["id"],
            "source_paper": chunk["paper_arxiv_id"],
            "status": "kept",
        })
    return out


def load_chunks() -> list[dict]:
    from rag_playground.index import is_reference_section
    from rag_playground.index import load_chunks as _load

    return [c for c in _load()
            if not is_reference_section(c.get("section", ""))]


def run(path: Path = EDGES_PATH, model: str | None = None,
        papers: list[str] | None = None, batch_size: int = 1) -> int:
    from rag_playground.generate import load_config

    model = model or load_config()["model"]

    chunks = [c for c in load_chunks()
              if papers is None or c["paper_arxiv_id"] in papers]
    done: dict[str, list[dict]] = {}
    if path.exists():
        for e in load_edges(path).get("edges", []):
            done.setdefault(e["source_chunk"], []).append(e)
        if done:
            print(f"resuming: {len(done)} chunk(s) already extracted",
                  file=sys.stderr)
    edges = []
    pending = [c for c in chunks if c["id"] not in done]
    if path.exists():
        # seed from ALL on-disk edges, not just this scope: the guard on
        # write_edges requires in-memory state >= on-disk state
        edges.extend(load_edges(path).get("edges", []))
    else:
        edges.extend(e for c in chunks if c["id"] in done
                     for e in done[c["id"]])

    def work(batch: list[dict]) -> list[dict]:
        return extract_batch_edges(batch) if len(batch) > 1 \
            else extract_chunk_edges(batch[0])

    batches = [pending[i:i + batch_size]
               for i in range(0, len(pending), batch_size)]
    completed = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(work, b): b for b in batches}
        for future in as_completed(futures):
            batch = futures[future]
            try:
                new = future.result()
            except (ExtractionError, RuntimeError, ValueError) as exc:
                print(f"error in batch starting {batch[0]['id']}: {exc}",
                      file=sys.stderr)
                continue
            edges.extend(new)
            for e in new:
                done.setdefault(e["source_chunk"], []).append(e)
            completed += len(batch)
            print(f"{completed}/{len(pending)} chunks done", file=sys.stderr)
            # write after every batch: a crash costs at most one batch
            write_edges(path, edges, model=model)
    write_edges(path, edges, model=model)
    scope = f" of {len(chunks)} chunk(s)" + (
        f" (papers: {', '.join(papers)})" if papers else "")
    print(f"wrote {len(edges)} edges{scope} to {path}")
    return len(edges)
