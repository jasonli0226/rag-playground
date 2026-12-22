"""LLM extraction of graph edges, saved once to corpus/graph_edges.yaml.

Per DESIGN §5.4: extraction happens at build time only; every run loads
the committed file, so the graph is identical from run to run and
extraction costs nothing per run. The file holds names and relations,
not paper text.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from ragdemo.generate import answer

EDGES_PATH = Path("corpus/graph_edges.yaml")


def write_edges(path: Path, edges: list[dict], model: str) -> None:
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


def extract_chunk_edges(chunk: dict) -> list[dict]:
    prompt = (
        "You are building a knowledge graph of deep learning papers.\n"
        "From the chunk below, extract entities (papers, architectures, "
        "models, methods, components, datasets) and the relations between "
        f"them. Allowed relations: {', '.join(sorted(VALID_RELATIONS))}.\n"
        "cites: paper -> paper. introduces: paper -> architecture or "
        "method. builds_on / uses: architecture -> architecture or method. "
        "evaluated_on: model -> dataset. variant_of: model variant -> model "
        "(for example ViT-L/16 -> ViT).\n"
        'Reply with only a JSON array of objects with keys "source", '
        '"relation", "target". Use short canonical names ("Transformer", '
        '"ResNet"). Empty array if nothing applies.\n\n'
        f'Chunk {chunk["id"]} of paper {chunk["paper_arxiv_id"]} '
        f'(section {chunk["section"]}):\n{chunk["text"]}'
    )
    result = answer(prompt)
    try:
        edges = parse_edges(result["text"], chunk["id"])
    except ExtractionError:
        # one bounded retry with a stricter instruction; two failures stop
        result = answer(
            prompt + "\n\nYour previous reply was not parseable JSON. "
            "Reply with ONLY a JSON array, no prose, no markdown fences."
        )
        edges = parse_edges(result["text"], chunk["id"])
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
    from ragdemo.index import is_reference_section
    from ragdemo.index import load_chunks as _load

    return [c for c in _load()
            if not is_reference_section(c.get("section", ""))]


def run(path: Path = EDGES_PATH, model: str | None = None,
        papers: list[str] | None = None) -> int:
    from ragdemo.generate import load_config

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
    for i, chunk in enumerate(chunks):
        if chunk["id"] in done:
            edges.extend(done[chunk["id"]])
            continue
        print(f"extracting {i + 1}/{len(chunks)}: {chunk['id']}",
              file=sys.stderr)
        new = extract_chunk_edges(chunk)
        edges.extend(new)
        done[chunk["id"]] = new
        # write after every chunk: a crash costs at most one re-run
        write_edges(path, edges, model=model)
    write_edges(path, edges, model=model)
    scope = f" of {len(chunks)} chunk(s)" + (
        f" (papers: {', '.join(papers)})" if papers else "")
    print(f"wrote {len(edges)} edges{scope} to {path}")
    return len(edges)
