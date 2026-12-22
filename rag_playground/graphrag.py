"""GraphRAG pipeline: entity match on a pre-built knowledge graph.

Per DESIGN §5.4 the graph is built once offline (graph-extract), so this
module loads corpus/graph_edges.yaml and never calls the LLM.
"""

from __future__ import annotations

import itertools
import re

import networkx as nx

from rag_playground.graph_extract import EDGES_PATH, load_edges
from rag_playground.pipelines.hybrid import retrieve as hybrid_retrieve
from rag_playground.search import bm25_search, vector_search


def build_graph(edges: list[dict]) -> nx.Graph:
    """Undirected graph; parallel edges collapse, chunks accumulate."""
    g = nx.Graph()
    for e in edges:
        if e.get("status", "kept") != "kept":
            continue
        if g.has_edge(e["source"], e["target"]):
            data = g[e["source"]][e["target"]]
            if e["source_chunk"] not in data["source_chunks"]:
                data["source_chunks"].append(e["source_chunk"])
        else:
            g.add_edge(e["source"], e["target"], relation=e["relation"],
                       source_chunks=[e["source_chunk"]])
    return g


def match_entities(g: nx.Graph, question: str, k: int) -> list[str]:
    """Nodes whose name appears as a word in the question (case-insensitive).

    Longest names first so 'ViT-L/16' wins over 'ViT' when both would
    match; capped at k nodes.
    """
    words = set(re.findall(r"[A-Za-z0-9/\-\+\.]+", question.lower()))
    hits = [n for n in g.nodes if n.lower() in words]
    hits.sort(key=lambda n: -len(n))
    return hits[:k]


_DATASET_WORDS = {
    "imagenet", "cifar", "jft", "ilsvrc", "pets", "voc", "coco", "vtab",
}


def _looks_like_concept(node: str) -> bool:
    low = node.lower()
    return not any(w in low for w in _DATASET_WORDS)


def expand_paths(g: nx.Graph, seeds: list[str],
                 max_hops: int) -> list[list[str]]:
    """All simple paths from any seed up to max_hops edges long.

    A seed alone counts as a length-0 path so a matched node's own
    evidence chunks are never lost.
    """
    paths = []
    for seed in seeds:
        paths.append([seed])
        for target in g.nodes:
            if target == seed:
                continue
            paths.extend(nx.all_simple_paths(
                g, seed, target, cutoff=max_hops))
    return paths


def _edge_chunk_nodes(graph: nx.Graph) -> dict[str, set[str]]:
    """Map every chunk ID on a graph edge to the nodes it touches."""
    out: dict[str, set[str]] = {}
    for u, v, data in graph.edges(data=True):
        for cid in data["source_chunks"]:
            out.setdefault(cid, set()).update((u, v))
    return out


def retrieve(question: str, k: int, *, graph: nx.Graph, chunk_rows: dict,
             hybrid_fn=None, max_hops: int = 3, seed_cap: int = 5) -> list:
    """Graph evidence: anchor chunks plus the chain connecting them.

    Anchors are hybrid-retrieved chunks that also sit on graph edges —
    evidence the retriever already believes in. The graph then adds the
    chain: the shortest architecture path between the anchor nodes,
    whose edge chunks (e.g. the sub-layer chunk one hop past the seed's)
    no flat retriever surfaces. Falls back to hybrid when the question
    matches nothing in the graph.
    """
    hybrid_rows = list(hybrid_fn(question, k)) if hybrid_fn else []
    chunk_nodes = _edge_chunk_nodes(graph)
    anchor_ids = [row[0] for row in hybrid_rows if row[0] in chunk_nodes]
    if not anchor_ids:
        return hybrid_rows
    seeds = match_entities(graph, question, k=seed_cap) or list(
        dict.fromkeys(n for cid in anchor_ids[:3]
                      for n in chunk_nodes[cid]))[:seed_cap]
    if not seeds:
        return hybrid_rows
    # the chain: shortest architecture path between anchor nodes, ranked
    # by architecture relations first (builds_on/introduces/uses form
    # real chains; evaluated_on/cites are context)
    anchor_nodes = {n for cid in anchor_ids for n in chunk_nodes[cid]}
    paths = [p for p in expand_paths(graph, seeds, max_hops=max_hops)]
    rel_rank = {"builds_on": 0, "introduces": 1, "uses": 2,
                "variant_of": 3, "cites": 4, "evaluated_on": 5}

    def path_key(path):
        rels = [graph[a][b]["relation"] for a, b in itertools.pairwise(path)]
        arch = sum(rel_rank.get(r, 9) <= 2 for r in rels)
        through_anchor = 1 if anchor_nodes & set(path[1:]) else 0
        return (-through_anchor, -arch, len(path))

    paths.sort(key=path_key)
    evidence_ids = []
    for path in paths:
        if len(path) < 2:
            continue
        for src, dst in itertools.pairwise(path):
            for cid in graph[src][dst]["source_chunks"]:
                if cid in chunk_rows and cid not in evidence_ids:
                    evidence_ids.append(cid)
        if len(evidence_ids) >= k:
            break
    # anchors first (retriever-confirmed), then the chain's new chunks
    ordered = [cid for cid in anchor_ids if cid in chunk_rows]
    ordered += [cid for cid in evidence_ids if cid not in ordered]
    evidence = [chunk_rows[cid] for cid in ordered[:k]]
    return evidence or hybrid_rows


_GRAPH: nx.Graph | None = None


def load_graph(path=EDGES_PATH) -> nx.Graph:
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph(load_edges(path)["edges"])
    return _GRAPH


def chunk_row_lookup() -> dict:
    """Map chunk_id -> evidence tuple for every chunk in the corpus."""
    from rag_playground.index import load_chunks

    rows = {}
    for c in load_chunks():
        rows[c["id"]] = (c["id"], c["paper_arxiv_id"], c["section"],
                         0.0, c["text"])
    return rows


def retrieve_question(question: str, k: int,
                      *, graph=None, rows=None, hybrid_fn=None) -> list:
    """Public entry point matching the other pipelines' signature."""
    graph = graph if graph is not None else load_graph()
    rows = rows if rows is not None else chunk_row_lookup()
    hybrid_fn = hybrid_fn or (lambda q, n: hybrid_retrieve(
        q, k=n, search_fn=vector_search, bm25_fn=bm25_search))
    return retrieve(question, k, graph=graph, chunk_rows=rows,
                    hybrid_fn=hybrid_fn)