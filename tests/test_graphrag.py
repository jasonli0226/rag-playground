"""Tests for the GraphRAG pipeline."""


from rag_playground import graphrag


def test_build_graph_loads_edges_and_dedupes():
    edges = [
        {"source": "ViT", "relation": "builds_on", "target": "Transformer",
         "source_chunk": "2010.11929_16", "source_paper": "2010.11929",
         "status": "kept"},
        # duplicate edge from a second chunk: same relation, same nodes
        {"source": "ViT", "relation": "builds_on", "target": "Transformer",
         "source_chunk": "2010.11929_18", "source_paper": "2010.11929",
         "status": "kept"},
        {"source": "ViT", "relation": "builds_on", "target": "Transformer",
         "source_chunk": "2010.11929_19", "source_paper": "2010.11929",
         "status": "removed"},
    ]
    g = graphrag.build_graph(edges)
    assert set(g.nodes) == {"ViT", "Transformer"}
    data = g["ViT"]["Transformer"]
    assert data["relation"] == "builds_on"
    # both kept edges' chunks are kept for evidence
    assert sorted(data["source_chunks"]) == ["2010.11929_16",
                                             "2010.11929_18"]
    assert "2010.11929_19" not in data["source_chunks"]


def test_entity_match_exact_and_case_insensitive():
    edges = [{"source": "ViT", "relation": "builds_on",
              "target": "Transformer", "source_chunk": "c1",
              "source_paper": "p", "status": "kept"}]
    g = graphrag.build_graph(edges)
    # longest-first ordering: 'Transformer' before 'ViT'
    assert graphrag.match_entities(
        g, "What does ViT build on, and what does Transformer replace?",
        k=5) == ["Transformer", "ViT"]
    assert graphrag.match_entities(
        g, "what does vit build on?", k=5) == ["ViT"]


def test_entity_match_partial_names():
    edges = [{"source": "ViT", "relation": "builds_on",
              "target": "Transformer", "source_chunk": "c1",
              "source_paper": "p", "status": "kept"}]
    g = graphrag.build_graph(edges)
    # "the ViT model" contains the node name as a word
    assert graphrag.match_entities(
        g, "How does the ViT model train?", k=5) == ["ViT"]


def test_entity_match_empty_question():
    edges = [{"source": "ViT", "relation": "builds_on",
              "target": "Transformer", "source_chunk": "c1",
              "source_paper": "p", "status": "kept"}]
    g = graphrag.build_graph(edges)
    assert graphrag.match_entities(g, "zzz qqq", k=5) == []


def test_expand_paths_walks_from_matched_nodes():
    edges = [
        {"source": "ViT", "relation": "builds_on", "target": "Transformer",
         "source_chunk": "vit_16", "source_paper": "vit", "status": "kept"},
        {"source": "Encoder", "relation": "uses",
         "target": "Residual Connection", "source_chunk": "tr_17",
         "source_paper": "tr", "status": "kept"},
        {"source": "Transformer", "relation": "introduces",
         "target": "Encoder", "source_chunk": "tr_5",
         "source_paper": "tr", "status": "kept"},
    ]
    g = graphrag.build_graph(edges)
    paths = graphrag.expand_paths(g, ["ViT"], max_hops=3)
    # ViT -> Transformer -> Encoder -> (uses) Residual Connection
    assert any(p[0] == "ViT" and p[-1] == "Residual Connection"
               for p in paths)


def test_expand_paths_respects_hop_limit():
    edges = [
        {"source": "A", "relation": "uses", "target": "B",
         "source_chunk": "c1", "source_paper": "p", "status": "kept"},
        {"source": "B", "relation": "uses", "target": "C",
         "source_chunk": "c2", "source_paper": "p", "status": "kept"},
        {"source": "C", "relation": "uses", "target": "D",
         "source_chunk": "c3", "source_paper": "p", "status": "kept"},
    ]
    g = graphrag.build_graph(edges)
    paths = graphrag.expand_paths(g, ["A"], max_hops=2)
    ends = {p[-1] for p in paths}
    assert "D" not in ends and {"A", "B", "C"} <= ends


def test_expand_paths_no_duplicates_on_cycle():
    edges = [
        {"source": "A", "relation": "uses", "target": "B",
         "source_chunk": "c1", "source_paper": "p", "status": "kept"},
        {"source": "B", "relation": "uses", "target": "A",
         "source_chunk": "c2", "source_paper": "p", "status": "kept"},
    ]
    g = graphrag.build_graph(edges)
    paths = graphrag.expand_paths(g, ["A"], max_hops=4)
    assert all(len(set(p)) == len(p) for p in paths)


def test_retrieve_returns_evidence_chunks_in_path_order():
    edges = [
        {"source": "ViT", "relation": "builds_on", "target": "Transformer",
         "source_chunk": "vit_16", "source_paper": "vit", "status": "kept"},
        {"source": "Transformer", "relation": "introduces",
         "target": "Encoder", "source_chunk": "tr_5",
         "source_paper": "tr", "status": "kept"},
        {"source": "Encoder", "relation": "uses",
         "target": "Residual Connection", "source_chunk": "tr_17",
         "source_paper": "tr", "status": "kept"},
    ]
    g = graphrag.build_graph(edges)
    fake_rows = {
        "vit_16": ("vit_16", "vit", "3.1", 0.9, "text16"),
        "tr_5": ("tr_5", "tr", "3.1", 0.8, "text5"),
        "tr_17": ("tr_17", "tr", "3.2", 0.7, "text17"),
    }
    hybrid_rows = [fake_rows["vit_16"]]
    evidence = graphrag.retrieve(
        "What does ViT build on and what does the Transformer encoder use?",
        k=3, graph=g, chunk_rows=fake_rows,
        hybrid_fn=lambda q, n: hybrid_rows)
    ids = [row[0] for row in evidence]
    # anchor first (hybrid-confirmed), then the walked chain
    assert ids == ["vit_16", "tr_5", "tr_17"]


def test_retrieve_dedupes_chunks_and_respects_k():
    edges = [
        {"source": "A", "relation": "uses", "target": "B",
         "source_chunk": "c1", "source_paper": "p", "status": "kept"},
        {"source": "A", "relation": "uses", "target": "C",
         "source_chunk": "c1", "source_paper": "p", "status": "kept"},
        {"source": "A", "relation": "uses", "target": "D",
         "source_chunk": "c2", "source_paper": "p", "status": "kept"},
    ]
    g = graphrag.build_graph(edges)
    rows = {cid: (cid, "p", "s", 0.5, "t") for cid in ("c1", "c2")}
    hybrid_rows = [rows["c1"]]
    evidence = graphrag.retrieve("what about A?", k=2,
                                 graph=g, chunk_rows=rows,
                                 hybrid_fn=lambda q, n: hybrid_rows)
    assert [row[0] for row in evidence] == ["c1", "c2"]


def test_retrieve_unmatched_question_falls_back_to_hybrid():
    edges = [{"source": "A", "relation": "uses", "target": "B",
              "source_chunk": "c1", "source_paper": "p", "status": "kept"}]
    g = graphrag.build_graph(edges)
    hybrid_rows = [("h_1", "p", "s", 0.9, "hybrid text")]
    assert graphrag.retrieve(
        "zzz qqq", k=1, graph=g, chunk_rows={},
        hybrid_fn=lambda q, n: hybrid_rows) == hybrid_rows


def test_retrieve_missing_chunk_rows_are_skipped():
    edges = [{"source": "A", "relation": "uses", "target": "B",
              "source_chunk": "gone", "source_paper": "p", "status": "kept"}]
    g = graphrag.build_graph(edges)
    hybrid_rows = [("h_1", "p", "s", 0.9, "hybrid text")]
    assert graphrag.retrieve(
        "what about A?", k=1, graph=g, chunk_rows={},
        hybrid_fn=lambda q, n: hybrid_rows) == hybrid_rows
