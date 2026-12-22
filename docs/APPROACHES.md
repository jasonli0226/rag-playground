# RAG Approaches: Explanation and Comparison

This page explains the five retrieval-augmented generation (RAG)
approaches this project implements, how each one works, where it wins
and where it fails, and how they are compared against each other. It is
written to be read standalone: no prior context from the design doc
required. For the runnable details, see the README; for the architecture,
see [ARCHITECTURE.md](ARCHITECTURE.md).

## What all five share

Every approach in this project answers a question about 15 deep learning
papers using the same substrate, so that any difference in results comes
from the *retrieval strategy* and not from different plumbing:

- **Corpus**: 15 arXiv papers, fetched locally, split into ~2,200
  section/paragraph chunks with paper and section metadata.
- **Indexes**: one embedding index (all-MiniLM-L6-v2 in Postgres with
  pgvector) and one BM25 index in Python over the same chunks.
- **Generator**: one OpenAI-compatible LLM client, model ID pinned to an
  exact version, temperature 0. Every approach gets the same prompt
  shape: question + retrieved evidence, answer with chunk citations.
- **Questions**: 5 demo questions, each with gold evidence chunks
  (verified by reading the ingested corpus) and one approach it is
  designed to stress.

The five approaches differ only in **how they find the evidence** they
hand to the generator.

## The five approaches

### 1. Naive RAG — embed, search, generate

The baseline. The question is embedded with the same bi-encoder used for
chunks, the top-k chunks by cosine similarity become the evidence, and
the generator answers from them. One retrieval step, no reranking.

**Strengths**: minimal moving parts; fast (one vector search); a fair
floor to measure the others against.
**Failure modes**: the question's wording must resemble the passage's.
It has no way to repair vocabulary mismatch, no way to verify that a
similar-looking chunk is actually relevant, and no memory of what it has
already retrieved.

### 2. Advanced RAG — retrieve wide, rerank, keep the best

Retrieval gets a wider candidate pool from the same vector search (top
25 instead of top 5), then a **cross-encoder** — a stronger model that
reads question and chunk *together* and scores the pair — reranks the
candidates, and only the top k survive.

**Strengths**: the cross-encoder sees interaction between question and
passage (the bi-encoder embeds each separately), so it promotes passages
that answer the question even when their wording differs. This is the
classic fix for vocabulary mismatch.
**Failure modes**: still one-shot — if the question needs an entity or a
paper the question never names, no reranker can rescue evidence that was
never retrieved. Reranking also costs one model pass per candidate.

### 3. Hybrid retrieval — vector + BM25, fused with RRF

Two searches run in parallel over the same chunks: dense vector
similarity and sparse **BM25** keyword scoring (identifier-aware, so
`ViT-L/16` stays a whole token). The two ranked lists are merged with
**Reciprocal Rank Fusion**: each chunk scores `Σ 1/(60 + rank)` across
the lists, and the top fused chunks become the evidence.

**Strengths**: dense search catches paraphrases; BM25 catches exact
rare tokens that embeddings blur among near-identical strings
(`ViT-B/16` vs `ViT-L/16`). RRF needs no score calibration between the
two systems.
**Failure modes**: still a single-shot retriever — it fuses two views of
one query, it cannot follow a chain of evidence across papers.

### 4. GraphRAG — walk the knowledge graph

Instead of asking "which chunks look like this question?", ask "what do
we know about the things this question names?" A lightweight graph is
built once, offline: nodes are papers, architectures, methods, and
datasets; edges are typed relations (`introduces`, `builds_on`, `uses`,
`cites`, `evaluated_on`, `variant_of`), each extracted by the LLM once at
build time with its source chunk ID attached, hand-reviewed, and
committed. At query time the pipeline matches the question's entities to
nodes (word match), then retrieves in two layers:
**anchors** — chunks the hybrid retriever already trusts that also sit
on graph edges — plus the **chain**: paths ranked by how far they pass
through anchor nodes and by architecture relations
(`builds_on`/`introduces`/`uses`), whose edge chunks are the evidence a
flat retriever cannot reach. When nothing anchors or matches, it falls
back to the hybrid pipeline.

**Strengths**: multi-hop questions that no flat retriever can answer.
The demo's Q4 — *which paper does the paper that introduced ViT's
text model follow for its sub-layer connections?* — is answered with
the chain ViT → Transformer → Encoder → Residual Connection: the
ViT chunk saying "we follow the original Transformer" and the
Transformer chunk describing the two sub-layers sit three hops apart
in the graph, and no single flat query surfaces both.
**Failure modes**: only as good as the extracted graph (extraction
quality is audited by hand); entity matching can fail on unseen
phrasings; global "themes across the corpus" questions are out of scope
in this lightweight version (that is what Microsoft GraphRAG's community
summaries add).

### 5. Agentic RAG — a loop that decides, searches, and reformulates

An LLM controller loop with a step limit (4 searches):

1. **Decide** whether the question needs retrieval at all.
2. **Search** with a retrieval tool (the hybrid pipeline — the
   strongest single-shot retriever).
3. **Assess**: is the evidence enough? What is missing?
4. **Reformulate** a new query for the missing part, often using
   something found in the previous step.
5. Repeat until sufficient or the step limit is reached; then pick at
   most k chunks from everything seen and generate.

The trace of every step (decision, query, retrieved chunks, assessment)
is part of the output — the loop's visibility is the point.

**Strengths**: multi-step questions where the *second* search key is
discovered during the first search. Q5 — *how is each token's location
represented in the paper that introduced BERT's encoder?* — needs
"BERT → Transformer" learned in step one, then "positional encodings"
queried in step two.
**Failure modes**: the controller is an LLM — nondeterministic even at
temperature 0, can loop or stop early, and every step costs tokens. No
rule-based fallback: if the LLM is unreachable, the run fails loudly.

## How they are compared

One run executes **every question through every implemented type** with
the same k and the same generator settings. Per (question, type) the
runner records:

| Field | Meaning |
|---|---|
| Gold hit | is *every* gold chunk in the final evidence — the primary score |
| Gold rank | position of each gold chunk in the final evidence (GraphRAG: path position; agentic: the step where it first appeared) |
| Gold seen | did the gold appear *anywhere* during search, even if not kept — differs from hit only for the multi-step types |
| Evidence | the chunk IDs passed to the generator, with paper and section |
| Retrieval steps | searches or graph lookups |
| Timing | retrieval / rerank / graph expand / generation, measured separately |
| Answer | the generated answer |
| LLM usage | model ID, endpoint, calls, tokens |

Outputs: `results/report.md` (one table per question plus a summary grid
of gold hits) and `results/trace.json` (full traces for every run).

**The honest-comparison rules**: predictions for which type wins which
question were written *before* any run (DESIGN §4.1) and are shown next
to the real results — a wrong prediction is reported, not hidden. Where
types overlap (GraphRAG can also solve Q5; the agent can also solve Q4),
the overlap is reported rather than hidden. Every number in the report
comes from a real run; model outputs are never faked.

## Why the expected result grid looks the way it does

| | Naive | Advanced | Hybrid | GraphRAG | Agentic |
|---|---|---|---|---|---|
| Q1 optimizer + warmup | hit | hit | hit | hit | hit |
| Q2 ResNet's addition (vocabulary mismatch) | miss/low | hit | ? | ? | hit |
| Q3 `ViT-L/16` meaning (rare token) | ? | ? | hit | hit | hit |
| Q4 three-paper chain | miss | miss | miss | hit | ? |
| Q5 two-hop with discovered key | miss | miss | miss | ? | hit |

Reading the grid by row shows *what each approach is for*:

- **Q1 separates nothing** — a well-phrased single-passage question is
  the case every approach handles; naive RAG is enough.
- **Q2 is the cross-encoder's question** — the question deliberately
  avoids the passage's vocabulary ("shortcut", "residual"), which a
  bi-encoder alone tends to miss.
- **Q3 is BM25's question** — an exact rare token surrounded by
  near-identical tokens is where keyword matching beats embeddings.
- **Q4 is the graph's question** — no single-shot retriever can jump
  paper → paper → paper on relations the question never states.
- **Q5 is the agent's question** — the second search key exists only
  after reading the first result.

The comparison run tests whether reality matches this grid — and the
interesting findings are exactly the cells where it does not.

## Where each approach costs more than the last

| Approach | Extra component | Extra query-time cost |
|---|---|---|
| Naive | — | — |
| Advanced | cross-encoder model | one rerank pass per candidate (25×) |
| Hybrid | BM25 index | one keyword search + fusion |
| GraphRAG | offline edge extraction + hand review | graph load + expansion (cheap, but the build cost is real) |
| Agentic | controller LLM | 1–4 full search rounds + controller reasoning each step |

Cost moves from *per-query* (advanced, hybrid, agentic) to *one-time at
build* (GraphRAG) or *shared with the user's patience* (agentic step
limit). Which trade is right depends on how often the corpus is queried
against how hard its questions are.
