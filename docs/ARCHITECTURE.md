# Architecture: RAG Types Demo

Status: design only. No implementation yet.

## Components

```mermaid
flowchart LR
  M[Paper manifest<br/>citations, metadata, licenses] --> F[Fetch papers<br/>local cache, not committed]
  F --> I[Extract text and chunk<br/>shared]
  C[(Deep learning papers<br/>15 arXiv papers)] --> F
  Q[Demo questions<br/>with gold evidence] --> R[Comparison runner]
  U[Local question page<br/>provided or typed question] --> R
  I --> V[Chunk embeddings<br/>Postgres + pgvector]
  I --> B[BM25 in Python]
  I --> G[Papers, architectures, methods, citations<br/>lightweight local graph]

  R --> N[Naive]
  R --> A[Advanced + reranking]
  R --> H[Hybrid]
  R --> GR[GraphRAG]
  R --> AG[Agentic]

  V --> N
  V --> A
  X[Cross-encoder] --> A
  V --> H
  B --> H
  G --> GR
  H -. retrieval tool .-> AG

  N --> E[Evidence, steps, timing]
  A --> E
  H --> E
  GR --> E
  AG --> E
  E --> GEN{Generator<br/>configured?}
  GEN -- yes --> ANS[Answers]
  GEN -- no --> SKIP[Answers marked<br/>not generated]
  ANS --> OUT[Comparison report<br/>Markdown + JSON traces]
  SKIP --> OUT
```

## Pipeline flows

```mermaid
flowchart TB
  subgraph Naive
    n1[Embed question] --> n2[Top-k vector search] --> n3[Generate]
  end
  subgraph Advanced
    a1[Embed question] --> a2[Top-20 vector candidates] --> a3[Cross-encoder rescoring] --> a4[Top-k] --> a5[Generate]
  end
  subgraph Hybrid
    h1[Vector top-n] --> h3[Reciprocal Rank Fusion]
    h2[BM25 top-n] --> h3
    h3 --> h4[Top-k] --> h5[Generate]
  end
```

```mermaid
flowchart LR
  subgraph GraphRAG example for Q4
    vit[ViT paper] -- builds_on --> tr[Transformer architecture]
    trp[Attention Is All You Need] -- introduces --> tr
    tr -- uses residual connections, cites --> res[Deep Residual Learning]
  end
```

```mermaid
flowchart TB
  subgraph GraphRAG
    g1[Match question entities<br/>papers, architectures, methods] --> g2[Expand neighbourhood<br/>along builds_on, uses, cites] --> g3[Edges on connecting paths<br/>with source papers and chunks] --> g4[Generate]
  end
```

```mermaid
flowchart TB
  s([Question]) --> d{Needs retrieval?}
  d -- no --> ans[Answer]
  d -- yes --> se[Search with retrieval tool]
  se --> as{Evidence enough?}
  as -- yes --> ans
  as -- no, under step limit --> rf[Reformulate query<br/>using what was found] --> se
  as -- step limit reached --> ans
```

## Component responsibilities

| Component | Responsibility |
|---|---|
| Manifest | List each paper with citation, arXiv ID, license, and URL |
| Fetch | Download papers into a local cache that is not committed |
| Extract and chunk | Extract text from PDFs, split into chunks, attach paper and section metadata |
| Vector index | Postgres with pgvector stores chunks, metadata, and embeddings, and runs cosine top-n search |
| BM25 index | BM25 in Python over the same chunks, with identifier-aware tokenization. Postgres full-text search is not used as BM25 |
| Python environment | uv manages the Python version, virtual environment, and lockfile |
| Cross-encoder | Score (question, chunk) pairs for advanced RAG |
| Graph builder | Build a NetworkX graph in memory, not in Postgres, with nodes for papers, architectures, methods, and datasets, and edges such as introduces, builds_on, uses, and cites, each with a source chunk ID |
| Pipelines | One module per type, each returning the same result shape: evidence, steps, timings, trace |
| Agentic controller | Decide, search, assess, reformulate, stop; record the trace |
| Generator | Optional; shared prompt template so answers differ only by evidence |
| Comparison runner | Run the grid of questions and types, score gold hits, write the report |
| Question interface | Local page where a person chooses a provided question or types one, then sees the five types side by side. Typed questions have no gold labels |

## Common result shape

Each pipeline returns the same fields so the runner can compare them directly:

- `question_id`, `type`
- `evidence`: ranked items, each with an ID, source paper and section, and text or edge
- `steps`: retrieval or lookup count
- `timings`: per stage
- `trace`: per-step detail (mainly for agentic RAG)
- `answer`: text or "generation not run"
- `config`: k, candidate sizes, controller type, extraction method, BM25 tokenizer
