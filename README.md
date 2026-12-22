# RAG Playground (Design)

A teaching demo that runs the **same questions** through **five types of RAG** over a shared corpus of **deep learning papers**, and puts the results side by side so the differences between the types are visible rather than described.

> **Status: all five RAG types implemented** (naive, advanced rerank, hybrid RRF, GraphRAG, agentic) plus generation, the comparison runner, and the local question UI. The full 5×5 comparison run is still to come; `results/` will hold its output. See [docs/DESIGN.md](docs/DESIGN.md) for the design, [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for diagrams, [docs/APPROACHES.md](docs/APPROACHES.md) for how the five RAG types work and compare, and [docs/WORKLOG.md](docs/WORKLOG.md) for the build log and lessons.

## Why this demo

Retrieval is still a core part of agentic AI, but it has split into several patterns. Teams often pick one by habit. This demo is meant to help an IT and AI team decide **which retrieval pattern fits which kind of question**, and what each pattern costs in latency, steps, and build complexity.

Deep learning papers suit this well: they share vocabulary, use exact model names such as `ViT-L/16` and `BERT_LARGE`, and form citation chains where one paper builds on another.

## The five types

| Type | What it does differently | Built to show |
|---|---|---|
| **Naive RAG** | Chunk, embed, top-k vector search, answer from those chunks | A strong baseline for plain lookups, and where it starts to fail |
| **Advanced RAG (reranking)** | Fetch a wider candidate set with the bi-encoder, then rescore each (question, chunk) pair with a cross-encoder and keep the top-k | Finding the right passage when it uses different wording from the question |
| **Hybrid retrieval** | Run vector search and BM25 keyword search, then fuse the two rankings with Reciprocal Rank Fusion (RRF) | Exact identifiers such as model variant names that embeddings blur |
| **GraphRAG** | Build a graph of papers, architectures, methods, and datasets, with citation and "builds on" links; retrieve by finding the question's entities and walking their neighbourhood | Questions whose answer is a chain of relationships across papers |
| **Agentic RAG** | A controller loop decides whether to search, reads the evidence, reformulates the query when a gap remains, and searches again until it has enough or hits a step limit | Multi-hop questions where the next search depends on what the previous one found |

## Corpus

Fifteen well-known deep learning papers, all available on arXiv. Titles, authors, and years were checked against each paper's arXiv page. The full list with arXiv IDs is in [docs/DESIGN.md](docs/DESIGN.md#3-corpus). Papers include *Attention Is All You Need*, *BERT*, *Deep Residual Learning for Image Recognition*, *An Image is Worth 16x16 Words* (ViT), *Densely Connected Convolutional Networks* (DenseNet), *RoBERTa*, and *Adam*.

**Copyright.** The project stores citations, bibliographic metadata, and links. Abstracts or short excerpts are stored only where the paper's license allows it; otherwise the project links to the paper. The license varies by paper: every arXiv page checked for this design lists the arXiv non-exclusive distribution license, which does not grant redistribution rights. Papers are fetched locally for indexing and are not committed to the repository unless their license allows it.

## Demo questions

Each question is aimed at one type, and every type runs every question:

| ID | Question | Aimed at | What to look for |
|---|---|---|---|
| Q1 | Which optimizer did "Attention Is All You Need" use to train the Transformer, and for how many steps was the learning rate warmed up? | Naive | All types find the one clear passage; compare cost for no benefit |
| Q2 | In deep residual networks, what are the connections called that let a signal skip one or more layers, and what do they compute? | Advanced | The ResNet paper calls them "shortcut connections"; "skip connections" appears in DenseNet, so the right passage uses different wording from the question |
| Q3 | What does the model name `ViT-L/16` mean? | Hybrid | Near-identical names (`ViT-B/16`, `ViT-L/32`, `ViT-H/14`) look alike to embeddings; BM25 matches the exact name |
| Q4 | The Vision Transformer applies the Transformer architecture to images. Which earlier paper do the residual connections in the Transformer architecture come from? | GraphRAG | The chain ViT → Transformer → ResNet crosses three papers through citation links |
| Q5 | BERT is built on the encoder of an earlier architecture. How does the paper that introduced that architecture represent the position of tokens in a sequence? | Agentic | The first search identifies the Transformer paper; the second search, for positional encodings, depends on that result. BERT's own position embeddings are a likely distractor |

## How the comparison works

For each (question, type) pair the runner records:

- **Retrieved evidence**: chunk IDs with paper and section, or graph facts with their source chunks, in rank order
- **Gold evidence hit**: whether the labelled supporting evidence for that question was retrieved, and at what rank
- **Retrieval steps**: how many searches or graph lookups ran
- **Timing**: retrieval time, reranking or graph time, and generation time separately, plus index build time once per index
- **Answer**: only if generation runs; otherwise marked "generation not run"
- **LLM calls and tokens**: only if an LLM is used

Every number in a report must come from an actual run. The design contains **no results**.

## Stack

The playground stays in **Python**, managed with **uv**. Chunks, their metadata, and their embeddings are stored in **Postgres with pgvector**, run locally in Docker. Vector search uses pgvector cosine distance.

Keyword search stays **BM25 in Python**. Postgres full-text search ranks with `ts_rank`, which is not BM25, so hybrid retrieval does not treat Postgres full-text search as BM25.

| Piece | Choice |
|---|---|
| Language | Python |
| Environment and lockfile | uv (`pyproject.toml`, `uv.lock`) |
| Vector store | Postgres with pgvector, local Docker |
| Keyword search | BM25 in Python, over the same chunks |
| Embeddings | Local `sentence-transformers`, for example `all-MiniLM-L6-v2` |
| Reranker | Local cross-encoder, for example `ms-marco-MiniLM-L-6-v2` |
| Graph | NetworkX, a lightweight local graph |
| Generation | OpenAI-compatible LLM via `RAGPLAYGROUND_LLM_*` (see below); retrieval-only mode without it |

## Layout

```
rag-playground/
├── README.md
├── LICENSE
├── pyproject.toml          # Python project, managed by uv
├── uv.lock                 # locked dependencies
├── docker-compose.yml      # local Postgres with pgvector
├── docs/
│   ├── DESIGN.md
│   ├── ARCHITECTURE.md
│   ├── APPROACHES.md
│   └── WORKLOG.md
├── corpus/
│   ├── manifest.yaml       # citations, metadata, licenses; fetched papers stay local in cache/
│   ├── graph_edges.yaml    # reviewed LLM-extracted graph edges (4 papers)
│   └── cache/              # gitignored: PDFs and chunks.jsonl
├── rag_playground/         # CLI: fetch, ingest, index, search, pipeline, ask, compare, graph-extract, ui
├── questions/              # demo questions with gold evidence labels
└── results/                # comparison output from real runs
```

## Implemented: corpus fetch and ingest

The project scaffolding, the paper manifest, the corpus pipeline, the shared indexes, the retrieval pipelines, generation, comparison, and the question UI exist. Still to come: the first full 5×5 comparison run committed under `results/`.

```bash
# install the locked Python environment
uv sync

# start local Postgres with pgvector (defined now, used by a later step)
docker compose up -d

# fetch the papers listed in the manifest into the local cache (not committed)
uv run python -m rag_playground fetch

# extract text from the cached PDFs and write chunk records
uv run python -m rag_playground ingest
```

`fetch` skips PDFs already in `corpus/cache/`, and if any paper cannot be downloaded it lists the failed IDs and exits non-zero. `ingest` writes `corpus/cache/chunks.jsonl`, one JSON object per chunk with `id`, `paper_arxiv_id`, `section`, `text`, and `ordinal`. Chunking is section-aware where headings are detectable, otherwise fixed at about 800 characters with about 100 characters of overlap; very short fragments (under 80 characters) are dropped. Each manifest paper must already be in the cache before `ingest` runs.

## Implemented: shared indexes

`index` builds both retrieval indexes from the chunk file:

```bash
# Postgres must be up (docker compose up -d)
uv run python -m rag_playground index
```

- **pgvector**: chunk rows + embeddings go into the `chunks` table
  (schema created if missing; the pgvector refill is one transaction,
  and the BM25 pickle is written before that commit so both indexes
  update together). Embedding model:
  `sentence-transformers/all-MiniLM-L6-v2`
  (384 dims), pinned to revision
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` so runs are reproducible;
  the model downloads on first use. (The previously pinned revision
  `b25d303…` was removed from the Hugging Face hub in June 2026, so the
  pin was re-resolved; already-built indexes should be rebuilt to stay
  on one revision.)
- **BM25**: built in Python and saved to `corpus/cache/bm25.pkl`.
  The tokenizer lowercases, emits alphanumeric runs, and additionally
  keeps identifier-style tokens whole (e.g. `ViT-L/16`, `BERT_LARGE`),
  so exact model-name queries match; parts (`vit`, `l`, `16`) are
  emitted too.
- **Reference sections**: chunks whose section heading is a reference
  list (`6 References`, `Bibliography`, …) are excluded from both
  indexes; the excluded count is printed.
- **Database URL**: `DATABASE_URL` env var, default
  `postgres://rag_playground:rag_playground@localhost:5432/rag_playground` (matches
  `docker-compose.yml`).

`search` queries either index:

```bash
uv run python -m rag_playground search "shortcut connections resnet"          # vector top-5
uv run python -m rag_playground search "ViT-L/16" --mode bm25                 # BM25 top-5
uv run python -m rag_playground search "Adam warmup" --n 10                   # more results
```

Output per result: chunk id, paper id, section, score (cosine
similarity for vector, raw BM25 for bm25), and the first ~120
characters. Scores from the two modes are not comparable.

The opt-in pgvector integration test runs against the real database
when it is up:

```bash
RAGPLAYGROUND_PGVECTOR_TEST=1 uv run pytest -m pgvector
```

The advanced pipeline uses a cross-encoder for reranking:
`cross-encoder/ms-marco-MiniLM-L-6-v2`, pinned to revision
`233902d25c440f23af6f7d6e94d2946bac0bee0a` (resolved from the HF hub,
2026-12-28); it downloads on first use.

## Implemented: all five types runnable (slices 5–7)

`pipeline` runs one retrieval pipeline and prints the same per-chunk
format as `search`:

```bash
uv run python -m rag_playground pipeline --type naive    --question "Adam warmup"
uv run python -m rag_playground pipeline --type advanced --question "shortcut connections resnet" --k 5
uv run python -m rag_playground pipeline --type hybrid   --question "ViT-L/16" --k 5
uv run python -m rag_playground pipeline --type graphrag --question "..." --k 5
uv run python -m rag_playground pipeline --type agentic  --question "..." --k 5
```

- **naive** — top-k vector search.
- **advanced** — top-N vector candidates (default 25,
  `--candidates` to override), rescored by the cross-encoder; the
  rerank score replaces the vector score in the output.
- **hybrid** — top-N (default 50, `--candidates` to override) from
  vector search and BM25, fused with Reciprocal Rank Fusion
  (`1/(60 + rank)`, 1-based ranks, a chunk in both lists keeps the
  summed score); the RRF score is printed and is not comparable with
  either single-index score.
- **graphrag** — matches question entities in a small graph of papers,
  architectures, and methods (edges extracted by an LLM, reviewed YAML at
  `corpus/graph_edges.yaml`), takes hybrid seeds, and follows the
  architecture-relation chain between them; edge chunks cite their source
  paper and chunk.
- **agentic** — an LLM controller loop: search, read the evidence, decide
  whether it is enough, reformulate the query if not, stop on its own or
  at the step limit. There is no rule-based fallback — a controller
  failure fails loudly. Step 1 always searches with the question verbatim.

## Ways to run

```bash
# build shared indexes once
# (done — see "Implemented: shared indexes" above)
```

```bash
# run all questions through all five types and write the comparison
uv run python -m rag_playground compare --out results/

# run one question through one type, showing retrieved evidence
uv run python -m rag_playground ask --type hybrid --question Q3
```

Both are implemented — see "Implemented: generation and comparison" below.

Generation is optional: if no LLM is configured, `compare` still writes
the retrieval-only comparison with answers marked "not generated".

## Implemented: generation and comparison (slice 4)

`ask` retrieves evidence with one pipeline and generates an answer from
it; `compare` runs every provided question through every implemented
type and writes `results/report.md` and `results/trace.json` (gold hit,
gold rank, evidence, answer, model, token usage per run).

```bash
uv run python -m rag_playground ask --type hybrid --question "What does the model name ViT-L/16 mean?"
uv run python -m rag_playground compare --out results/
```

The generator is an OpenAI-compatible chat client. Model ID is pinned to
`deepseek/deepseek-v4.1-flash-1017` via OpenRouter (owner decision,
2026-12-22); temperature 0. Configure it with a gitignored `.env` at the
repo root (copy `.env.example`):

```dotenv
RAGPLAYGROUND_LLM_BASE_URL=https://openrouter.ai/api/v1
RAGPLAYGROUND_LLM_API_KEY=sk-or-v1-...
# RAGPLAYGROUND_LLM_MODEL=deepseek/deepseek-v4.1-flash-1017
```

Real environment variables win over `.env`. Pointing `BASE_URL` at a
local OpenAI-compatible server (e.g. Ollama) needs no code changes.

## Implemented: question interface (slice 7)

People using the playground choose one of the provided questions (Q1 to Q5) or type their own. The interface is a small local web page in Python (stdlib `http.server`, no web framework), not a multi-turn chat. Each question is answered on its own.

The page shows the five RAG types side by side for that question: retrieved evidence, steps, and timing, plus the answer if generation is on. For a provided question, it also shows whether the gold evidence was retrieved. A question someone types has no gold label, so those columns are left blank rather than guessed.

```bash
# open the local question interface
uv run python -m rag_playground ui
```

The command-line comparison above stays available for a full run of every provided question through every type.

## Reading the comparison

1. Start with **Q1**. If naive RAG already retrieves the gold passage, the extra cost of the other types buys nothing for plain lookups.
2. On **Q2**, compare the rank of the gold passage for naive and advanced. Reranking helps only if the gold passage was in the wider candidate set.
3. On **Q3**, compare vector-only ranking with the fused hybrid ranking for the exact model name.
4. On **Q4**, check whether the evidence includes both citation links in the chain, and whether each returned graph fact cites its source paper and chunk.
5. On **Q5**, look at the number of steps and the reformulated queries, and whether the evidence comes from the Transformer paper rather than BERT's own position embeddings. More steps mean more latency and, with an LLM, more calls.
