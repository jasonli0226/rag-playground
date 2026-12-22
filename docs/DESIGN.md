# Design: RAG Playground

Status: design only. No implementation yet.

## 1. Purpose

Show, on one shared corpus of deep learning papers and one shared question set, how five RAG types differ in **what they retrieve**, **how many steps they take**, and **what they cost**. The demo is for teaching and for choosing a retrieval pattern, not for benchmarking production systems.

## 2. Audience

An IT and AI team. Content should be professional and technical: name the components (bi-encoder, cross-encoder, BM25, RRF, entity graph, controller loop), show the retrieved evidence, and avoid marketing claims. Every figure shown must come from a real run.

## 3. Corpus

A set of **15 deep learning papers**. Titles, author lists, and first arXiv submission dates below were checked against each paper's arXiv abstract page on 22 Dec 2026. The year is the year of the first arXiv version.

| # | Paper | Authors | Year | arXiv | Role in the demo |
|---|---|---|---|---|---|
| 1 | Attention Is All You Need | Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin | 2017 | [1706.03762](https://arxiv.org/abs/1706.03762) | Q1 gold (optimizer and warmup); Q4 middle link; Q5 hop 2 (positional encodings) |
| 2 | BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding | Devlin, Chang, Lee, Toutanova | 2018 | [1810.04805](https://arxiv.org/abs/1810.04805) | Q5 hop 1; names `BERT_BASE` and `BERT_LARGE` |
| 3 | Deep Residual Learning for Image Recognition | He, Zhang, Ren, Sun | 2015 | [1512.03385](https://arxiv.org/abs/1512.03385) | Q2 gold ("shortcut connections", identity mapping added to the stacked layers); Q4 end link |
| 4 | An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale | Dosovitskiy, Beyer, Kolesnikov, Weissenborn, Zhai, Unterthiner, Dehghani, Minderer, Heigold, Gelly, Uszkoreit, Houlsby | 2020 | [2010.11929](https://arxiv.org/abs/2010.11929) | Q3 gold (`ViT-L/16`); Q4 start |
| 5 | Densely Connected Convolutional Networks | Huang, Liu, van der Maaten, Weinberger | 2016 | [1608.06993](https://arxiv.org/abs/1608.06993) | Q2 distractor: uses the phrase "skip connections" |
| 6 | RoBERTa: A Robustly Optimized BERT Pretraining Approach | Liu, Ott, Goyal, Du, Joshi, Chen, Levy, Lewis, Zettlemoyer, Stoyanov | 2019 | [1907.11692](https://arxiv.org/abs/1907.11692) | Distractor: BERT variants, Adam, warmup |
| 7 | ALBERT: A Lite BERT for Self-supervised Learning of Language Representations | Lan, Chen, Goodman, Gimpel, Sharma, Soricut | 2019 | [1909.11942](https://arxiv.org/abs/1909.11942) | Distractor: BERT variants |
| 8 | Neural Machine Translation by Jointly Learning to Align and Translate | Bahdanau, Cho, Bengio | 2014 | [1409.0473](https://arxiv.org/abs/1409.0473) | Background: attention before the Transformer |
| 9 | Sequence to Sequence Learning with Neural Networks | Sutskever, Vinyals, Le | 2014 | [1409.3215](https://arxiv.org/abs/1409.3215) | Background: sequence models |
| 10 | Very Deep Convolutional Networks for Large-Scale Image Recognition | Simonyan, Zisserman | 2014 | [1409.1556](https://arxiv.org/abs/1409.1556) | Background: CNN depth |
| 11 | Adam: A Method for Stochastic Optimization | Kingma, Ba | 2014 | [1412.6980](https://arxiv.org/abs/1412.6980) | Graph node for the optimizer; distractor for Q1 |
| 12 | Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift | Ioffe, Szegedy | 2015 | [1502.03167](https://arxiv.org/abs/1502.03167) | Background: training technique |
| 13 | Layer Normalization | Ba, Kiros, Hinton | 2016 | [1607.06450](https://arxiv.org/abs/1607.06450) | Background: normalization used in the Transformer |
| 14 | Generative Adversarial Networks | Goodfellow, Pouget-Abadie, Mirza, Xu, Warde-Farley, Ozair, Courville, Bengio | 2014 | [1406.2661](https://arxiv.org/abs/1406.2661) | Background: different branch of deep learning |
| 15 | Auto-Encoding Variational Bayes | Kingma, Welling | 2013 | [1312.6114](https://arxiv.org/abs/1312.6114) | Background: different branch of deep learning |

Verified anchors used by the questions (checked in the arXiv PDFs):

- *Attention Is All You Need* states that it used the Adam optimizer, and that the learning rate increases linearly for the first `warmup_steps` training steps, with `warmup_steps = 4000`. It adds positional encodings to the input embeddings, using sine and cosine functions. It cites He et al. for residual connections.
- *Deep Residual Learning for Image Recognition* introduces "shortcut connections", described as connections skipping one or more layers. In that paper, the shortcut connections perform identity mapping, and their outputs are added to the outputs of the stacked layers.
- *Densely Connected Convolutional Networks* uses "skip connections" once. It also uses the hyphenated forms "skip-connection" and "skip-connnections"; the second of those is a typo in the paper.
- *An Image is Worth 16x16 Words* explains its naming, giving `ViT-L/16` as the "Large" variant with a 16 × 16 input patch size, and also names `ViT-B/16`, `ViT-B/32`, `ViT-L/32`, and `ViT-H/14`. It describes applying a standard Transformer directly to images.
- *BERT* describes its model as a multi-layer bidirectional Transformer, citing Vaswani et al. (2017), and uses position embeddings.

Design rules for the corpus:

- Each question has **labelled gold evidence**: a set of chunk IDs, with paper and section. Every type is scored against these chunk IDs, including GraphRAG, whose edges each carry the ID of the chunk they came from (section 7).
- Distractors are real passages from related papers, so ranking differences are realistic.
- The corpus stays small enough that a person can check every retrieved chunk by hand.
- Gold labels are written by reading the papers when the corpus is built, not copied from this design.

### 3.1 Copyright and licensing

- The project stores **citations, bibliographic metadata** (title, authors, year, arXiv ID, license, URL), and **links** to each paper.
- **Abstracts or short excerpts** are stored only where the paper's license allows it. Otherwise the project links to the paper.
- **License varies by paper.** Every arXiv page checked for this design lists the arXiv non-exclusive distribution license (`arxiv.org/licenses/nonexclusive-distrib/1.0/`), which lets arXiv distribute the paper but does not grant others redistribution rights. Papers under a Creative Commons license may allow more, subject to their terms.
- Planned handling: a manifest lists each paper with its license. A fetch step downloads papers into a local cache for text extraction and indexing. Downloaded PDFs and extracted full text are not committed unless the license allows it. The `.gitignore` excludes the cache by default.
- Comparison reports show chunk IDs, paper, and section. Whether they include chunk text depends on the license check above; short excerpts for identification are preferred.
- arXiv metadata can be recorded freely; the paper text is what the license governs.

### 3.2 Ingestion and chunking

1. Fetch each paper listed in the manifest into a local cache.
2. Extract text from the PDF, keeping section headings.
3. Chunk by section and paragraph, with a target size and a small overlap. Keep paper ID, title, and section as metadata on every chunk.
4. Parse each reference list into reference records (paper ID, reference number or key, cited title, and the corpus paper ID when the cited paper is in the corpus). Reference entries are **not** chunks: they are left out of the vector and BM25 indexes, because hundreds of short entries would crowd every top-k list.
5. Resolve in-text citations in each chunk (for example `[11]`) against the reference records and store them as chunk metadata. When a chunk is passed to the generator, its resolved citations go with it as one short header line, for every type alike. This is how a type that finds the Transformer's residual-connection chunk can see that `[11]` is He et al.

The same chunks feed every type, so differences come from retrieval, not from chunking. PDF extraction can break equations, tables, and two-column layouts; extraction quality should be checked on the gold passages before any comparison run.

## 4. Demo questions

| ID | Question | Aimed at | Why it separates the types |
|---|---|---|---|
| Q1 | Which optimizer did "Attention Is All You Need" use to train the Transformer, and for how many steps was the learning rate warmed up? | Naive | Single clear passage in one paper; naive RAG should succeed. Adam and warmup are also mentioned in BERT, RoBERTa, and ViT, which adds mild competition |
| Q2 | What do ResNets add around a block of layers so that a very deep network is easier to optimize, and how is the block's input combined with its output? | Advanced | Vocabulary mismatch: the question avoids "shortcut", "skip", and "residual"; the ResNet paper says "shortcut connections" and "identity mapping". DenseNet describes ResNets and its own concatenating "skip connections", so it competes closely. A cross-encoder that reads the question and passage together can promote the right passage |
| Q3 | What does the model name `ViT-L/16` mean? | Hybrid | Rare exact token; `ViT-B/16`, `ViT-L/32`, and `ViT-H/14` are near-identical strings that embeddings can blur, while BM25 matches `ViT-L/16` exactly |
| Q4 | The Vision Transformer's encoder follows the design of an earlier text model. Which paper does the paper that introduced that text model cite for the connections it places around each sub-layer? | GraphRAG | Answer is a chain across three papers: ViT builds on the Transformer; the Transformer paper wraps each sub-layer in a residual connection and cites He et al. for it. The question names neither the Transformer nor residual connections, so flat top-k retrieval on the question is expected to return ViT passages, not the cited source |
| Q5 | BERT reuses the encoder of an earlier architecture. In the paper that introduced that architecture, how is each token's location in the input represented? | Agentic | The second search key (the Transformer paper) is found in the first step. The question avoids the Transformer paper's own wording ("position of the tokens in the sequence"), and BERT's position embeddings are a likely distractor for single-shot retrieval |

Question wording rule: a question must not repeat the wording of its gold passage, except where shared wording is the point (Q1, and the exact token in Q3). Earlier drafts of Q2 and Q5 copied phrases from the gold passage ("skipping one or more layers", "position of the tokens in the sequence"), which would let naive RAG find it directly.

Q2, Q4, and Q5 are drafts until the pilot run (section 7.2) confirms they behave as intended. Q4 also depends on an anchor not yet checked: that the ViT paper says its encoder follows the original Transformer.

### 4.1 Predicted results

Expected gold hit per (question, type), written before any run. The comparison report shows the real result next to each prediction. A wrong prediction is reported, not hidden; it is part of the lesson.

| | Naive | Advanced | Hybrid | GraphRAG | Agentic |
|---|---|---|---|---|---|
| Q1 | hit | hit | hit | hit | hit |
| Q2 | miss or low rank | hit | uncertain | uncertain | hit |
| Q3 | uncertain | uncertain | hit | hit (via `variant_of`) | hit |
| Q4 | miss | miss | miss | hit | uncertain |
| Q5 | miss | miss | miss | uncertain | hit |

Optional extra questions, if useful later: one that needs no retrieval, and one that no paper in the corpus answers, to see whether a type says so.

**Honest overlap.** GraphRAG may also handle Q5 if the graph links BERT to the Transformer and the Transformer to positional encodings, and agentic RAG may also handle Q4 by following citations step by step. The comparison should report that rather than hide it; showing where types overlap is part of the lesson.

## 5. The five pipelines

**Evidence budget.** Every type passes at most k chunks to the generator, with the same k (planned: 4). Single-shot types take their top k. GraphRAG and agentic RAG may look at more chunks while searching, but must select at most k for the final answer; how each one selects is described below. Q4 needs three pieces of evidence and Q5 needs two, so k = 4 leaves room for both.

### 5.1 Naive RAG
1. Embed the question with the same bi-encoder used for chunks.
2. Take the top-k chunks by cosine similarity.
3. Pass those chunks and the question to the generator.

### 5.2 Advanced RAG with reranking
1. Retrieve a wider candidate set with the bi-encoder (planned: top 20).
2. Score each (question, candidate) pair with a cross-encoder.
3. Keep the top-k by cross-encoder score.
4. Generate from those.

Optional and simple: query rewriting before retrieval. Left out of the first version unless it stays transparent.

### 5.3 Hybrid retrieval
1. Vector search: top-n by cosine similarity in pgvector.
2. Keyword search: top-n by BM25 in Python over the same chunks. Postgres full-text search (`ts_rank`) is not BM25 and is not used as the keyword ranker.
3. Fuse with Reciprocal Rank Fusion: score(chunk) = sum over lists of 1 / (c + rank), with c = 60 as the common default.
4. Keep the top-k fused chunks and generate.

RRF is used because it combines ranks and does not need the two score scales to match. Tokenization matters for identifiers: the BM25 tokenizer should keep names such as `ViT-L/16` and `BERT_LARGE` as whole tokens as well as splitting them, and the choice must be recorded.

### 5.4 GraphRAG (lightweight local graph)
What is planned, stated plainly:

- **Nodes.** Papers, architectures and models (for example Transformer, BERT, ViT, ResNet), methods and components (residual connections, positional encoding, Adam, layer normalization), and datasets.
- **Edges.** `introduces` (paper → architecture or method), `builds_on` or `uses` (architecture → architecture or method), `cites` (paper → paper), `evaluated_on` (model → dataset), and `variant_of` (for example `ViT-L/16` → ViT). Each edge keeps the ID of the chunk it came from.
- **Extraction.** `cites` edges come from the reference records and resolved in-text citations (section 3.2), with no LLM. All other edges are extracted by the LLM **once, at build time**, chunk by chunk. The result is saved to `corpus/graph_edges.yaml` with each edge's source chunk ID and the extraction model ID, reviewed by hand, and committed. Every run loads that file, so the graph is the same from run to run and extraction costs nothing per run. Edges removed or added during review are marked as such, so the report can say how much the LLM got right. The file holds names and relations, not paper text.
- **Graph.** A local in-memory graph (for example NetworkX). **This is a lightweight local graph, not Microsoft GraphRAG**: no Microsoft GraphRAG indexing, no community detection, and no community summaries in the first version.
- **Retrieval.** Find the entities named in the question (exact and alias match, with embedding match as a fallback), expand their neighbourhood along the relevant edge types, and return the edges on the connecting paths, each with its source paper and chunk. The source chunks of the returned edges, in path order with duplicates removed, are the final evidence, up to k.
- **Not covered:** global "what are the main themes across these papers" questions that community summaries answer.

### 5.5 Agentic RAG
A loop with a step limit:

1. **Decide**: does this question need retrieval? If not, answer directly.
2. **Search**: run a retrieval tool. Planned default tool: hybrid retrieval, so the agent builds on the strongest single-shot retriever.
3. **Assess**: is the evidence enough to answer? Identify what is missing.
4. **Reformulate**: write a new query for the missing part, often using something found in the previous step (for Q5, the architecture BERT builds on).
5. Repeat from 2 until the evidence is enough or the step limit is reached (planned: 4 searches).
6. **Select and answer**: the LLM picks at most k of the collected chunks as final evidence, then answers from them. The trace records every chunk seen and which ones were kept.

The controller is the LLM: it chooses the next action and writes the queries. There is no rule-based fallback; if the LLM is unreachable, the run fails with a clear error rather than substituting a scripted loop. Model outputs must never be faked.

The trace of each step (decision, query, retrieved chunks, assessment) is part of the output, because the trace is what makes the loop visible.

## 6. Shared vs per-type components

| Component | Shared by |
|---|---|
| Paper manifest, local fetch, text extraction, and chunking | All |
| Chunk embeddings and vector index | Naive, advanced, hybrid, agentic (via its tool); GraphRAG optionally for entity matching |
| BM25 index | Hybrid, agentic (via its tool) |
| Cross-encoder | Advanced |
| Paper and entity graph | GraphRAG |
| Generator (LLM) | All |
| Question set and gold labels | All |

Sharing indexes is honest here: the types differ in how they search and combine evidence, not in how the corpus is prepared.

## 7. Comparison method

One run executes every question through every type, with the same k and the same generator settings.

Per (question, type):

| Field | Meaning |
|---|---|
| Final evidence | The at most k chunk IDs passed to the generator, with paper and section; for GraphRAG also the edges they came from |
| Gold hit | Whether every gold chunk is in the final evidence. This is the primary score |
| Gold seen | Whether every gold chunk appeared anywhere during search, even if not kept. Differs from gold hit only for GraphRAG and agentic RAG |
| Gold rank | Naive, advanced, hybrid: rank of each gold chunk in the final list. GraphRAG: position along the returned path. Agentic: the search step where each gold chunk first appeared, and its rank in that step |
| Retrieval steps | Number of searches or graph lookups |
| Timing | Retrieval, reranking or graph expansion, and generation, measured separately; warm-up excluded and stated |
| Answer | Generated answer |
| LLM usage | Model ID, endpoint, calls, and tokens |
| Notes | Graph extraction model and review counts, BM25 tokenizer, anything unusual |

Outputs: a Markdown comparison report (one table per question, plus a summary grid of gold hits) and a JSON file with the full traces. Timing is reported from the run itself, on the machine that ran it.

Scoring is deliberately simple: gold-evidence hit and rank, plus a human read of the answers. No automated answer grading in the first version.

### 7.1 Question interface

The comparison report is for a prepared run. The demo also needs a way for a person to try a question themselves.

- **Choose a provided question.** The page lists Q1 to Q5. Selecting one runs that question.
- **Type a question.** The person can enter their own question about the same paper corpus.
- **Compare the types.** One submission runs the question through all five types and shows them side by side: retrieved evidence, retrieval steps, and timing, plus the generated answer.
- **Gold evidence.** Shown only for a provided question, which has labelled gold evidence. A typed question has no gold label, so gold hit and gold rank are not shown.
- **Not a conversation.** Each question is independent. The interface does not keep a chat history or use earlier turns to rewrite the next question. Agentic RAG may still search more than once inside that one question.

Planned form: a small local web page in Python, started with `uv run python -m rag_playground ui`. The exact UI library is not chosen yet. The command-line runner remains for the full comparison across the provided questions.

### 7.2 Pilot run

Before the other four pipelines are built, run a pilot:

1. Ingest the corpus and check extraction on the gold passages.
2. Run naive RAG only on Q1 to Q5 and record the gold rank for each.
3. If naive RAG already ranks the gold evidence in its top k for Q2, Q4, or Q5, reword that question and run again. Q1 should succeed; Q3 is checked against section 4.1.
4. Record the pilot results and any rewording in `results/pilot.md`.

The pilot checks that each question can show a difference before time is spent on the pipelines meant to fix it.

## 8. Stack, models, and keys (planned)

- Embeddings: a small local sentence-transformers model, for example `all-MiniLM-L6-v2`. A model trained on scientific text is an option if general embeddings struggle with paper language.
- Reranker: a small local cross-encoder, for example `ms-marco-MiniLM-L-6-v2`.
- Language: Python. TypeScript was considered and not chosen, because the local embedding model, cross-encoder, PDF extraction, and graph library are simpler in Python.
- Environment: uv, with `pyproject.toml` and `uv.lock`. Commands run through `uv run`.
- Vector store: Postgres with the pgvector extension, planned to run locally in Docker. It stores chunks, metadata, and embeddings, and runs cosine search.
- BM25: a BM25 implementation in Python. The index is built in Python from the chunks stored in Postgres and kept as a local index, not as a Postgres full-text index. Postgres full-text search is not BM25.
- PDF text extraction: a local library.
- Graph: NetworkX, held in memory in Python. The graph is not stored in Postgres.
- LLM: required. It generates answers for every type and drives the agentic controller. Demo questions, typed questions, and retrieved chunks are sent to the configured endpoint.
  - One OpenAI-compatible chat client. Base URL, model ID, and API key come from environment variables, and are checked at startup; a missing value stops the run with a clear message.
  - Default endpoint: OpenRouter, with an open model. The model ID is pinned to an exact version, not a "latest" alias, and recorded in every report.
  - Local option: the same client pointed at a local OpenAI-compatible server, for example Ollama on a GPU workstation. No code changes; only the environment variables differ.
  - Temperature 0 for generation and the controller. Hosted models are still not fully deterministic, so a report states the model and endpoint it used.

Model choices are proposals and will be confirmed when implementation starts.

## 9. Proposed project structure

```
rag-playground/
├── README.md
├── pyproject.toml             # Python project managed by uv
├── uv.lock                    # locked dependencies
├── docker-compose.yml         # local Postgres with pgvector
├── docs/
│   ├── DESIGN.md
│   └── ARCHITECTURE.md
├── corpus/
│   ├── manifest.yaml          # citations, metadata, license, URL per paper
│   ├── graph_edges.yaml       # LLM-extracted graph edges, reviewed by hand
│   └── cache/                 # fetched PDFs and extracted text, local only, gitignored
├── questions/
│   └── questions.yaml         # questions, target type, gold evidence
├── rag_playground/
│   ├── fetch.py               # download papers listed in the manifest
│   ├── ingest.py              # extract text and chunk
│   ├── indexes.py             # embeddings, pgvector in Postgres, BM25 in Python
│   ├── pipelines/
│   │   ├── naive.py
│   │   ├── advanced.py
│   │   ├── hybrid.py
│   │   ├── graphrag.py
│   │   └── agentic.py
│   ├── generate.py            # LLM client and answer generation
│   ├── compare.py             # runner and report writer
│   ├── cli.py
│   └── ui.py                  # local page: provided question or typed question
├── results/                   # reports and traces from real runs
└── tests/                     # small checks on chunking, fusion, gold labels
```

## 10. Out of scope (for now)

- Any implementation, notebooks, or runnable demo
- Downloading papers into the project
- Reusing or modifying `md-rag-chatbot`, `llm-rag-cli`, or `azure-search-openai-demo`
- Full Microsoft GraphRAG indexing and community summaries
- Other RAG variants: corrective, self, adaptive, multimodal
- Figures, tables, and equations as retrieval targets (text only in the first version)
- A hosted or multi-user web app. The planned interface is a local page for one person at a time
- Multi-turn chat history
- Production concerns such as access control, scale, and evaluation on internal data

## 11. Open decisions

1. Whether to include query rewriting in advanced RAG.
2. Whether to add the optional "no retrieval needed" and "unanswerable" questions.
3. Whether any paper's license allows storing its abstract or excerpts in the repository.
4. Whether to use a general or a scientific embedding model.
