# Building the Demo: Work Log

Status: living document, updated as slices land.

This page records how the demo was built: what each slice did, what went
wrong, and what was learned. It is an explanation doc — the *why* behind
the code, for someone reading the repo later or building something
similar. The design is `DESIGN.md`; the mechanics are in `ARCHITECTURE.md`.

## Progress

| Slice | Content | Status |
|---|---|---|
| 1 | Scaffold (uv, pytest, ruff), paper manifest, fetch + PDF extraction + chunking | Merged (PR #1) |
| 2 | Shared indexes: pgvector embeddings + Python BM25 | Merged (PR #2) |
| 3 | Retrieval pipelines: naive, advanced (cross-encoder rerank), hybrid (RRF) | Merged (PR #3) |
| 4 | LLM answer generation, question set with gold labels, comparison runner | Merged (PR #5) |
| 5 | GraphRAG: edge extraction tooling (PR #6); anchored-walk pipeline + reviewed edges (PR #8) | Merged |
| 6 | Agentic RAG: controller loop (decide → search → assess → reformulate) | Merged (PR #9) |
| 7 | Local question interface (`rag_playground ui`) | Merged (PR #10) |
| — | Full 5×5 comparison run: `results/report.md` + `results/trace.json` | Next |

## How the work is sliced

Each slice is one pull request and leaves the repo runnable end to end:
scaffold first, then the shared substrate (indexes), then single-shot
retrieval, then generation on top of it, then the two multi-step types
that build on the earlier pieces, then the interface. The shared
components (corpus, chunking, indexes, generator, question set) exist
once and every type consumes them, per DESIGN §6 — so the comparison
measures the *retrieval strategies*, not differing plumbing.

## What each slice taught

### Slices 1–3: corpus and retrieval

- **PDF extraction is where quality is won or lost.** Two-column
  arXiv layouts, tables, and ligatures all break naive extraction. The
  gold passages were checked by reading the extracted text, not by
  trusting the parser.
- **pgvector needs an explicit cast.** Cosine queries must use
  `%s::vector`; passing a Python list fails or misbehaves silently
  (fixed in PR #4).
- **Pinning model revisions from the Hugging Face hub is brittle the
  other way too:** if a repo is force-updated, the recorded revision 404s.
  The fix was to re-resolve the revision from the hub rather than wipe
  the cache (also PR #4). The reranker is pinned to
  `ms-marco-MiniLM-L-6-v2` revision `233902d…bee0a` for run-to-run
  consistency.
- **Reference lists are excluded from the indexes** (~short chunks that
  crowd every top-k list). The BM25 index is built only from non-reference
  chunks; the same rule now applies to graph extraction.

### Slice 4: generation and comparison

- **Config lives in the environment, checked at startup.** Model ID is
  pinned to an exact version (`deepseek/deepseek-v4.1-flash-1017` via
  OpenRouter, temperature 0), never a "latest" alias; the pin and
  endpoint are recorded in every report. A gitignored `.env` (loaded via
  python-dotenv) makes local runs practical; real environment variables
  win.
- **Gold labels come from the ingested corpus**, read chunk by chunk —
  not from the design doc. Q1–Q3 anchors were verified against
  `chunks.jsonl` before being committed (e.g. Q3 gold `2010.11929_32`
  is the "Model Variants" chunk, and the live run confirmed hybrid ranks
  it #1).
- **One endpoint failure must not lose a comparison run.** Generation
  errors are caught per run and recorded as "generation failed: …" —
  a full run of question × type cells is too expensive to throw away.
- **The missing-config test broke locally** once a real `.env` existed:
  the test must run outside the repo directory so a developer's own
  `.env` cannot satisfy the assertion.
- **Model outputs are never faked.** Every figure in a report comes from
  a real run; untested paths are marked as such.

### Slice 5 (so far): graph extraction

- **Extraction is offline and one-shot.** Every chunk gets one LLM call
  asking for entities and typed relations (`introduces`, `builds_on`,
  `uses`, `cites`, `evaluated_on`, `variant_of`), with the chunk ID
  attached to each edge. The result goes to `corpus/graph_edges.yaml`,
  is hand-reviewed, and is committed; runs load the file, so per-query
  extraction cost is zero and the graph never drifts between runs.
- **LLM replies are the failure surface.** Over a few hundred chunks the
  model produced markdown-fenced JSON, malformed JSON, and bare prose.
  Handling: strip fences, one bounded retry with a stricter instruction,
  then fail with the chunk ID named so the bad reply can be inspected.
- **Checkpointing after every chunk** turned crashes into no-ops: the
  next run resumes from the file and no completed chunk is re-billed.
- **Throughput is the real cost.** Sequential extraction ran at roughly
  2.3 chunks/minute (~15 hours for all 2206 chunks), so the run was
  scoped with `--papers` to the four papers on the question chains
  (ViT, Transformer, BERT, ResNet; 728 chunks). Backfilling the rest can
  happen in the background later.
- **Known gap vs the design:** the design wants `cites` edges from parsed
  reference records and in-text citations resolved to chunk metadata
  (§3.2) with no LLM. Ingestion does not yet produce either, so the
  extraction LLM sees a bare `[11]` and cannot reliably name the cited
  paper. Until ingestion catches up, `cites` edges are LLM-extracted and
  the gap is visible in the YAML review.
- **Deviation noted, not hidden:** splitting citation resolution out of
  ingestion is a simplification; the trade-off is written here and in the
  PR so the comparison report can state how many `cites` edges needed
  hand correction.

## Conventions that held up

- **TDD on every slice.** Tests first, watch them fail, then the minimum
  code. The suite is small but each behavior change has a test that would
  fail without it; integration tests against real pgvector run opt-in
  (`RAGPLAYGROUND_PGVECTOR_TEST=1`) with docker compose.
- **One PR per slice, runnable at every merge.** `main` always works:
  fetch → ingest → index → search → pipeline → ask → compare all run
  after any merged slice.
- **Design drift is recorded, not silently patched.** When reality
  diverges from `DESIGN.md` (citation resolution, extraction cost), the
  divergence is written down in the PR and here.
