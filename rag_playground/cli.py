"""Command-line entry for the rag_playground package."""

import argparse
from pathlib import Path

import rag_playground.compare
import rag_playground.fetch
import rag_playground.generate
import rag_playground.graph_extract
import rag_playground.index
import rag_playground.ingest
import rag_playground.search
from rag_playground import graphrag
from rag_playground.pipelines import advanced, agentic, hybrid, naive

PIPELINES = {
    "naive": naive.retrieve,
    "advanced": advanced.retrieve,
    "hybrid": hybrid.retrieve,
    "graphrag": graphrag.retrieve_question,
    "agentic": agentic.retrieve,
}
CANDIDATES_DEFAULT = {"naive": None, "advanced": 25, "hybrid": 50,
                      "graphrag": None, "agentic": None}


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag_playground")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="download manifest papers into the local cache")
    sub.add_parser("ingest", help="extract text from cached PDFs and write chunks")
    sub.add_parser("index", help="build pgvector and BM25 indexes from chunks")
    search = sub.add_parser("search", help="query the vector or BM25 index")
    search.add_argument("query")
    search.add_argument("--n", type=int, default=5, help="number of results (default 5)")
    search.add_argument("--mode", choices=["vector", "bm25"], default="vector")
    pipeline = sub.add_parser("pipeline", help="run a retrieval pipeline")
    pipeline.add_argument("--type", choices=sorted(PIPELINES), required=True)
    pipeline.add_argument("--question", required=True)
    pipeline.add_argument("--k", type=int, default=5, help="number of results (default 5)")
    pipeline.add_argument("--candidates", type=int, default=None,
                          help="candidate pool size (default: per type)")
    ask = sub.add_parser("ask", help="retrieve evidence and generate an answer")
    ask.add_argument("--type", choices=sorted(PIPELINES), required=True)
    ask.add_argument("--question", required=True)
    ask.add_argument("--k", type=int, default=5, help="number of results (default 5)")
    ask.add_argument("--candidates", type=int, default=None,
                     help="candidate pool size (default: per type)")
    sub.add_parser("compare", help="run all questions through all types")
    graph_extract_parser = sub.add_parser(
        "graph-extract",
        help="extract graph edges from all chunks into graph_edges.yaml",
    )
    graph_extract_parser.add_argument("--out", default="corpus/graph_edges.yaml")
    graph_extract_parser.add_argument("--papers", default=None,
                                      help="comma-separated arXiv IDs")
    graph_extract_parser.add_argument("--batch-size", type=int, default=1,
                                      help="chunks per LLM call")
    ui_parser = sub.add_parser(
        "ui", help="serve the local question page (all five types side by side)")
    ui_parser.add_argument("--host", default="127.0.0.1")
    ui_parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "fetch":
        rag_playground.fetch.run()
    elif args.command == "ingest":
        rag_playground.ingest.run()
    elif args.command == "index":
        rag_playground.index.run()
    elif args.command == "search":
        rag_playground.search.run(args.query, n=args.n, mode=args.mode)
    elif args.command in ("pipeline", "ask"):
        kwargs = {}
        default = CANDIDATES_DEFAULT[args.type]
        if args.candidates is not None:
            if default is None:
                parser.error(f"--candidates does not apply to --type {args.type}")
            kwargs["candidates"] = args.candidates
        elif default is not None:
            kwargs["candidates"] = default
        results = PIPELINES[args.type](args.question, k=args.k, **kwargs)
        for chunk_id, paper, section, score, text in results:
            snippet = text[:120].replace("\n", " ")
            print(f"{chunk_id}  {paper}  {section}  {score:.4f}  {snippet}")
        if args.command == "ask":
            answer = rag_playground.generate.answer(args.question, results)
            print(f"\n[{answer['model']}] {answer['text']}")

    elif args.command == "compare":
        rag_playground.compare.run()
    elif args.command == "graph-extract":
        papers = args.papers.split(",") if args.papers else None
        rag_playground.graph_extract.run(path=Path(args.out), papers=papers,
                                  batch_size=args.batch_size)
    elif args.command == "ui":
        from rag_playground import ui
        ui.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
