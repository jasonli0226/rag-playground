"""Command-line entry for the ragdemo package."""

import argparse

import ragdemo.fetch
import ragdemo.index
import ragdemo.ingest
import ragdemo.search


def main() -> None:
    parser = argparse.ArgumentParser(prog="ragdemo")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="download manifest papers into the local cache")
    sub.add_parser("ingest", help="extract text from cached PDFs and write chunks")
    sub.add_parser("index", help="build pgvector and BM25 indexes from chunks")
    search = sub.add_parser("search", help="query the vector or BM25 index")
    search.add_argument("query")
    search.add_argument("--n", type=int, default=5, help="number of results (default 5)")
    search.add_argument("--mode", choices=["vector", "bm25"], default="vector")
    args = parser.parse_args()
    if args.command == "fetch":
        ragdemo.fetch.run()
    elif args.command == "ingest":
        ragdemo.ingest.run()
    elif args.command == "index":
        ragdemo.index.run()
    elif args.command == "search":
        ragdemo.search.run(args.query, n=args.n, mode=args.mode)


if __name__ == "__main__":
    main()
