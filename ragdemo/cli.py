"""Command-line entry for the ragdemo package."""

import argparse

import ragdemo.fetch
import ragdemo.ingest


def main() -> None:
    parser = argparse.ArgumentParser(prog="ragdemo")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="download manifest papers into the local cache")
    sub.add_parser("ingest", help="extract text from cached PDFs and write chunks")
    args = parser.parse_args()
    if args.command == "fetch":
        ragdemo.fetch.run()
    elif args.command == "ingest":
        ragdemo.ingest.run()


if __name__ == "__main__":
    main()
