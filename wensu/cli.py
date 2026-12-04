"""Index local documents and retrieve candidate evidence with Docling."""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from .api import DEFAULT_MODEL, ModelMismatchError, SearchOptionsError, _iter_ingest, _iter_search


def main() -> None:
    parser = argparse.ArgumentParser(prog="wensu", description=__doc__)
    parser.add_argument("--db", type=Path, help="SQLite index for ingest and search")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help="Model ID or local model directory"
    )
    parser.add_argument("--artifacts", type=Path, help="Local Docling model directory")
    ocr = parser.add_mutually_exclusive_group()
    ocr.add_argument("--no-ocr", action="store_true", help="Skip OCR for digital PDFs")
    ocr.add_argument(
        "--full-page-ocr", action="store_true", help="OCR every page of scanned PDFs"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Verify local dependencies and DOCX parsing")
    check.add_argument("--local-model", type=Path, help="Also test a local embedding model")
    ingest = commands.add_parser("ingest")
    ingest.add_argument("materials", type=Path, nargs="+")
    query = commands.add_parser("search")
    query.add_argument("document", type=Path)
    query.add_argument("--top-k", type=int, default=5)
    query.add_argument("--min-score", type=float, default=0.0)
    args = parser.parse_args()
    if args.command != "check" and args.db is None:
        parser.error("--db is required for ingest and search")
    try:
        if args.command == "check":
            from .environment import check_environment

            check_environment(args.local_model)
        else:
            run(args)
    except (ModelMismatchError, SearchOptionsError) as exc:
        parser.error(str(exc))
    except (OSError, ValueError, RuntimeError, sqlite3.Error, ImportError) as exc:
        parser.exit(1, f"wensu: {exc}\n")


def run(args: argparse.Namespace) -> None:
    options = {
        "db": args.db,
        "model": args.model,
        "artifacts": args.artifacts,
        "no_ocr": args.no_ocr,
        "full_page_ocr": args.full_page_ocr,
    }
    if args.command == "ingest":
        with closing(_iter_ingest(args.materials, **options)) as indexed:
            for source, count in indexed:
                print(f"Indexed {count} passages from {source}", file=sys.stderr)
    else:
        with closing(
            _iter_search(
                args.document, top_k=args.top_k, min_score=args.min_score, **options
            )
        ) as results:
            for result in results:
                print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
