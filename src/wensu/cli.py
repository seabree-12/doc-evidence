"""Index local documents and retrieve candidate evidence with Docling."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.typing import NDArray
    import numpy as np
    from docling.document_converter import DocumentConverter

MODEL = "BAAI/bge-small-zh-v1.5"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："  # noqa: RUF001
SENTENCE_BOUNDARY = re.compile(r"(?<=[。！？!?])(?=[^。！？!?])|(?<=\.)(?=\s|$)|(?=\n)")  # noqa: RUF001


@dataclass(frozen=True)
class Passage:
    text: str
    pages: list[int]
    item_ref: str
    section: str
    regions: list[dict]
    header: str = ""

    def embedding_text(self) -> str:
        context = [value for value in (self.section, self.header) if value and value != self.text]
        return "\n".join([*context, self.text])

    def location(self) -> dict:
        return {"pages": self.pages, "item_ref": self.item_ref, "regions": self.regions}


class Encoder:
    def __init__(self, model: str) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model, use_safetensors=True).to("cpu").eval()

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        import numpy as np

        torch = self.torch
        batches = []
        for start in range(0, len(texts), 16):
            inputs = self.tokenizer(
                texts[start : start + 16],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            with torch.inference_mode():
                pooled = self.model(**inputs).last_hidden_state[:, 0]
                normalized = torch.nn.functional.normalize(pooled, dim=1)
            batches.append(normalized.numpy().astype("<f4", copy=False))
        return np.concatenate(batches)


def read_passages(converter: DocumentConverter, path: Path) -> Iterator[Passage]:
    from docling.datamodel.base_models import ConversionStatus
    from docling_core.types.doc import SectionHeaderItem, TableItem, TextItem, TitleItem

    result = converter.convert(path)
    if result.status != ConversionStatus.SUCCESS:
        raise ValueError(f"Incomplete conversion for {path}: {result.status.value}")

    headings: list[tuple[int, str]] = []
    for item, _ in result.document.iterate_items():
        regions = [
            {"page": prov.page_no, "bbox": prov.bbox.model_dump(mode="json")}
            for prov in getattr(item, "prov", [])
        ]
        pages = sorted({region["page"] for region in regions})
        if isinstance(item, TextItem):
            text = item.orig.strip() or item.text.strip()
            if text and isinstance(item, (TitleItem, SectionHeaderItem)):
                level = 0 if isinstance(item, TitleItem) else item.level
                while headings and headings[-1][0] >= level:
                    headings.pop()
                headings.append((level, text))
            if text:
                section = " / ".join(title for _, title in headings)
                yield Passage(text, pages, item.self_ref, section, regions)
        elif isinstance(item, TableItem):
            section = " / ".join(title for _, title in headings)
            headers: dict[int, str] = {}
            for number, row in enumerate(item.data.grid, start=1):
                for column, cell in enumerate(row):
                    if cell.column_header and cell.text.strip():
                        headers[column] = cell.text.strip()
                text = " | ".join(cell.text for cell in row)
                if any(cell.text.strip() for cell in row):
                    header = " | ".join(
                        f"{headers[column]}: {cell.text}"
                        for column, cell in enumerate(row)
                        if column in headers and not cell.column_header and cell.text.strip()
                    )
                    yield Passage(
                        text, pages, f"{item.self_ref}/row/{number}", section, regions, header
                    )


def add_materials(
    db: sqlite3.Connection,
    converter: DocumentConverter,
    encoder: Encoder,
    files: list[Path],
) -> None:
    for path in files:
        source = str(path.resolve())
        passages = list(read_passages(converter, path))
        if not passages:
            raise ValueError(f"No searchable text in {source}. Check the OCR setting.")
        vectors = encoder.encode([entry.embedding_text() for entry in passages])
        with db:
            db.execute("DELETE FROM passages WHERE source = ?", (source,))
            db.executemany(
                "INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    (
                        source,
                        entry.item_ref,
                        entry.section,
                        entry.text,
                        json.dumps(entry.pages),
                        json.dumps(entry.regions),
                        vector.tobytes(),
                    )
                    for entry, vector in zip(passages, vectors, strict=True)
                ),
            )
        print(f"Indexed {len(passages)} passages from {source}", file=sys.stderr)


def document_sentences(passages: Iterator[Passage]) -> Iterator[dict]:
    for passage in passages:
        start = 0
        ends = (match.start() for match in SENTENCE_BOUNDARY.finditer(passage.text))
        for end in (*ends, len(passage.text)):
            original = passage.text[start:end]
            sentence = original.strip()
            if sentence:
                offset = start + len(original) - len(original.lstrip())
                yield {
                    "sentence": sentence,
                    "location": passage.location() | {
                        "char_start": offset,
                        "char_end": offset + len(sentence),
                    },
                }
            start = end


def search(
    db: sqlite3.Connection,
    converter: DocumentConverter,
    make_encoder: Callable[[], Encoder],
    path: Path,
    top_k: int,
    min_score: float,
) -> None:
    import numpy as np

    rows = db.execute(
        "SELECT source, item_ref, section, text, pages, regions, embedding "
        "FROM passages ORDER BY source, item_ref"
    ).fetchall()
    matrix = np.stack([np.frombuffer(row[6], dtype="<f4") for row in rows]) if rows else None
    sentences = list(document_sentences(read_passages(converter, path)))
    if not sentences:
        raise ValueError(f"No searchable sentences in {path}. Check the OCR setting.")

    encoder = make_encoder() if rows else None
    for index, entry in enumerate(sentences):
        sentence = entry["sentence"]
        neighbors = "\n".join(
            item["sentence"] for item in sentences[max(0, index - 1) : index + 2]
        )
        result = entry | {
            "document": str(path.resolve()),
            "sentence_no": index + 1,
            "context": neighbors,
            "review_status": "待复核",
            "single": [],
            "with_neighbors": [],
        }
        merged = {}
        if encoder is not None and matrix is not None:
            queries = encoder.encode([QUERY_PREFIX + sentence, QUERY_PREFIX + neighbors])
            for kind, query in zip(("single", "with_neighbors"), queries, strict=True):
                scores = matrix @ query
                hits = np.argsort(-scores, kind="stable")[:top_k]
                for rank, hit in enumerate(hits, start=1):
                    score = float(scores[hit])
                    if score < min_score:
                        break
                    source, item_ref, section, excerpt, pages, regions, _ = rows[hit]
                    candidate = {
                        "source": source,
                        "filename": Path(source).name,
                        "item_ref": item_ref,
                        "section": section,
                        "text": excerpt,
                        "pages": json.loads(pages),
                        "regions": json.loads(regions),
                    }
                    result[kind].append(candidate | {"rank": rank, "score": score})
                    item = merged.setdefault(hit, candidate | {"routes": {}})
                    item["routes"][kind] = {"rank": rank, "score": score}

        candidates = sorted(
            merged.values(),
            key=lambda item: max(route["score"] for route in item["routes"].values()),
            reverse=True,
        )
        result["candidates"] = [
            candidate | {"rank": rank} for rank, candidate in enumerate(candidates, start=1)
        ]
        result["retrieval_status"] = "已找到候选" if candidates else "未找到候选"
        print(json.dumps(result, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(prog="wensu", description=__doc__)
    parser.add_argument("--db", type=Path, help="SQLite index for ingest and search")
    parser.add_argument(
        "--model", default=MODEL, help="Model ID or local model directory"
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
    if args.command == "search" and (args.top_k < 1 or not args.db.is_file()):
        parser.error("search requires an existing database and a positive --top-k")

    if args.command == "search" and not -1 <= args.min_score <= 1:
        parser.error("--min-score must be between -1 and 1")

    try:
        if args.command == "check":
            from .environment import check_environment

            check_environment(args.local_model)
        else:
            run(args, parser)
    except (OSError, ValueError, RuntimeError, sqlite3.Error, ImportError) as exc:
        parser.exit(1, f"wensu: {exc}\n")


def run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import OcrMode, PdfPipelineOptions, RapidOcrOptions
    from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption

    model = str(Path(args.model).resolve()) if Path(args.model).is_dir() else args.model
    with closing(sqlite3.connect(args.db)) as db:
        with db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS model (id INTEGER PRIMARY KEY, name TEXT)"
            )
            db.execute("INSERT OR IGNORE INTO model VALUES (1, ?)", (model,))
            if db.execute("SELECT name FROM model WHERE id = 1").fetchone()[0] != model:
                parser.error(
                    "Model differs from the index. Use the original model or a new --db."
                )
            db.execute("""CREATE TABLE IF NOT EXISTS passages (
                source TEXT, item_ref TEXT, section TEXT, text TEXT, pages TEXT,
                regions TEXT NOT NULL, embedding BLOB, PRIMARY KEY (source, item_ref)
            )""")

        pdf = PdfPipelineOptions(
            artifacts_path=args.artifacts,
            do_ocr=not args.no_ocr,
            ocr_options=RapidOcrOptions(
                lang=["ch"],
                backend="torch",
                mode=OcrMode.FULL_PAGE if args.full_page_ocr else OcrMode.DEFAULT,
            ),
        )
        image = PdfPipelineOptions(
            artifacts_path=args.artifacts,
            ocr_options=RapidOcrOptions(
                lang=["ch"], backend="torch", mode=OcrMode.FULL_PAGE
            ),
        )
        converter = DocumentConverter(
            allowed_formats=[
                InputFormat.PDF,
                InputFormat.DOCX,
                InputFormat.IMAGE,
            ],
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf),
                InputFormat.IMAGE: ImageFormatOption(pipeline_options=image),
            },
        )
        if args.command == "ingest":
            add_materials(db, converter, Encoder(model), args.materials)
        else:
            search(db, converter, lambda: Encoder(model), args.document, args.top_k, args.min_score)


if __name__ == "__main__":
    main()
