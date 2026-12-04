"""Public indexing and search operations shared by Python callers and the CLI."""

from collections.abc import Iterable, Iterator
from pathlib import Path

from .documents.parser import create_converter, read_passages
from .documents.sentences import document_sentences, neighbor_context
from .evidence.embedding import DEFAULT_MODEL, Encoder
from .evidence.index import ModelMismatchError as ModelMismatchError
from .evidence.index import load_passages, open_index, replace_passages
from .evidence.retrieval import retrieve


class SearchOptionsError(ValueError):
    """A query option is invalid before opening the index."""


def ingest(
    materials: Iterable[str | Path],
    *,
    db: str | Path,
    model: str | Path = DEFAULT_MODEL,
    artifacts: str | Path | None = None,
    no_ocr: bool = False,
    full_page_ocr: bool = False,
) -> None:
    """Index files, replacing existing passages from each successfully read file."""
    for _ in _iter_ingest(
        materials, db=db, model=model, artifacts=artifacts,
        no_ocr=no_ocr, full_page_ocr=full_page_ocr,
    ):
        pass


def search(
    document: str | Path,
    *,
    db: str | Path,
    model: str | Path = DEFAULT_MODEL,
    artifacts: str | Path | None = None,
    no_ocr: bool = False,
    full_page_ocr: bool = False,
    top_k: int = 5,
    min_score: float = 0.0,
) -> list[dict]:
    """Return one result per query sentence, including candidates and their source locations."""
    return list(_iter_search(
        document, db=db, model=model, artifacts=artifacts, no_ocr=no_ocr,
        full_page_ocr=full_page_ocr, top_k=top_k, min_score=min_score,
    ))


def _iter_ingest(
    materials: Iterable[str | Path],
    *,
    db: str | Path,
    model: str | Path,
    artifacts: str | Path | None,
    no_ocr: bool,
    full_page_ocr: bool,
) -> Iterator[tuple[str, int]]:
    paths = [Path(material) for material in materials]
    if not paths:
        raise ValueError("At least one evidence file is required.")

    model = _model_id(model)
    with open_index(Path(db), model) as connection:
        converter = create_converter(
            Path(artifacts) if artifacts is not None else None,
            no_ocr=no_ocr, full_page_ocr=full_page_ocr,
        )
        encoder = Encoder(model)
        for path in paths:
            source = str(path.resolve())
            passages = list(read_passages(converter, path))
            if not passages:
                raise ValueError(f"No searchable text in {source}. Check the OCR setting.")
            vectors = encoder.encode([entry.contextual_text() for entry in passages])
            replace_passages(connection, source, (
                (entry.item_ref, entry.section, entry.text, entry.pages, entry.regions, vector.tobytes())
                for entry, vector in zip(passages, vectors, strict=True)
            ))
            yield source, len(passages)


def _iter_search(
    document: str | Path,
    *,
    db: str | Path,
    model: str | Path,
    artifacts: str | Path | None,
    no_ocr: bool,
    full_page_ocr: bool,
    top_k: int,
    min_score: float,
) -> Iterator[dict]:
    db = Path(db)
    if top_k < 1 or not db.is_file():
        raise SearchOptionsError("search requires an existing database and a positive --top-k")
    if not -1 <= min_score <= 1:
        raise SearchOptionsError("--min-score must be between -1 and 1")

    path = Path(document)
    model = _model_id(model)
    with open_index(db, model) as connection:
        converter = create_converter(
            Path(artifacts) if artifacts is not None else None,
            no_ocr=no_ocr, full_page_ocr=full_page_ocr,
        )
        rows = load_passages(connection)
        sentences = list(document_sentences(read_passages(converter, path)))
        if not sentences:
            raise ValueError(f"No searchable sentences in {path}. Check the OCR setting.")
        source = str(path.resolve())
        queries = (
            entry | {
                "document": source,
                "sentence_no": index + 1,
                "context": neighbor_context(sentences, index),
            }
            for index, entry in enumerate(sentences)
        )
        yield from retrieve(rows, queries, lambda: Encoder(model), top_k, min_score)


def _model_id(model: str | Path) -> str:
    path = Path(model)
    return str(path.resolve()) if path.is_dir() else str(model)
