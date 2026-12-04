"""Persist and load evidence passages using the existing SQLite format."""

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path

PassageToIndex = tuple[str, str, str, list[int], list[dict], bytes]
IndexedRow = tuple[str, str, str, str, str, str, bytes]


class ModelMismatchError(ValueError):
    """The requested model does not match the model recorded in the index."""


@contextmanager
def open_index(path: Path, model: str) -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(path)) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS model (id INTEGER PRIMARY KEY, name TEXT)")
            db.execute("INSERT OR IGNORE INTO model VALUES (1, ?)", (model,))
            if db.execute("SELECT name FROM model WHERE id = 1").fetchone()[0] != model:
                raise ModelMismatchError(
                    "Model differs from the index. Use the original model or a new --db."
                )
            db.execute("""CREATE TABLE IF NOT EXISTS passages (
                source TEXT, item_ref TEXT, section TEXT, text TEXT, pages TEXT,
                regions TEXT NOT NULL, embedding BLOB, PRIMARY KEY (source, item_ref)
            )""")
        yield db


def replace_passages(
    db: sqlite3.Connection, source: str, passages: Iterable[PassageToIndex]
) -> None:
    with db:
        db.execute("DELETE FROM passages WHERE source = ?", (source,))
        db.executemany(
            "INSERT INTO passages VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                (source, item_ref, section, text, json.dumps(pages), json.dumps(regions), embedding)
                for item_ref, section, text, pages, regions, embedding in passages
            ),
        )


def load_passages(db: sqlite3.Connection) -> list[IndexedRow]:
    return db.execute(
        "SELECT source, item_ref, section, text, pages, regions, embedding "
        "FROM passages ORDER BY source, item_ref"
    ).fetchall()
