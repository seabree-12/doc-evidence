"""Rank and merge candidates for the supplied query sentences."""

import json
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from .embedding import Encoder
from .index import IndexedRow

QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："  # noqa: RUF001


def retrieve(
    rows: list[IndexedRow],
    queries_with_context: Iterable[dict],
    make_encoder: Callable[[], Encoder],
    top_k: int,
    min_score: float,
) -> Iterator[dict]:
    import numpy as np

    matrix = np.stack([np.frombuffer(row[6], dtype="<f4") for row in rows]) if rows else None

    encoder = make_encoder() if rows else None
    for entry in queries_with_context:
        sentence = entry["sentence"]
        neighbors = entry["context"]
        result = entry | {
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
        yield result
