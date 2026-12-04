"""Split original passages into sentences and assemble neighboring context."""

import re
from collections.abc import Iterator

from .parser import Passage

SENTENCE_BOUNDARY = re.compile(r"(?<=[。！？!?])(?=[^。！？!?])|(?<=\.)(?=\s|$)|(?=\n)")  # noqa: RUF001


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


def neighbor_context(sentences: list[dict], index: int) -> str:
    return "\n".join(item["sentence"] for item in sentences[max(0, index - 1) : index + 2])
