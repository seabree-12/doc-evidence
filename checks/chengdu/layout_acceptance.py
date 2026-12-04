"""Check the original Chengdu long image and page 3 through Wensu's parser."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

from run import MANIFEST, ROOT, TEXT_STAGES, image_box, iou, normalize, write_json

if TYPE_CHECKING:
    from docling.document_converter import DocumentConverter
    from wensu.documents.parser import Passage


LONG_SIZE = (550, 4980)
PAGE_3_SIZE = (550, 1000)
COURT_BADGE = (230, 41, 322, 145)
BODY_MISCLASSIFIED_AS_PICTURE = (54, 299, 499, 4702)
PAGE_3_PARAGRAPH = (60, 372, 500, 696)
# Points are in the original JPG, with a top-left origin.
LONG_ANCHORS = {
    "残疾程度最高达到": [(360, 928)],
    "因家庭琐事发生争执": [(340, 2385)],
    "公安机关出具": [(347, 3307)],
    # The original repeats this date for the incident and the later legal analysis.
    "2023年4月25日凌晨": [(225, 2749), (287, 3436)],
    "损害其身体健康": [(233, 3566)],
}
LONG_POSITION_PROBES = {
    "开头": ("根据《中华人民共和国刑事诉讼法》", (275, 398)),
    "中段": ("与谢某梅因家庭经济琐事在车上发生争", (285, 2484)),
    "结尾": ("体现了对家庭暴力犯罪的依法严惩", (255, 4700)),
}
PAGE_3_LINES = [
    "2022年1月，因家庭琐事发生争执，被",
    "告人贺某阳殴打已怀孕的谢某梅，致其头",
    "面部软组织擦挫伤。2022年9月，贺某阳",
    "与谢某梅因家庭经济琐事在车上发生争",
    "吵，贺某阳用刀柄敲击谢某梅头部，致谢",
    "某梅额顶部皮肤裂伤。2022年10月，贺某",
    "阳冲进谢某梅暂住的朋友家中打骂谢某",
    "梅。2023年4月，贺某阳因不满谢某梅穿",
    "着打扮，在饭店内将热菜汤泼向谢某梅，",
    "致其身体多处被烫伤。",
]
PAGE_3_LINE_Y = [385, 418, 452, 484, 518, 550, 584, 616, 649, 683]


class RecordingConverter:
    """Keep the conversion that supplied the actual Wensu passages."""

    def __init__(self, converter: DocumentConverter):
        self.converter = converter
        self.result = None

    def convert(self, path):
        self.result = self.converter.convert(path)
        return self.result


def occurrences(rows: list[Passage], text: str, page: int, size: tuple[int, int]):
    texts = [normalize(row.text) for row in rows]
    offsets = []
    position = 0
    for normalized in texts:
        end = position + len(normalized)
        offsets.append((position, end))
        position = end
    pattern = re.escape(normalize(text))
    matches = []
    for match in re.finditer(pattern, "".join(texts)):
        members = [
            row for row, (start, end) in zip(rows, offsets, strict=True)
            if start < match.end() and end > match.start()
        ]
        boxes = [image_box(region, page, size) for row in members for region in row.regions]
        matches.append({
            "offset": match.start(),
            "items": [row.item_ref for row in members],
            "boxes": [box for box in boxes if box is not None],
            "page_correct": all(row.pages == [page] and row.regions for row in members)
            and all(box is not None for box in boxes),
        })
    return matches


def contains(box, x, y, margin=3):
    return box[0] - margin <= x <= box[2] + margin and box[1] - margin <= y <= box[3] + margin


def check_positions(rows, text, points):
    matches = occurrences(rows, text, 1, LONG_SIZE)
    passed = len(matches) == len(points) and all(
        match["page_correct"] and any(
            contains(box, *point) and box[3] - box[1] <= 500 for box in match["boxes"]
        )
        for match, point in zip(matches, points)
    )
    return {"text": text, "points": points, "matches": matches, "passed": passed}


def picture_boxes(document):
    from docling_core.types.doc import PictureItem

    for picture, _ in document.iterate_items():
        if isinstance(picture, PictureItem):
            for prov in picture.prov:
                region = {"page": prov.page_no, "bbox": prov.bbox.model_dump(mode="json")}
                box = image_box(region, 1, LONG_SIZE)
                if box is not None:
                    yield box


def assigned_ocr_lines(page):
    for element in page.assembled.elements:
        for cell in element.cluster.cells:
            if not cell.from_ocr:
                continue
            region = {
                "page": page.page_no,
                "bbox": cell.rect.to_bounding_box().model_dump(mode="json"),
            }
            yield {"text": cell.text, "region": region, "cluster": element.id}


def duplicate_ocr_lines(lines):
    duplicate_pairs = []
    by_text = {}
    for line in lines:
        text = normalize(line["text"])
        box = image_box(line["region"], 1, LONG_SIZE)
        if text and box is not None:
            by_text.setdefault(text, []).append(box)
    for text, boxes in by_text.items():
        for first, second in combinations(boxes, 2):
            if iou(first, second) >= 0.5:
                duplicate_pairs.append({"text": text, "boxes": [first, second]})
    return duplicate_pairs


def assess_long(rows, pictures, lines):
    anchors = {text: check_positions(rows, text, points) for text, points in LONG_ANCHORS.items()}
    positions = {
        name: check_positions(rows, text, [point])
        for name, (text, point) in LONG_POSITION_PROBES.items()
    }
    duplicates = duplicate_ocr_lines(lines)
    badge_iou = max((iou(box, COURT_BADGE) for box in pictures), default=0.0)
    false_picture_iou = max(
        (iou(box, BODY_MISCLASSIFIED_AS_PICTURE) for box in pictures), default=0.0
    )
    checks = {
        "five_body_anchors": all(anchor["passed"] for anchor in anchors.values()),
        "original_image_positions": all(probe["passed"] for probe in positions.values()),
        "assigned_ocr_lines_are_unique": bool(lines) and not duplicates,
        "court_badge_remains_a_picture": badge_iou >= 0.5,
        "body_is_not_a_picture": false_picture_iou < 0.5,
    }
    return {
        "checks": checks, "anchors": anchors, "positions": positions,
        "picture_boxes": pictures, "badge_iou": badge_iou, "false_picture_iou": false_picture_iou,
        "duplicate_ocr_lines": duplicates, "assigned_ocr_line_count": len(lines),
    }


def assess_page_3(rows, anchors):
    rows = [row for row in rows if 3 in row.pages]
    anchor_matches = {text: occurrences(rows, text, 3, PAGE_3_SIZE) for text in anchors}
    anchor_offsets = [
        match[0]["offset"] if len(match) == 1 else -1 for match in anchor_matches.values()
    ]
    lines = []
    for text, y in zip(PAGE_3_LINES, PAGE_3_LINE_Y, strict=True):
        matches = occurrences(rows, text, 3, PAGE_3_SIZE)
        position_correct = len(matches) == 1 and matches[0]["page_correct"] and any(
            contains(box, 265, y) and box[1] >= 350 and box[3] <= 715
            for box in matches[0]["boxes"]
        )
        lines.append({"text": text, "original_y": y, "matches": matches,
                      "position_correct": position_correct})
    paragraph = occurrences(rows, "".join(PAGE_3_LINES), 3, PAGE_3_SIZE)
    paragraph_iou = 0.0
    if len(paragraph) == 1 and paragraph[0]["boxes"]:
        left, top, right, bottom = zip(*paragraph[0]["boxes"], strict=True)
        paragraph_iou = iou((min(left), min(top), max(right), max(bottom)), PAGE_3_PARAGRAPH)
    checks = {
        "five_anchors_in_reading_order": all(
            0 <= first < second for first, second in zip(anchor_offsets, anchor_offsets[1:])
        ),
        "ten_lines_complete_unique_and_contiguous": len(paragraph) == 1
        and all(len(line["matches"]) == 1 for line in lines),
        "ten_lines_on_page_3_at_original_positions": all(
            line["position_correct"] for line in lines
        ) and paragraph_iou >= 0.5,
    }
    return {
        "checks": checks, "anchors": anchor_matches, "anchor_offsets": anchor_offsets,
        "ten_lines": lines, "paragraph": paragraph, "paragraph_iou": paragraph_iou,
    }


def main():
    from wensu.documents.parser import create_converter, read_passages

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, default=ROOT / "data/cases/chengdu-xie-he-2024")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "models/docling")
    parser.add_argument("--output", type=Path, help="New directory for this run")
    parser.add_argument("--control", action="store_true", help="Run with the layout repair off")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    page_3 = json.loads(TEXT_STAGES.read_text(encoding="utf-8"))["reading_order"]
    paths = {name: args.case_dir.resolve() / manifest["documents"][name]
             for name in ("long_image", "court")}
    hashes = {}
    for name, path in paths.items():
        relative = manifest["documents"][name]
        if not path.is_file():
            parser.error(f"Missing fixture: {path}")
        hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes[relative] != manifest["inputs"][relative]:
            parser.error(f"Changed fixture: {path}")

    output = args.output.resolve() if args.output else Path(
        tempfile.mkdtemp(prefix="wensu-chengdu-layout-")
    )
    if args.output:
        output.mkdir(parents=True, exist_ok=False)

    options = {"repair_layout": False} if args.control else {}
    recorder = RecordingConverter(create_converter(
        args.artifacts.resolve(), full_page_ocr=True, **options
    ))
    long_rows = list(read_passages(recorder, paths["long_image"]))
    result = recorder.result
    pictures = list(picture_boxes(result.document))
    lines = list(assigned_ocr_lines(result.pages[0]))
    long_report = assess_long(long_rows, pictures, lines)
    court_rows = list(read_passages(recorder, paths["court"]))
    page_3_report = assess_page_3(court_rows, page_3["anchors"])
    results = {"long_image": long_report, "court_page_3": page_3_report}
    failures = [f"{sample}/{name}" for sample, report in results.items()
                for name, passed in report["checks"].items() if not passed]
    write_json(output / "observations.json", {
        "long_image": [row.location() | {"text": row.text} for row in long_rows],
        "long_image_assigned_ocr_lines": lines,
        "court_page_3": [row.location() | {"text": row.text} for row in court_rows if 3 in row.pages],
    })
    write_json(output / "report.json", {
        "repair_layout": not args.control, "inputs": hashes, "samples": results, "failures": failures,
    })
    for sample, report in results.items():
        for name, passed in report["checks"].items():
            print(f"{sample}/{name} {'达标' if passed else '未达标'}")
    print(f"报告 {output / 'report.json'}")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
