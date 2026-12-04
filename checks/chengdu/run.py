"""Run the Chengdu case against the installed Wensu command."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
import unicodedata
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("cases.json")
STAGES = ("parse", "split", "merge", "trace")
TEXT_STAGES = Path(__file__).with_name("text-stages.json")
MODES = ("single", "with_neighbors")


def normalize(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def missing(text, fields):
    normalized = normalize(text)
    return [field for field in fields if normalize(field) not in normalized]


def image_box(region, page, size):
    if region["page"] != page:
        return None
    width, height = size
    box = region["bbox"]
    left, top, right, bottom = (box[k] for k in ("l", "t", "r", "b"))
    if box["coord_origin"] == "BOTTOMLEFT":
        top, bottom = height - top, height - bottom
    elif box["coord_origin"] != "TOPLEFT":
        return None
    if 0 <= left < right <= width and 0 <= top < bottom <= height:
        return left, top, right, bottom
    return None


def iou(box, expected):
    left, top, right, bottom = box
    x1, y1, x2, y2 = expected
    intersection = max(0, min(right, x2) - max(left, x1)) * max(
        0, min(bottom, y2) - max(top, y1)
    )
    union = (right - left) * (bottom - top) + (x2 - x1) * (y2 - y1) - intersection
    return intersection / union


def candidate_rank(hits, target, top_k=5):
    return next(
        (
            hit for hit in hits
            if hit["rank"] <= top_k
            and hit["filename"] == target["file"]
            and target["page"] in hit["pages"]
            and not missing(hit["text"], target["identity"])
        ),
        None,
    )


def locate(item, target):
    candidates = []
    for region in item["regions"]:
        box = image_box(region, target["page"], target["size"])
        if box is not None:
            candidates.append((iou(box, target["box"]), box))
    overlap, box = max(candidates, default=(0, None))
    return {"iou": overlap, "box": box}


def run_cli(db, model, artifacts, args, *, output=None):
    command = [
        sys.executable, "-m", "wensu", "--db", str(db), "--model", model,
        "--artifacts", str(artifacts), *map(str, args),
    ]
    subprocess.run(command, cwd=ROOT, check=True, stdout=output)


def run_searches(case_dir, output, manifest, model, artifacts):
    db = output / "evidence.sqlite"
    material = sorted(name for name in manifest["inputs"] if name.startswith("evidence/"))
    run_cli(db, model, artifacts, ["ingest", *(case_dir / name for name in material)])
    documents = {}
    for name in ("court", "indictment"):
        filename = manifest["documents"][name]
        rows_path = output / f"{name}.jsonl"
        with rows_path.open("w", encoding="utf-8") as stream:
            flags = ["--full-page-ocr"] if filename.endswith(".pdf") else []
            run_cli(db, model, artifacts, [
                *flags, "search", case_dir / filename, "--top-k", manifest["top_k"],
            ], output=stream)
        documents[name] = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    with closing(sqlite3.connect(db)) as connection:
        count = connection.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
    return documents, count


def evaluate_trace(case, target, documents, manifest, case_dir):
    threshold = manifest["min_iou"]
    query_rows = [
        row for row in documents[case["document"]]
        if case["page"] in row["location"]["pages"] and not missing(row["sentence"], [case["locator"]])
    ]
    row = query_rows[0] if len(query_rows) == 1 else None
    checks = {"query_resolved": row is not None}
    context = case["kind"] == "context_only"
    retrieval = {}
    for mode in MODES:
        hit = candidate_rank(row[mode], target, manifest["top_k"]) if row else None
        location = locate(hit, target) if hit else None
        if location is not None:
            location["passed"] = (
                location["iou"] >= threshold
                and Path(hit["source"]).resolve() == (case_dir / "evidence" / target["file"]).resolve()
            )
        if not context:
            checks[mode] = hit is not None
        prefix = "context_highlight" if context else "highlight"
        checks[f"{prefix}_{mode}"] = location["passed"] if location else None
        retrieval[mode] = {"rank": hit["rank"] if hit else None, "highlight": location}
    if context:
        checks["pending_review"] = row is not None and row["review_status"] == "待复核"
    return {
        "id": case["id"], "title": case["title"], "kind": case["kind"],
        "sentence_number": row["sentence_no"] if row else None,
        "query_matches": len(query_rows), "checks": checks, "retrieval": retrieval,
        "target": target, "supports": case["supports"], "limits": case["limits"],
        "baseline_regressions": [
            key for key in ["query_resolved", *case["baseline"]]
            if key != "ocr" and checks[key] is not True
        ],
        "acceptance_failures": [key for key, passed in checks.items() if passed is not True],
    }



def assess_parse(case_dir, output, manifest, text_fixtures, artifacts):
    from wensu.documents.parser import create_converter, read_passages

    material = [name for name in manifest["inputs"] if name.startswith("evidence/")]
    sources = manifest["documents"] | {Path(name).name: name for name in material}
    converter = create_converter(artifacts, full_page_ocr=True)
    blocks = {
        name: list(read_passages(converter, case_dir / path))
        for name, path in sources.items()
    }
    raw = {
        name: [block.location() | {"text": block.text} for block in rows]
        for name, rows in blocks.items()
    }
    write_json(output / "parsed.json", raw)
    reports = []
    for case in manifest["cases"]:
        target = manifest["targets"][case["evidence"]]
        pages = [p.text for p in blocks[case["document"]] if case["page"] in p.pages]
        evidence = [
            p.text for p in blocks[target["file"]]
            if locate(p.location(), target)["iou"] >= manifest["min_iou"]
        ]
        query_missing = missing(" ".join(pages), case["query_ocr"])
        evidence_missing = missing(" ".join(evidence), target["ocr"])
        reports.append({
            "id": case["id"], "title": case["title"],
            "query_missing": query_missing, "evidence_missing": evidence_missing,
            "passed": not query_missing and not evidence_missing,
            "baseline_pass": "ocr" in case["baseline"],
        })
    for name, expected_pages, baseline in [("court", [1, 2, 3, 4, 5], True), ("long_image", [1], False)]:
        rows = blocks[name]
        pages = sorted({page for row in rows for page in row.pages})
        text = " ".join(row.text for row in rows)
        anchors = [case["locator"] for case in manifest["cases"] if case["document"] == "court"]
        absent = missing(text, anchors)
        reports.append({
            "id": name + "_coverage", "title": f"{name} 正文覆盖",
            "pages": pages, "blocks": len(rows), "missing_anchors": absent,
            "passed": pages == expected_pages and not absent, "baseline_pass": baseline,
        })
    order = text_fixtures["reading_order"]
    text = normalize(" ".join(block.text for block in blocks["court"] if order["page"] in block.pages))
    offsets = [text.find(normalize(anchor)) for anchor in order["anchors"]]
    reports.append({
        "id": "court_reading_order", "title": "法院说明第 3 页的事件阅读顺序",
        "anchors": order["anchors"], "offsets": offsets,
        "passed": all(0 <= a < b for a, b in zip(offsets, offsets[1:])),
        "baseline_pass": False,
    })
    return reports


def assess_split(fixtures):
    from wensu.documents.parser import Passage
    from wensu.documents.sentences import document_sentences

    reports = []
    for case in fixtures:
        blocks = [
            Passage(block["text"], [block["page"]], str(index), "", [])
            for index, block in enumerate(case["blocks"])
        ]
        actual = list(document_sentences(iter(blocks)))
        expected = case["sentences"]
        text_ok = [normalize(row["sentence"]) for row in actual] == [normalize(s) for s in expected]
        offsets_ok = all(
            blocks[int(location["item_ref"])].text[location["char_start"]:location["char_end"]]
            == row["sentence"] for row in actual for location in [row["location"]]
        )
        reports.append({
            "id": case["id"], "title": case["title"], "source": case["source"], "expected": expected,
            "actual": actual, "offsets_match": offsets_ok, "passed": text_ok and offsets_ok,
            "baseline_pass": case["baseline_pass"],
        })
    return reports


def assess_merge(fixture):
    from wensu.documents.sentences import neighbor_context

    sentences = fixture["sentences"]
    reports = []
    for case in fixture["cases"]:
        rows = [{"sentence": sentences[i]} for i in case.get("input", range(len(sentences)))]
        actual = neighbor_context(rows, case["index"])
        expected = "\n".join(sentences[i] for i in case["expected"])
        reports.append({
            "id": case["id"], "title": case["title"], "source": fixture["source"],
            "expected": expected, "actual": actual, "passed": actual == expected,
            "baseline_pass": True,
        })
    return reports


def write_json(path, result):
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", type=Path, default=ROOT / "data/cases/chengdu-xie-he-2024")
    parser.add_argument("--model", default=str(ROOT / "models/bge-small-zh-v1.5"))
    parser.add_argument("--artifacts", type=Path, default=ROOT / "models/docling")
    parser.add_argument("--output", type=Path, help="New directory for this run")
    parser.add_argument("--stage", choices=["all", *STAGES], default="all")
    parser.add_argument("--gate", choices=["baseline", "acceptance"], default="baseline")
    args = parser.parse_args()
    selected = STAGES if args.stage == "all" else (args.stage,)
    case_dir = args.case_dir.resolve()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    fixtures = json.loads(TEXT_STAGES.read_text(encoding="utf-8"))
    if "parse" in selected or "trace" in selected:
        for name, expected in manifest["inputs"].items():
            if name == manifest["documents"]["long_image"] and "parse" not in selected:
                continue
            path = case_dir / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                parser.error(f"Missing or changed fixture: {path}")
    output = args.output.resolve() if args.output else Path(tempfile.mkdtemp(prefix="wensu-chengdu-"))
    if args.output:
        output.mkdir(parents=True, exist_ok=False)
    model_path = Path(args.model)
    model = str(model_path.resolve()) if model_path.is_dir() else args.model
    artifacts = args.artifacts.resolve()
    stages = {}
    if "parse" in selected:
        stages["parse"] = assess_parse(case_dir, output, manifest, fixtures, artifacts)
    if "split" in selected:
        stages["split"] = assess_split(fixtures["split"])
    if "merge" in selected:
        stages["merge"] = assess_merge(fixtures["merge"])
    if "trace" in selected:
        documents, indexed = run_searches(case_dir, output, manifest, model, artifacts)
        stages["trace"] = [
            evaluate_trace(case, manifest["targets"][case["evidence"]], documents, manifest, case_dir)
            for case in manifest["cases"]
        ]

    failures = {"baseline": [], "acceptance": []}
    for name, reports in stages.items():
        if name == "trace":
            for row in reports:
                ranks = " / ".join(str(row["retrieval"][mode]["rank"] or "—") for mode in MODES)
                print(f"{name} {row['id']} {row['title']}  候选排名 {ranks}")
                for gate in failures:
                    key = "baseline_regressions" if gate == "baseline" else "acceptance_failures"
                    failures[gate].extend(f"{name}/{row['id']}/{check}" for check in row[key])
        else:
            for row in reports:
                print(f"{name} {row['id']} {row['title']}  {'达标' if row['passed'] else '未达标'}")
                if not row["passed"]:
                    failures["acceptance"].append(f"{name}/{row['id']}")
                    if row["baseline_pass"]:
                        failures["baseline"].append(f"{name}/{row['id']}")

    report = {
        "version": manifest["version"], "top_k": manifest["top_k"], "min_iou": manifest["min_iou"],
        "stages": stages, "failures": failures,
    }
    if "trace" in stages:
        report.update(model=model, indexed_passages=indexed)
    write_json(output / "report.json", report)
    print(f"报告 {output / 'report.json'}")
    print(f"基线退步 {len(failures['baseline'])} 项，验收未达标 {len(failures['acceptance'])} 项")
    return int(bool(failures[args.gate]))


if __name__ == "__main__":
    sys.exit(main())
