"""Convert source files into passages with original locations."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from docling.document_converter import DocumentConverter


@dataclass(frozen=True)
class Passage:
    text: str
    pages: list[int]
    item_ref: str
    section: str
    regions: list[dict]
    header: str = ""

    def contextual_text(self) -> str:
        context = [value for value in (self.section, self.header) if value and value != self.text]
        return "\n".join([*context, self.text])

    def location(self) -> dict:
        return {"pages": self.pages, "item_ref": self.item_ref, "regions": self.regions}


def create_converter(
    artifacts: Path | None,
    *,
    no_ocr: bool = False,
    full_page_ocr: bool = False,
    repair_layout: bool = True,
) -> DocumentConverter:
    if no_ocr and full_page_ocr:
        raise ValueError("no_ocr and full_page_ocr are mutually exclusive")

    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import OcrMode, PdfPipelineOptions, RapidOcrOptions
    from docling.document_converter import DocumentConverter, ImageFormatOption, PdfFormatOption

    pdf = PdfPipelineOptions(
        artifacts_path=artifacts,
        do_ocr=not no_ocr,
        ocr_options=RapidOcrOptions(
            lang=["ch"],
            backend="torch",
            mode=OcrMode.FULL_PAGE if full_page_ocr else OcrMode.DEFAULT,
        ),
    )
    image = PdfPipelineOptions(
        artifacts_path=artifacts,
        ocr_options=RapidOcrOptions(
            lang=["ch"], backend="torch", mode=OcrMode.FULL_PAGE
        ),
    )
    pdf_format = PdfFormatOption(pipeline_options=pdf)
    image_format = ImageFormatOption(pipeline_options=image)
    if repair_layout:
        from .layout_repairs import WensuPdfPipeline

        pdf_format = PdfFormatOption(pipeline_cls=WensuPdfPipeline, pipeline_options=pdf)
        image_format = ImageFormatOption(pipeline_cls=WensuPdfPipeline, pipeline_options=image)
    return DocumentConverter(
        allowed_formats=[
            InputFormat.PDF,
            InputFormat.DOCX,
            InputFormat.IMAGE,
        ],
        format_options={
            InputFormat.PDF: pdf_format,
            InputFormat.IMAGE: image_format,
        },
    )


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
