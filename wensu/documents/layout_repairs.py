"""Wensu adjustments between Docling OCR and layout cell assignment."""

from collections.abc import Iterable, Sequence
from importlib.metadata import version
from itertools import pairwise
from statistics import median
from threading import Lock

from docling.datamodel.base_models import Cluster, InputFormat, LayoutPrediction, Page
from docling.datamodel.document import ConversionResult
from docling.datamodel.pipeline_options import (
    LayoutPostprocessorOptions,
    RapidOcrOptions,
    ThreadedPdfPipelineOptions,
)
from docling.models.stages.layout.layout_postprocessing_model import LayoutPostprocessingModel
from docling.models.stages.ocr.rapid_ocr_model import RapidOcrModel
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline
from docling_core.types.doc import BoundingBox, CoordOrigin, DocItemLabel


LONG_IMAGE_OCR_CAP = 8000
REVIEWED_DOCLING_VERSION = "2.156.0"
MAX_IMAGE_PAGE_AREA = 3_000_000
MAX_OCR_RENDER_PIXELS = 27_000_000
MAX_BODY_LINES_PER_BLOCK = 18
OcrLine = tuple[BoundingBox, str]


def _is_long_image(width: float, height: float) -> bool:
    return (
        0 < width
        and 3000 <= height <= 6000
        and height >= 5 * width
        and width * height <= MAX_IMAGE_PAGE_AREA
    )


def remove_duplicate_text(clusters: list[Cluster], lines: list[OcrLine]) -> list[Cluster]:
    text_clusters = [c for c in clusters if c.label == DocItemLabel.TEXT]
    retained: list[Cluster] = []
    dropped: set[int] = set()
    footprints: dict[int, frozenset[int]] = {}

    def footprint(cluster: Cluster) -> frozenset[int]:
        if cluster.id not in footprints:
            footprints[cluster.id] = frozenset(
                index
                for index, (box, _) in enumerate(lines)
                if box.intersection_over_self(cluster.bbox) >= 0.8
            )
        return footprints[cluster.id]

    for cluster in sorted(text_clusters, key=lambda item: -item.confidence):
        for kept in retained:
            if cluster.bbox.intersection_over_union(kept.bbox) < 0.98:
                continue
            supported_lines = footprint(cluster)
            if len(supported_lines) >= 2 and supported_lines == footprint(kept):
                dropped.add(cluster.id)
                break
        else:
            retained.append(cluster)
    return [cluster for cluster in clusters if cluster.id not in dropped]


def _body_lines(
    picture: Cluster, lines: list[OcrLine], page_width: float
) -> list[OcrLine]:
    region = picture.bbox
    candidates = sorted(
        (
            (box, line)
            for box, line in lines
            if box.width >= 2 * box.height
            and box.l >= region.l - box.height
            and box.r <= region.r + box.height
            and region.t <= (box.t + box.b) / 2 <= region.b + box.height
        ),
        key=lambda item: item[0].t,
    )
    if len(candidates) < 24:
        return []
    heights = [box.height for box, _ in candidates]
    line_height = median(heights)
    wide_lines = [
        box for box, line in candidates if box.width >= 0.55 * page_width and len(line) >= 12
    ]
    if len(wide_lines) < 0.65 * len(candidates):
        return []

    left = median(box.l for box in wide_lines)
    right = median(box.r for box in wide_lines)
    aligned = [
        box for box in wide_lines
        if abs(box.l - left) <= line_height and abs(box.r - right) <= 2 * line_height
    ]
    if len(aligned) < 0.8 * len(wide_lines):
        return []
    if aligned[-1].b - aligned[0].t < 0.8 * region.height:
        return []
    if any(after.t - before.b > 5 * line_height for (before, _), (after, _) in pairwise(candidates)):
        return []
    return candidates


def _body_blocks(lines: list[OcrLine]) -> Iterable[list[OcrLine]]:
    line_height = median(box.height for box, _ in lines)
    left = median(box.l for box, _ in lines)
    block: list[OcrLine] = []
    for box, text in lines:
        if block:
            prev_box, prev_text = block[-1]
            new_paragraph = box.l - left >= 1.2 * line_height and (
                prev_text.endswith(("。", "！", "？", ".", "!", "?"))
                or prev_box.width < 0.65 * box.width
            )
            if (
                new_paragraph
                or box.t - prev_box.b > 2.5 * line_height
                or len(block) >= MAX_BODY_LINES_PER_BLOCK
            ):
                yield block
                block = []
        block.append((box, text))
    if block:
        yield block


def recover_raster_body(
    clusters: list[Cluster], lines: list[OcrLine], width: float, height: float
) -> list[Cluster]:
    if not _is_long_image(width, height):
        return clusters
    next_id = max((cluster.id for cluster in clusters), default=-1) + 1
    for cluster in clusters:
        if (
            cluster.label != DocItemLabel.PICTURE
            or cluster.bbox.height < 0.75 * height
            or cluster.bbox.area() < 0.6 * width * height
        ):
            continue
        candidates = _body_lines(cluster, lines, width)
        if not candidates:
            continue

        remaining = [item for item in clusters if item.id != cluster.id]
        if any(
            item.label != DocItemLabel.TEXT
            and any(box.intersection_over_self(item.bbox) >= 0.5 for box, _ in candidates)
            for item in remaining
        ):
            continue

        for offset, block in enumerate(_body_blocks(candidates)):
            boxes = [box for box, _ in block]
            remaining.append(
                Cluster(
                    id=next_id + offset,
                    label=DocItemLabel.TEXT,
                    confidence=cluster.confidence,
                    bbox=BoundingBox(
                        l=min(box.l for box in boxes),
                        t=min(box.t for box in boxes),
                        r=max(box.r for box in boxes),
                        b=max(box.b for box in boxes),
                        coord_origin=CoordOrigin.TOPLEFT,
                    ),
                )
            )
        return remaining
    return clusters


class WensuLayoutPostprocessingModel(LayoutPostprocessingModel):
    def postprocess_layout(
        self, conv_res: ConversionResult, pages: Sequence[Page]
    ) -> Sequence[LayoutPrediction]:
        if self.options.run_postprocessor and not self.options.skip_cell_assignment:
            for page in pages:
                layout = page.predictions.layout
                if layout is None or page.size is None:
                    continue

                width, height = page.size.width, page.size.height
                lines = []
                for cell in page.cells:
                    if cell.from_ocr and cell.text.strip():
                        box = cell.to_bounding_box().to_top_left_origin(height)
                        if box.area() > 0:
                            lines.append((box, cell.text.strip()))
                if not lines:
                    continue

                layout.clusters = remove_duplicate_text(layout.clusters, lines)
                if conv_res.input.format == InputFormat.IMAGE and conv_res.input.page_count == 1:
                    layout.clusters = recover_raster_body(layout.clusters, lines, width, height)
        return super().postprocess_layout(conv_res, pages)


class LongImageOcr:
    """Route bounded tall rasters to a separately configured RapidOCR instance."""

    def __init__(self, standard: RapidOcrModel, pipeline: StandardPdfPipeline) -> None:
        self.standard = standard
        self.artifacts_path = pipeline.artifacts_path
        self.accelerator_options = pipeline.pipeline_options.accelerator_options
        self._model: RapidOcrModel | None = None
        self._lock = Lock()

    def _process_long_page(self, conv_res: ConversionResult, page: Page) -> tuple[Page, ...]:
        with self._lock:
            if self._model is None:
                params = dict(self.standard.options.rapidocr_params or {})
                params["Global.max_side_len"] = LONG_IMAGE_OCR_CAP
                options = self.standard.options.model_copy(update={"rapidocr_params": params})
                self._model = RapidOcrModel(
                    enabled=True,
                    artifacts_path=self.artifacts_path,
                    options=options,
                    accelerator_options=self.accelerator_options,
                )
            return tuple(self._model(conv_res, (page,)))

    def __call__(
        self, conv_res: ConversionResult, page_batch: Iterable[Page]
    ) -> Iterable[Page]:
        if conv_res.input.format != InputFormat.IMAGE or conv_res.input.page_count != 1:
            yield from self.standard(conv_res, page_batch)
            return

        for page in page_batch:
            if page.size is not None:
                width, height = page.size.width, page.size.height
                if (
                    _is_long_image(width, height)
                    and width * height * self.standard.scale ** 2 <= MAX_OCR_RENDER_PIXELS
                ):
                    yield from self._process_long_page(conv_res, page)
                    continue
            yield from self.standard(conv_res, (page,))


class WensuPdfPipeline(StandardPdfPipeline):
    def __init__(self, pipeline_options: ThreadedPdfPipelineOptions) -> None:
        installed = version("docling-slim")
        rollback = "Use create_converter(..., repair_layout=False) for stock Docling."
        if installed != REVIEWED_DOCLING_VERSION:
            raise RuntimeError(
                f"Wensu layout repairs require Docling {REVIEWED_DOCLING_VERSION}. "
                f"Found {installed}. {rollback}"
            )
        super().__init__(pipeline_options)
        stage = getattr(self, "layout_postprocessing_model", None)
        if not isinstance(stage, LayoutPostprocessingModel) or not isinstance(
            stage.options, LayoutPostprocessorOptions
        ):
            raise RuntimeError(f"Wensu could not install the Docling layout repair stage. {rollback}")
        self.layout_postprocessing_model = WensuLayoutPostprocessingModel(options=stage.options)
        if (
            pipeline_options.do_ocr
            and isinstance(pipeline_options.ocr_options, RapidOcrOptions)
            and isinstance(self.ocr_model, RapidOcrModel)
        ):
            self.ocr_model = LongImageOcr(self.ocr_model, self)
