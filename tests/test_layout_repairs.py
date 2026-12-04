import unittest

from docling.datamodel.base_models import Cluster
from docling_core.types.doc import BoundingBox, CoordOrigin, DocItemLabel

from wensu.documents.layout_repairs import _is_long_image, recover_raster_body, remove_duplicate_text


def cluster(identifier, label, coordinates, confidence):
    return Cluster(
        id=identifier,
        label=label,
        bbox=BoundingBox.from_tuple(coordinates, origin=CoordOrigin.TOPLEFT),
        confidence=confidence,
    )


def body_lines():
    return [
        (BoundingBox(l=60, t=y, r=485, b=y + 22), "作为单列正文连续排列的可见文本行")
        for y in range(350, 4650, 35)
    ]


class DuplicateTextTest(unittest.TestCase):
    def test_keeps_the_higher_confidence_box_when_ocr_support_matches(self):
        weak = cluster(0, DocItemLabel.TEXT, (50, 340, 500, 500), 0.62)
        strong = cluster(1, DocItemLabel.TEXT, (51, 340, 500, 500), 0.96)
        heading = cluster(2, DocItemLabel.SECTION_HEADER, (50, 340, 500, 500), 0.8)
        self.assertEqual(
            remove_duplicate_text([weak, strong, heading], body_lines()),
            [strong, heading],
        )

    def test_keeps_nearly_identical_boxes_when_ocr_support_differs(self):
        weak = cluster(0, DocItemLabel.TEXT, (50, 340, 500, 700), 0.62)
        strong = cluster(1, DocItemLabel.TEXT, (50, 340, 500, 706), 0.96)
        lines = body_lines() + [(BoundingBox(l=60, t=698, r=485, b=706), "单独一行")]
        self.assertGreater(weak.bbox.intersection_over_union(strong.bbox), 0.98)
        self.assertEqual(remove_duplicate_text([weak, strong], lines), [weak, strong])
        self.assertEqual(remove_duplicate_text([weak, strong], []), [weak, strong])


class RasterBodyTest(unittest.TestCase):
    def setUp(self):
        self.body = cluster(0, DocItemLabel.PICTURE, (50, 290, 500, 4700), 0.52)
        self.emblem = cluster(1, DocItemLabel.PICTURE, (230, 42, 320, 144), 0.75)

    def test_limits_recovered_blocks_to_readable_source_regions(self):
        lines = body_lines()
        recovered = recover_raster_body([self.body, self.emblem], lines, 550, 4980)
        self.assertIn(self.emblem, recovered)
        self.assertNotIn(self.body, recovered)
        text = [item for item in recovered if item.label == DocItemLabel.TEXT]
        self.assertGreater(len(text), 1)
        self.assertEqual(text[0].bbox.t, lines[0][0].t)
        self.assertEqual(text[-1].bbox.b, lines[-1][0].b)
        self.assertTrue(all(item.bbox.height < 800 for item in text))

    def test_keeps_picture_with_text_above_and_below_it(self):
        lines = body_lines()
        split = [*lines[:22], *lines[-22:]]
        source = [self.body, self.emblem]
        self.assertEqual(recover_raster_body(source, split, 550, 4980), source)

    def test_excludes_ordinary_and_oversized_rasters(self):
        self.assertTrue(_is_long_image(550, 4980))
        for width, height in ((720, 1584), (1200, 4900), (620, 5000), (550, 7000)):
            with self.subTest(width=width, height=height):
                self.assertFalse(_is_long_image(width, height))


if __name__ == "__main__":
    unittest.main()
