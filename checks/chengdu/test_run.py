import unittest

from run import candidate_rank, image_box, iou
from wensu.documents.sentences import neighbor_context


class RegressionScoringTest(unittest.TestCase):
    def test_context_keeps_only_existing_neighbors_in_order(self):
        rows = [{"sentence": text} for text in ("甲。", "乙。", "丙。", "丁。")]
        self.assertEqual(neighbor_context(rows, 1), "甲。\n乙。\n丙。")
        self.assertEqual(neighbor_context(rows, 0), "甲。\n乙。")
        self.assertEqual(neighbor_context(rows, 3), "丙。\n丁。")

    def test_bottom_left_coordinates_become_top_left_pixels(self):
        region = {"page": 1, "bbox": {
            "l": 20, "t": 75, "r": 80, "b": 55, "coord_origin": "BOTTOMLEFT",
        }}
        self.assertEqual(image_box(region, 1, [100, 100]), (20, 25, 80, 45))
        self.assertIsNone(image_box(region, 2, [100, 100]))
        self.assertIsNone(image_box(region, 1, [60, 100]))

    def test_broad_hit_does_not_pass_location(self):
        self.assertLess(iou((0, 0, 100, 100), (20, 25, 80, 45)), 0.5)
        self.assertEqual(iou((20, 25, 80, 45), (20, 25, 80, 45)), 1)

    def test_top_five_requires_the_right_evidence_passage(self):
        target = {"file": "warning.jpg", "page": 1, "identity": ["派出所民警调解"]}
        hits = [
            {"filename": "warning.jpg", "pages": [1], "text": "行政告诫", "rank": 1},
            {"filename": "other.jpg", "pages": [1], "text": "派出所民警调解", "rank": 2},
            {"filename": "warning.jpg", "pages": [1], "text": "派出所民警调 解", "rank": 5},
        ]
        self.assertEqual(candidate_rank(hits, target)["rank"], 5)
        hits[-1]["rank"] = 6
        self.assertIsNone(candidate_rank(hits, target))


if __name__ == "__main__":
    unittest.main()
