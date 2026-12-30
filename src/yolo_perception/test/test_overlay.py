import unittest

import numpy as np

from yolo_perception.overlay import OverlayBox, draw_overlay, select_overlay_boxes


class OverlayTests(unittest.TestCase):
    def test_overlapping_colors_keep_best_and_separate_light(self):
        red = OverlayBox((0, 0, 30, 10), "traffic_light_red", .80, None)
        green = OverlayBox((0, 0, 30, 10), "traffic_light_green", .95, 1.2)
        yellow = OverlayBox((30, 0, 60, 10), "traffic_light_yellow", .70, None)
        car = OverlayBox(green.bounds, "car", .75, None)
        boxes = [red, green, yellow, car]
        self.assertEqual(select_overlay_boxes(boxes), [green, car, yellow])
        self.assertEqual(len(boxes), 4)
        self.assertEqual(green.label, "GREEN 0.95 | 1.2 m")
        self.assertEqual(yellow.label, "YELLOW 0.70")

    def test_iou_at_cutoff(self):
        red = OverlayBox((0, 0, 20, 10), "traffic_light_red", .95, None)
        green = OverlayBox((0, 0, 10, 10), "traffic_light_green", .80, None)
        self.assertEqual(select_overlay_boxes([green, red]), [red])

    def test_draw_near_top_right_does_not_mutate_source(self):
        image = np.zeros((80, 120, 3), dtype=np.uint8)
        signal = OverlayBox((100, 0, 119, 10), "traffic_light_green", .95, None)
        annotated = draw_overlay(image, [signal])
        self.assertEqual(annotated.shape, image.shape)
        self.assertTrue(annotated.any())
        self.assertFalse(image.any())
