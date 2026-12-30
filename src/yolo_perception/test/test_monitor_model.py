import math
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from yolo_perception.monitor_model import (
    FREE_COLOR_RGB,
    OCCUPIED_COLOR_RGB,
    UNKNOWN_COLOR_RGB,
    RollingRateTracker,
    canvas_to_world,
    compute_world_bounds,
    laser_scan_to_points,
    load_nav2_yaml_map,
    occupancy_grid_to_map_image,
    parse_semantic_payload,
    quat_to_yaw,
    world_to_canvas,
)


class MonitorModelTests(unittest.TestCase):
    def test_occupancy_grid_conversion_and_flip(self):
        # 2x2 grid (bottom-left origin):
        # row 0 (bottom): [-1, 0]
        # row 1 (top):    [100, 25]
        data = [-1, 0, 100, 25]
        img = occupancy_grid_to_map_image(
            width=2,
            height=2,
            resolution=0.05,
            origin_x=-1.0,
            origin_y=-2.0,
            data=data,
            source_label="/map",
        )
        self.assertEqual(img.rgb.shape, (2, 2, 3))
        self.assertAlmostEqual(img.max_x, -0.9, places=4)
        self.assertAlmostEqual(img.max_y, -1.9, places=4)
        # After vertical flip, top row (row 0) is occupied & mid-gray; bottom row (row 1) is unknown & free
        self.assertEqual(tuple(img.rgb[0, 0]), OCCUPIED_COLOR_RGB)
        self.assertEqual(tuple(img.rgb[1, 0]), UNKNOWN_COLOR_RGB)
        self.assertEqual(tuple(img.rgb[1, 1]), FREE_COLOR_RGB)
        self.assertTrue(OCCUPIED_COLOR_RGB[0] < int(img.rgb[0, 1, 0]) < FREE_COLOR_RGB[0])

    def test_load_nav2_yaml_map_negate_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            pgm_path = Path(tmp) / "test.pgm"
            # Top-left pixel dark (0 -> occupied when negate=0), top-right white (255 -> free)
            gray = np.array([[0, 255], [128, 255]], dtype=np.uint8)
            cv2.imwrite(str(pgm_path), gray)

            yaml0 = Path(tmp) / "map0.yaml"
            yaml0.write_text(
                "image: test.pgm\nresolution: 0.1\norigin: [1.0, 2.0, 0.0]\n"
                "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n",
                encoding="utf-8",
            )
            m0 = load_nav2_yaml_map(yaml0)
            self.assertEqual(tuple(m0.rgb[0, 0]), OCCUPIED_COLOR_RGB)
            self.assertEqual(tuple(m0.rgb[0, 1]), FREE_COLOR_RGB)
            self.assertEqual(m0.source_label, "yaml:map0.yaml")

            yaml1 = Path(tmp) / "map1.yaml"
            yaml1.write_text(
                "image: test.pgm\nresolution: 0.1\norigin: [1.0, 2.0, 0.0]\n"
                "negate: 1\noccupied_thresh: 0.65\nfree_thresh: 0.25\n",
                encoding="utf-8",
            )
            m1 = load_nav2_yaml_map(yaml1)
            self.assertEqual(tuple(m1.rgb[0, 0]), FREE_COLOR_RGB)
            self.assertEqual(tuple(m1.rgb[0, 1]), OCCUPIED_COLOR_RGB)

            # Nav2 default mode: trinary keeps unknown pixels (gray=205) as UNKNOWN_COLOR_RGB
            pgm_tri = Path(tmp) / "tri.pgm"
            cv2.imwrite(str(pgm_tri), np.array([[0, 205], [254, 205]], dtype=np.uint8))
            yaml_tri = Path(tmp) / "tri.yaml"
            yaml_tri.write_text(
                "image: tri.pgm\nmode: trinary\nresolution: 0.05\norigin: [0.0, 0.0, 0.0]\n"
                "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n",
                encoding="utf-8",
            )
            mt = load_nav2_yaml_map(yaml_tri)
            self.assertEqual(tuple(mt.rgb[0, 0]), OCCUPIED_COLOR_RGB)
            self.assertEqual(tuple(mt.rgb[0, 1]), UNKNOWN_COLOR_RGB)
            self.assertEqual(tuple(mt.rgb[1, 0]), FREE_COLOR_RGB)
            self.assertEqual(tuple(mt.rgb[1, 1]), UNKNOWN_COLOR_RGB)

    def test_world_bounds_and_canvas_roundtrip(self):
        state = {
            "robot_pose_map": {"x": 0.0, "y": 0.0},
            "confirmed_objects": [
                {"object_id": "traffic_light_001", "label": "traffic_light", "position_m": {"x": 5.0, "y": 2.0}}
            ],
            "traffic_light_zones": [],
            "dynamic_objects": [],
        }
        bounds = compute_world_bounds(None, state, enter_radius_m=2.0, exit_radius_m=2.4, padding_m=1.0)
        self.assertLessEqual(bounds[0], -1.0)
        self.assertGreaterEqual(bounds[1], 8.4)
        self.assertGreaterEqual(bounds[3], 5.4)

        for wx, wy in [(0.0, 0.0), (5.0, 2.0), (-2.3, 4.7)]:
            px, py = world_to_canvas(wx, wy, bounds, 800, 600)
            rx, ry = canvas_to_world(px, py, bounds, 800, 600)
            self.assertAlmostEqual(rx, wx, places=6)
            self.assertAlmostEqual(ry, wy, places=6)

        # Uniform aspect-ratio scale check
        p0 = world_to_canvas(0.0, 0.0, bounds, 800, 600)
        px1 = world_to_canvas(1.0, 0.0, bounds, 800, 600)
        py1 = world_to_canvas(0.0, 1.0, bounds, 800, 600)
        self.assertAlmostEqual(abs(px1[0] - p0[0]), abs(py1[1] - p0[1]), places=6)

    def test_parse_semantic_payload(self):
        self.assertIsNone(parse_semantic_payload(""))
        self.assertIsNone(parse_semantic_payload("{not-json"))
        self.assertIsNone(parse_semantic_payload("[1, 2, 3]"))

        parsed = parse_semantic_payload('{"map_id": "hallway", "mapping_mode": true}')
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["map_id"], "hallway")
        self.assertTrue(parsed["mapping_mode"])
        self.assertIsNone(parsed["robot_pose_map"])
        self.assertEqual(parsed["confirmed_objects"], [])
        self.assertEqual(parsed["dynamic_objects"], [])

    def test_rolling_rate_tracker(self):
        tracker = RollingRateTracker(window_sec=2.0, stale_sec=1.0)
        self.assertFalse(tracker.is_connected(0.0))
        self.assertIsNone(tracker.age_sec(0.0))
        self.assertEqual(tracker.hz(0.0), 0.0)

        for i in range(6):
            tracker.tick(i * 0.2)
        self.assertTrue(tracker.is_connected(1.1))
        self.assertAlmostEqual(tracker.hz(1.1), 5.0, places=3)
        self.assertFalse(tracker.is_connected(2.5))
        self.assertEqual(tracker.hz(3.5), 0.0)

    def test_laser_scan_to_points_and_quat_to_yaw(self):
        # 90 deg CCW quaternion around Z
        yaw = quat_to_yaw(0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0))
        self.assertAlmostEqual(yaw, math.pi / 2.0, places=5)

        ranges = [float("inf"), float("nan"), 0.05, 1.0, 2.0, 20.0]
        pts = laser_scan_to_points(
            ranges,
            angle_min=0.0,
            angle_increment=0.1,
            range_min=0.1,
            range_max=10.0,
            transform_xy_yaw=(1.0, 2.0, math.pi / 2.0),
        )
        self.assertEqual(pts.shape, (2, 2))
        self.assertEqual(pts.dtype, np.float32)
        # First valid range=1.0 at angle=0.3 rad rotated +90 deg and shifted by (1, 2)
        lx0, ly0 = 1.0 * math.cos(0.3), 1.0 * math.sin(0.3)
        self.assertAlmostEqual(float(pts[0, 0]), 1.0 - ly0, places=4)
        self.assertAlmostEqual(float(pts[0, 1]), 2.0 + lx0, places=4)

        # Downsampling cap check
        dense = [1.5] * 2000
        pts_ds = laser_scan_to_points(
            dense, 0.0, 0.003, 0.1, 10.0, max_points=500
        )
        self.assertLessEqual(pts_ds.shape[0], 500)
        self.assertGreater(pts_ds.shape[0], 0)


if __name__ == "__main__":
    unittest.main()
