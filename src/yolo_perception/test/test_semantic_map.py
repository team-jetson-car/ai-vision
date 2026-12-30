import math
from pathlib import Path
import tempfile
import unittest

from yolo_perception.semantic_map import (
    SemanticMapStore,
    ZoneGateDecider,
    is_valid_depth_point,
    match_lidar_range,
)


class SemanticMapTests(unittest.TestCase):
    def test_invalid_depth_points_are_rejected(self):
        self.assertFalse(is_valid_depth_point(0.0, 0.0, 0.0))
        self.assertFalse(is_valid_depth_point(float("nan"), 0.0, 1.0))
        self.assertFalse(is_valid_depth_point(0.0, float("inf"), 1.0))
        self.assertFalse(is_valid_depth_point(0.0, 0.0, 0.05))
        self.assertFalse(is_valid_depth_point(0.0, 0.0, 10.0))
        self.assertTrue(is_valid_depth_point(0.1, -0.2, 1.5))

    def test_signal_clustering_and_dynamic_ttl(self):
        store = SemanticMapStore(map_id="classroom", merge_radius_m=0.6, min_observations=3, dynamic_ttl_sec=1.5)
        store.add_observation("traffic_light_red", 2.0, 1.0, 0.5, 0.8, 10.0)
        store.add_observation("traffic_light_yellow", 2.1, 1.05, 0.52, 0.85, 10.5)
        self.assertEqual(len(store.confirmed_objects()), 0)

        store.add_observation("traffic_light_green", 1.95, 0.98, 0.49, 0.9, 11.0)
        confirmed = store.confirmed_objects()
        self.assertEqual(len(confirmed), 1)
        self.assertEqual(confirmed[0].label, "traffic_light")
        self.assertEqual(confirmed[0].last_state, "GREEN")
        self.assertEqual(confirmed[0].observations, 3)

        # Dynamic objects never enter static confirmed map and expire after TTL
        store.add_observation("person", 1.0, 0.0, 0.5, 0.9, 11.0)
        self.assertEqual(len(store.confirmed_objects()), 1)
        self.assertEqual(len(store.dynamic_objects), 1)
        store.prune_dynamic(12.6)
        self.assertEqual(len(store.dynamic_objects), 0)

    def test_lidar_range_matching(self):
        # 10 beams spanning -5..+4 deg around 0 deg, all reading 1.50 m
        angle_min = math.radians(-5.0)
        angle_inc = math.radians(1.0)
        ranges = [1.50] * 10
        matched, fused, lidar_r = match_lidar_range(1.60, 0.0, ranges, angle_min, angle_inc)
        self.assertTrue(matched)
        self.assertAlmostEqual(lidar_r, 1.50, places=3)
        self.assertAlmostEqual(fused, 0.6 * 1.50 + 0.4 * 1.60, places=3)

        # Elevated signal light behind/above wall: diff > 0.35m -> keep camera distance
        matched2, fused2, _ = match_lidar_range(2.50, 0.0, ranges, angle_min, angle_inc)
        self.assertFalse(matched2)
        self.assertAlmostEqual(fused2, 2.50, places=3)

    def test_save_and_load_enforces_map_id(self):
        store = SemanticMapStore(map_id="classroom", min_observations=2)
        store.add_observation("chair", 1.0, 2.0, 0.3, 0.7, 1.0, lidar_matched=True)
        store.add_observation("chair", 1.05, 2.02, 0.31, 0.8, 1.2, lidar_matched=True)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "semmap.json"
            store.save(p)

            ok_store = SemanticMapStore(map_id="classroom", min_observations=2)
            ok, _ = ok_store.load(p)
            self.assertTrue(ok)
            self.assertEqual(len(ok_store.confirmed_objects()), 1)
            self.assertEqual(ok_store.confirmed_objects()[0].lidar_matches, 2)

            bad_store = SemanticMapStore(map_id="hallway", min_observations=2)
            ok_bad, reason = bad_store.load(p)
            self.assertFalse(ok_bad)
            self.assertIn("map_id mismatch", reason)
            self.assertEqual(len(bad_store.confirmed_objects()), 0)

    def test_zone_gate_hysteresis_and_fail_safe(self):
        store = SemanticMapStore(map_id="classroom", min_observations=1)
        store.add_observation("traffic_light_red", 5.0, 0.0, 0.5, 0.9, 1.0)
        zones = store.traffic_light_zones()
        decider = ZoneGateDecider(enter_radius_m=2.0, exit_radius_m=2.4)

        # Mapping mode, missing TF, or empty zones -> strict Fail-safe (known=False, ON)
        d = decider.decide((0.0, 0.0), zones, mapping_mode=True)
        self.assertEqual((d.zone_state_known, d.enable_signal_detector), (False, True))
        d = decider.decide(None, zones, mapping_mode=False)
        self.assertEqual((d.zone_state_known, d.enable_signal_detector), (False, True))
        d = decider.decide((0.0, 0.0), [], mapping_mode=False)
        self.assertEqual((d.zone_state_known, d.enable_signal_detector), (False, True))

        # Outside exit radius -> known=True, OFF
        d = decider.decide((2.0, 0.0), zones)  # dist 3.0m
        self.assertEqual((d.zone_state_known, d.enable_signal_detector), (True, False))

        # Inside hysteresis band (2.2m) from OFF -> stays OFF
        d = decider.decide((2.8, 0.0), zones)
        self.assertEqual((d.zone_state_known, d.enable_signal_detector), (True, False))

        # Enter <= 2.0m -> ON
        d = decider.decide((3.0, 0.0), zones)
        self.assertEqual((d.zone_state_known, d.enable_signal_detector), (True, True))

        # Inside hysteresis band (2.2m) from ON -> stays ON
        d = decider.decide((2.8, 0.0), zones)
        self.assertEqual((d.zone_state_known, d.enable_signal_detector), (True, True))

        # Exit > 2.4m -> OFF
        d = decider.decide((2.5, 0.0), zones)
        self.assertEqual((d.zone_state_known, d.enable_signal_detector), (True, False))


if __name__ == "__main__":
    unittest.main()
