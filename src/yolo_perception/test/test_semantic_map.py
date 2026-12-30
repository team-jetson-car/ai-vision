import math
from pathlib import Path
import tempfile
import unittest

from yolo_perception.semantic_map import (
    DEFAULT_ALLOWED_STATIC_CLASSES,
    SemanticMapStore,
    ZoneGateDecider,
    check_lidar_presence,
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

    def test_static_class_whitelist_and_min_confidence(self):
        store = SemanticMapStore(
            map_id="classroom",
            min_observations=1,
            allowed_static_classes=DEFAULT_ALLOWED_STATIC_CLASSES,
            min_static_confidence=0.45,
        )
        # Non-allowed classes rejected
        self.assertIsNone(store.add_observation("tie", 1.0, 0.0, 0.1, 0.95, 1.0))
        self.assertIsNone(store.add_observation("clock", 2.0, 0.0, 0.1, 0.95, 1.0))
        # Low-confidence allowed class rejected
        self.assertIsNone(store.add_observation("chair", 1.0, 0.0, 0.1, 0.30, 1.0))
        # Allowed & confident static + traffic_light accepted
        self.assertIsNotNone(store.add_observation("chair", 1.0, 0.0, 0.1, 0.60, 1.0))
        self.assertIsNotNone(store.add_observation("traffic_light_red", 2.0, 0.0, 0.2, 0.50, 1.0))
        # Dynamic class still tracked regardless of static whitelist
        self.assertIsNotNone(store.add_observation("person", 0.5, 0.0, 0.1, 0.35, 1.0))
        self.assertEqual(len(store.confirmed_objects()), 2)
        self.assertEqual(len(store.dynamic_objects), 1)

    def test_lidar_presence_ttl_protection_and_management(self):
        angle_min = math.radians(-5.0)
        angle_inc = math.radians(1.0)
        # Object at (2.0, 0.0):
        self.assertEqual(check_lidar_presence(2.0, 0.0, [2.05] * 10, angle_min, angle_inc), "present")
        self.assertEqual(check_lidar_presence(2.0, 0.0, [3.20] * 10, angle_min, angle_inc), "cleared")
        self.assertEqual(check_lidar_presence(2.0, 0.0, [1.00] * 10, angle_min, angle_inc), "occluded")
        self.assertEqual(check_lidar_presence(2.0, 0.0, [float("inf")] * 10, angle_min, angle_inc), "unknown")

        store = SemanticMapStore(map_id="classroom", min_observations=1)
        chair = store.add_observation("chair", 2.0, 0.0, 0.1, 0.8, 1.0, lidar_matched=True)
        tl = store.add_observation("traffic_light_green", 3.0, 0.0, 0.2, 0.9, 1.0, lidar_matched=True)
        cam_only = store.add_observation("bottle", 1.5, 0.0, 0.1, 0.8, 1.0, lidar_matched=False)

        # Protected traffic_light and camera-only bottle are never removed by LiDAR clearing
        self.assertFalse(store.apply_lidar_presence(tl.object_id, "cleared", now=10.0, absent_ttl_sec=2.0))
        self.assertFalse(store.apply_lidar_presence(cam_only.object_id, "cleared", now=10.0, absent_ttl_sec=2.0))

        # Chair cleared -> occlusion resets timer -> re-cleared -> removed after TTL
        self.assertFalse(store.apply_lidar_presence(chair.object_id, "cleared", now=10.0, absent_ttl_sec=3.0))
        self.assertEqual(chair.presence, "lidar_absent")
        self.assertFalse(store.apply_lidar_presence(chair.object_id, "occluded", now=12.5, absent_ttl_sec=3.0))
        self.assertIsNone(chair.absent_since)
        self.assertFalse(store.apply_lidar_presence(chair.object_id, "cleared", now=13.0, absent_ttl_sec=3.0))
        self.assertTrue(store.apply_lidar_presence(chair.object_id, "cleared", now=16.1, absent_ttl_sec=3.0))
        self.assertNotIn(chair.object_id, store.static_objects)

        # Manual remove & clear
        self.assertTrue(store.remove_object(cam_only.object_id))
        self.assertFalse(store.remove_object("nonexistent_999"))
        removed_count = store.clear()
        self.assertEqual(removed_count, 1)
        self.assertEqual(len(store.static_objects), 0)


if __name__ == "__main__":
    unittest.main()
