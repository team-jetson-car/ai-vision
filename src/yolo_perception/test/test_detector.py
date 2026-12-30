import unittest
from types import SimpleNamespace

import numpy as np

from yolo_perception.detector import (
    COCO_CLASS_NAMES,
    DEFAULT_SIGNAL_CLASS_NAMES,
    DualEngineDetector,
    SignalGatingState,
    resolve_class_name,
)


class _FakeTensor:
    def __init__(self, values):
        self._values = values

    def tolist(self):
        return list(self._values)

    def item(self):
        return self._values[0]


class _FakeBox:
    def __init__(self, xyxy, cls_id, conf):
        self.xyxy = [_FakeTensor(xyxy)]
        self.cls = [_FakeTensor([cls_id])]
        self.conf = [_FakeTensor([conf])]


class _FakeModel:
    def __init__(self, boxes, names):
        self._boxes = boxes
        self._names = names
        self.calls = 0
        self.last_kwargs = None

    def predict(self, source, **kwargs):
        self.calls += 1
        self.last_kwargs = kwargs
        return [SimpleNamespace(boxes=self._boxes, names=self._names)]


class DetectorTests(unittest.TestCase):
    def test_single_model_regression_keeps_all_classes(self):
        primary = _FakeModel(
            [_FakeBox((0, 0, 10, 20), 0, 0.9), _FakeBox((20, 20, 40, 40), 2, 0.8)],
            {0: "person", 2: "car"},
        )
        det = DualEngineDetector(primary, None, device="cpu", imgsz=640)
        self.assertFalse(det.is_dual_mode)
        out, _, signal_ms = det.predict(np.zeros((10, 10, 3), dtype=np.uint8), run_signal=True)
        self.assertEqual([d.class_name for d in out], ["person", "car"])
        self.assertEqual(primary.calls, 1)
        self.assertEqual(signal_ms, 0.0)

    def test_dual_engine_filters_classes_and_resolves_raw_engine_names(self):
        # Raw trtexec .engine files expose 999 placeholder names ("class0".."class998")
        raw_999 = {i: f"class{i}" for i in range(999)}
        primary = _FakeModel(
            [
                _FakeBox((1, 2, 30, 40), 0, 0.91),
                _FakeBox((5, 5, 50, 50), 2, 0.77),
                _FakeBox((0, 0, 10, 10), 9, 0.88),  # COCO traffic light filtered out
            ],
            raw_999,
        )
        signal = _FakeModel(
            [
                _FakeBox((1, 2, 30, 40), 0, 0.60),  # person from signal model ignored
                _FakeBox((10, 10, 80, 30), 1, 0.93),  # red
                _FakeBox((15, 15, 85, 35), 3, 0.81),  # green
            ],
            raw_999,
        )
        det = DualEngineDetector(
            primary,
            signal,
            device="0",
            imgsz=640,
            primary_classes=("person", "car"),
            primary_is_engine=True,
            signal_is_engine=True,
        )
        self.assertTrue(det.is_dual_mode)
        out, _, _ = det.predict(np.zeros((10, 10, 3), dtype=np.uint8), run_signal=True)
        self.assertEqual(
            [(d.source, d.class_name) for d in out],
            [
                ("primary", "person"),
                ("primary", "car"),
                ("signal", "traffic_light_red"),
                ("signal", "traffic_light_green"),
            ],
        )
        self.assertFalse(primary.last_kwargs["rect"])
        self.assertFalse(signal.last_kwargs["rect"])

    def test_dual_engine_auto_excludes_only_coco_traffic_light(self):
        # Single-model mode keeps COCO "traffic light" for backward compatibility
        single_primary = _FakeModel(
            [_FakeBox((0, 0, 10, 10), 9, 0.70), _FakeBox((5, 5, 20, 20), 56, 0.65)],
            {9: "traffic light", 56: "chair"},
        )
        single_det = DualEngineDetector(single_primary, None, device="cpu")
        single_out, _, _ = single_det.predict(np.zeros((10, 10, 3), dtype=np.uint8))
        self.assertEqual([d.class_name for d in single_out], ["traffic light", "chair"])

        # Dual-engine mode auto-excludes primary "traffic light" and "cell phone", keeping all other classes
        raw_999 = {i: f"class{i}" for i in range(999)}
        dual_primary = _FakeModel(
            [
                _FakeBox((0, 0, 10, 10), 0, 0.90),   # person
                _FakeBox((1, 1, 10, 10), 2, 0.80),   # car
                _FakeBox((2, 2, 10, 10), 9, 0.85),   # traffic light -> excluded
                _FakeBox((3, 3, 10, 10), 39, 0.75),  # bottle -> kept
                _FakeBox((4, 4, 10, 10), 56, 0.72),  # chair -> kept
                _FakeBox((5, 5, 10, 10), 67, 0.79),  # cell phone -> excluded
            ],
            raw_999,
        )
        signal = _FakeModel([_FakeBox((2, 2, 20, 10), 1, 0.88)], raw_999)
        dual_det = DualEngineDetector(
            dual_primary,
            signal,
            device="0",
            primary_is_engine=True,
            signal_is_engine=True,
        )
        dual_out, _, _ = dual_det.predict(np.zeros((10, 10, 3), dtype=np.uint8), run_signal=True)
        self.assertEqual(
            [(d.source, d.class_name) for d in dual_out],
            [
                ("primary", "person"),
                ("primary", "car"),
                ("primary", "bottle"),
                ("primary", "chair"),
                ("signal", "traffic_light_red"),
            ],
        )

    def test_off_skips_signal_call_and_leaves_zero_stale_results(self):
        primary = _FakeModel([_FakeBox((0, 0, 10, 10), 0, 0.9)], {0: "person"})
        signal = _FakeModel([_FakeBox((5, 5, 20, 20), 2, 0.85)], {2: "traffic_light_yellow"})
        det = DualEngineDetector(primary, signal, device="cpu")
        img = np.zeros((10, 10, 3), dtype=np.uint8)

        on_out, _, _ = det.predict(img, run_signal=True)
        self.assertEqual([d.class_name for d in on_out], ["person", "traffic_light_yellow"])
        self.assertEqual(signal.calls, 1)

        off_out, _, signal_ms = det.predict(img, run_signal=False)
        self.assertEqual([d.class_name for d in off_out], ["person"])
        self.assertEqual(signal.calls, 1)  # signal predict completely skipped!
        self.assertEqual(signal_ms, 0.0)

    def test_resolve_class_name_matches_data_yaml_and_coco(self):
        self.assertEqual(resolve_class_name({i: f"class{i}" for i in range(5)}, 0), "person")
        self.assertEqual(resolve_class_name({i: f"class{i}" for i in range(5)}, 1), "traffic_light_red")
        self.assertEqual(resolve_class_name({i: f"class{i}" for i in range(5)}, 2), "traffic_light_yellow")
        self.assertEqual(resolve_class_name({i: f"class{i}" for i in range(5)}, 3), "traffic_light_green")
        self.assertEqual(resolve_class_name({i: f"class{i}" for i in range(5)}, 4), "car")
        self.assertEqual(DEFAULT_SIGNAL_CLASS_NAMES[3], "traffic_light_green")
        self.assertEqual(resolve_class_name({i: f"class{i}" for i in range(80)}, 0), "person")
        self.assertEqual(COCO_CLASS_NAMES[2], "car")

    def test_strict_fail_safe_gating_and_timeout(self):
        now = [100.0]
        g = SignalGatingState(clock=lambda: now[0])
        self.assertFalse(g.zone_state_known)
        self.assertTrue(g.enable_signal_detector)

        # Reject OFF when zone_state_known is False (Option B)
        ok, _, reverted = g.apply_update(enable_signal_detector=False)
        self.assertFalse(ok)
        self.assertFalse(reverted)
        self.assertTrue(g.should_run_signal(True)[0])

        # Entering known state keeps ON until explicit OFF
        ok, _, _ = g.apply_update(zone_state_known=True, zone_state_timeout_sec=5.0)
        self.assertTrue(ok)
        self.assertTrue(g.should_run_signal(True)[0])

        # Explicit OFF now succeeds
        ok, _, _ = g.apply_update(enable_signal_detector=False)
        self.assertTrue(ok)
        self.assertFalse(g.should_run_signal(True)[0])

        # Dropping zone_state_known auto-reverts to ON
        ok, _, reverted = g.apply_update(zone_state_known=False)
        self.assertTrue(ok)
        self.assertTrue(reverted)
        self.assertTrue(g.enable_signal_detector)
        self.assertTrue(g.should_run_signal(True)[0])

        # Re-entering known state does NOT silently turn OFF
        ok, _, _ = g.apply_update(zone_state_known=True)
        self.assertTrue(ok)
        self.assertTrue(g.enable_signal_detector)

        # Explicit OFF, then heartbeat timeout auto-reverts to ON
        ok, _, _ = g.apply_update(enable_signal_detector=False)
        self.assertTrue(ok)
        self.assertFalse(g.should_run_signal(True)[0])
        now[0] += 6.0
        run_sig, timed_out = g.should_run_signal(True)
        self.assertTrue(timed_out)
        self.assertTrue(run_sig)
        self.assertFalse(g.zone_state_known)
        self.assertTrue(g.enable_signal_detector)


if __name__ == "__main__":
    unittest.main()
