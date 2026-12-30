from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable, Sequence

DEFAULT_SIGNAL_CLASSES = (
    "traffic_light_red",
    "traffic_light_yellow",
    "traffic_light_green",
)

# In dual-engine mode, the dedicated signal engine handles traffic lights, so exclude
# COCO "traffic light" (ID 9) and "cell phone" (ID 67) from the primary engine while
# keeping the remaining 78 classes for downstream SLAM semantic map labeling.
DEFAULT_DUAL_PRIMARY_EXCLUDE_CLASSES = ("traffic light", "cell phone")

# Matches E-lcd-own-90-person/dataset/data.yaml indices 0..4
DEFAULT_SIGNAL_CLASS_NAMES = (
    "person",
    "traffic_light_red",
    "traffic_light_yellow",
    "traffic_light_green",
    "car",
)

COCO_CLASS_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


def _is_generic_name(name: str, class_index: int) -> bool:
    stripped = str(name).strip()
    return stripped in ("", str(class_index), f"class{class_index}")


def resolve_class_name(
    raw_names: Any,
    class_index: int,
    fallback_names: Sequence[str] = (),
    num_classes_hint: int | None = None,
) -> str:
    """Resolve class label cleanly for both .pt models and metadata-less raw TensorRT engines."""
    candidate = None
    inferred_len = num_classes_hint
    if isinstance(raw_names, dict):
        candidate = raw_names.get(class_index)
        if inferred_len is None:
            inferred_len = len(raw_names)
    elif isinstance(raw_names, (list, tuple)):
        if 0 <= class_index < len(raw_names):
            candidate = raw_names[class_index]
        if inferred_len is None:
            inferred_len = len(raw_names)

    if candidate is not None and not _is_generic_name(str(candidate), class_index):
        return str(candidate)

    if fallback_names and 0 <= class_index < len(fallback_names):
        return str(fallback_names[class_index])

    if inferred_len == len(DEFAULT_SIGNAL_CLASS_NAMES) and 0 <= class_index < len(DEFAULT_SIGNAL_CLASS_NAMES):
        return DEFAULT_SIGNAL_CLASS_NAMES[class_index]
    if inferred_len == len(COCO_CLASS_NAMES) and 0 <= class_index < len(COCO_CLASS_NAMES):
        return COCO_CLASS_NAMES[class_index]

    return str(candidate) if candidate is not None else f"class{class_index}"


def load_yolo_model(model_path: Path):
    """Load PyTorch (.pt) or TensorRT (.engine) model with explicit detect task for engines."""
    from ultralytics import YOLO

    if model_path.suffix.lower() == ".engine":
        return YOLO(str(model_path), task="detect")
    return YOLO(str(model_path))


@dataclass(frozen=True)
class RawDetection:
    bounds: tuple[float, float, float, float]
    class_name: str
    confidence: float
    source: str


class SignalGatingState:
    """Strict Fail-safe (Option B) gating state for conditional signal detector execution.

    Rules:
    - zone_state_known defaults to False (uncertain).
    - While zone_state_known is False, requests to disable signal detection are REJECTED.
    - When zone_state_known becomes False (explicitly or via heartbeat timeout),
      enable_signal_detector automatically reverts to True.
    - Re-establishing zone_state_known=True does NOT automatically turn detection OFF;
      a subsequent explicit enable_signal_detector=False request is required.
    """

    def __init__(
        self,
        zone_state_known: bool = False,
        enable_signal_detector: bool = True,
        zone_state_timeout_sec: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if zone_state_timeout_sec < 0.0:
            raise ValueError("zone_state_timeout_sec must be >= 0.0")
        self._clock = clock
        self.zone_state_known = bool(zone_state_known)
        self.zone_state_timeout_sec = float(zone_state_timeout_sec)
        self.last_zone_update: float | None = self._clock() if self.zone_state_known else None
        if not self.zone_state_known:
            self.enable_signal_detector = True
        else:
            self.enable_signal_detector = bool(enable_signal_detector)

    def check_timeout(self, now: float | None = None) -> bool:
        """Expire zone certainty if timeout elapsed. Returns True if reverted to ON."""
        if not self.zone_state_known or self.zone_state_timeout_sec <= 0.0:
            return False
        current = self._clock() if now is None else now
        if self.last_zone_update is None or (current - self.last_zone_update) > self.zone_state_timeout_sec:
            self.zone_state_known = False
            self.last_zone_update = None
            self.enable_signal_detector = True
            return True
        return False

    def apply_update(
        self,
        zone_state_known: bool | None = None,
        enable_signal_detector: bool | None = None,
        zone_state_timeout_sec: float | None = None,
        now: float | None = None,
    ) -> tuple[bool, str, bool]:
        """Validate and apply atomic parameter update.

        Returns (accepted, reason, auto_reverted_enable).
        """
        current = self._clock() if now is None else now
        auto_reverted = False

        if zone_state_known is None:
            if self.check_timeout(now=current):
                auto_reverted = True

        next_timeout = (
            self.zone_state_timeout_sec
            if zone_state_timeout_sec is None
            else float(zone_state_timeout_sec)
        )
        if next_timeout < 0.0:
            return False, "zone_state_timeout_sec must be >= 0.0", auto_reverted

        next_known = self.zone_state_known if zone_state_known is None else bool(zone_state_known)

        if enable_signal_detector is False and not next_known:
            return (
                False,
                "Rejected: zone_state_known is False (strict Fail-safe keeps signal detector ON)",
                auto_reverted,
            )

        prev_known = self.zone_state_known
        self.zone_state_timeout_sec = next_timeout
        self.zone_state_known = next_known

        if not next_known:
            self.last_zone_update = None
            if not self.enable_signal_detector:
                auto_reverted = True
            self.enable_signal_detector = True
        else:
            if zone_state_known is True:
                self.last_zone_update = current
            if enable_signal_detector is not None:
                self.enable_signal_detector = bool(enable_signal_detector)
            elif not prev_known:
                # Re-entering known state never silently disables signal detection
                self.enable_signal_detector = True

        return True, "ok", auto_reverted

    def should_run_signal(self, has_signal_model: bool, now: float | None = None) -> tuple[bool, bool]:
        """Return (should_run, timed_out_and_reverted)."""
        reverted = self.check_timeout(now=now)
        if not has_signal_model:
            return False, reverted
        return (self.enable_signal_detector or not self.zone_state_known), reverted


def _extract_detections(
    result: Any,
    source: str,
    allowed_classes: frozenset[str],
    fallback_names: Sequence[str],
    excluded_classes: frozenset[str] = frozenset(),
) -> list[RawDetection]:
    detections: list[RawDetection] = []
    if result.boxes is None:
        return detections
    raw_names = getattr(result, "names", None)
    for box in result.boxes:
        x_min, y_min, x_max, y_max = box.xyxy[0].tolist()
        class_index = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        class_name = resolve_class_name(raw_names, class_index, fallback_names=fallback_names)
        if allowed_classes and class_name not in allowed_classes:
            continue
        if class_name in excluded_classes:
            continue
        detections.append(
            RawDetection(
                bounds=(float(x_min), float(y_min), float(x_max), float(y_max)),
                class_name=class_name,
                confidence=confidence,
                source=source,
            )
        )
    return detections


class DualEngineDetector:
    """Runs one preloaded primary model and an optional preloaded signal model in 1 process."""

    def __init__(
        self,
        primary_model: Any,
        signal_model: Any | None = None,
        *,
        device: str = "0",
        imgsz: int = 640,
        primary_conf: float = 0.25,
        signal_conf: float = 0.25,
        primary_classes: Sequence[str] = (),
        primary_exclude_classes: Sequence[str] | None = None,
        signal_classes: Sequence[str] = DEFAULT_SIGNAL_CLASSES,
        primary_class_names: Sequence[str] = (),
        signal_class_names: Sequence[str] = DEFAULT_SIGNAL_CLASS_NAMES,
        primary_is_engine: bool = False,
        signal_is_engine: bool = False,
    ) -> None:
        self.primary_model = primary_model
        self.signal_model = signal_model
        self.device = str(device)
        self.imgsz = int(imgsz)
        self.primary_conf = float(primary_conf)
        self.signal_conf = float(signal_conf)
        self.primary_classes = frozenset(s for s in primary_classes if s)
        if primary_exclude_classes is None:
            self.primary_exclude_classes = (
                frozenset(DEFAULT_DUAL_PRIMARY_EXCLUDE_CLASSES)
                if signal_model is not None
                else frozenset()
            )
        else:
            self.primary_exclude_classes = frozenset(s for s in primary_exclude_classes if s)
        self.signal_classes = frozenset(s for s in signal_classes if s)
        self.primary_class_names = tuple(s for s in primary_class_names if s)
        self.signal_class_names = tuple(s for s in signal_class_names if s)
        self.primary_is_engine = bool(primary_is_engine)
        self.signal_is_engine = bool(signal_is_engine)
        # Raw trtexec .engine files report 999 placeholder names ("class0".."class998").
        # Auto-apply explicit COCO / data.yaml mappings when unspecified.
        if self.primary_is_engine and not self.primary_class_names and self.is_dual_mode:
            self.primary_class_names = COCO_CLASS_NAMES
        if self.signal_is_engine and not self.signal_class_names:
            self.signal_class_names = DEFAULT_SIGNAL_CLASS_NAMES
        self.primary_calls = 0
        self.signal_calls = 0

    @property
    def is_dual_mode(self) -> bool:
        return self.signal_model is not None

    def _predict_kwargs(self, conf: float, is_engine: bool) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "conf": conf,
            "device": self.device,
            "verbose": False,
        }
        if is_engine or self.imgsz > 0:
            kwargs["imgsz"] = self.imgsz
        if is_engine:
            kwargs["rect"] = False
        return kwargs

    def predict(
        self, image: Any, *, run_signal: bool = True
    ) -> tuple[list[RawDetection], float, float]:
        """Run primary model (and signal model iff enabled). Always returns a fresh list."""
        t0 = time.perf_counter()
        primary_results = self.primary_model.predict(
            source=image, **self._predict_kwargs(self.primary_conf, self.primary_is_engine)
        )
        t1 = time.perf_counter()
        self.primary_calls += 1
        detections = _extract_detections(
            primary_results[0],
            source="primary",
            allowed_classes=self.primary_classes,
            fallback_names=self.primary_class_names,
            excluded_classes=self.primary_exclude_classes,
        )
        primary_ms = (t1 - t0) * 1000.0
        signal_ms = 0.0

        if self.signal_model is not None and run_signal:
            t2 = time.perf_counter()
            signal_results = self.signal_model.predict(
                source=image, **self._predict_kwargs(self.signal_conf, self.signal_is_engine)
            )
            t3 = time.perf_counter()
            self.signal_calls += 1
            detections.extend(
                _extract_detections(
                    signal_results[0],
                    source="signal",
                    allowed_classes=self.signal_classes,
                    fallback_names=self.signal_class_names,
                )
            )
            signal_ms = (t3 - t2) * 1000.0

        return detections, primary_ms, signal_ms
