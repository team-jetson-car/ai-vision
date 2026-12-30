"""Pure-Python 2D semantic map fusion, LiDAR range matching, and zone gating logic."""

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Iterable, Sequence

SIGNAL_CLASS_TO_COLOR = {
    "traffic_light_red": "RED",
    "traffic_light_yellow": "YELLOW",
    "traffic_light_green": "GREEN",
}

DYNAMIC_CLASSES = frozenset({
    "person",
    "car",
    "bicycle",
    "motorcycle",
    "bus",
    "truck",
})

DEFAULT_ALLOWED_STATIC_CLASSES = (
    "traffic_light",
    "stop sign",
    "chair",
    "bench",
    "potted plant",
    "bottle",
)

# Protected from LiDAR ray-clearing deletion (elevated/safety landmarks)
DEFAULT_PROTECTED_STATIC_CLASSES = (
    "traffic_light",
    "stop sign",
)


def is_valid_depth_point(
    x: float,
    y: float,
    z: float,
    min_z: float = 0.15,
    max_z: float = 8.0,
) -> bool:
    """Reject (0, 0, 0) unmeasured sentinel, NaN/Inf, and out-of-range camera Z."""
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return False
    if x == 0.0 and y == 0.0 and z == 0.0:
        return False
    return min_z <= z <= max_z


def canonical_label(raw_class: str) -> tuple[str, str | None]:
    """Map detector class name to (canonical_label, optional_signal_color)."""
    name = raw_class.strip()
    color = SIGNAL_CLASS_TO_COLOR.get(name)
    if color is not None:
        return "traffic_light", color
    return name, None


def is_dynamic_class(label: str) -> bool:
    return label in DYNAMIC_CLASSES


def match_lidar_range(
    laser_x: float,
    laser_y: float,
    ranges: Sequence[float],
    angle_min: float,
    angle_increment: float,
    range_min: float = 0.05,
    range_max: float = 12.0,
    angle_window_deg: float = 3.0,
    max_diff_m: float = 0.35,
) -> tuple[bool, float, float | None]:
    """Compare camera point in laser frame against nearby LiDAR beams.

    Returns (lidar_matched, fused_range_m, lidar_median_range_m).
    When no beam agrees within max_diff_m (e.g., elevated traffic light),
    keeps camera range with lidar_matched=False.
    """
    cam_r = math.hypot(laser_x, laser_y)
    if cam_r <= 1e-6 or not ranges or angle_increment == 0.0:
        return False, cam_r, None

    cam_angle = math.atan2(laser_y, laser_x)
    win = math.radians(angle_window_deg)
    hits: list[float] = []
    for idx, r in enumerate(ranges):
        if not math.isfinite(r) or r < range_min or r > range_max:
            continue
        beam_angle = angle_min + idx * angle_increment
        diff = math.atan2(math.sin(beam_angle - cam_angle), math.cos(beam_angle - cam_angle))
        if abs(diff) <= win:
            hits.append(float(r))

    if not hits:
        return False, cam_r, None

    hits.sort()
    mid = len(hits) // 2
    lidar_r = hits[mid] if len(hits) % 2 == 1 else 0.5 * (hits[mid - 1] + hits[mid])
    if abs(lidar_r - cam_r) <= max_diff_m:
        return True, 0.6 * lidar_r + 0.4 * cam_r, lidar_r
    return False, cam_r, lidar_r


def check_lidar_presence(
    laser_x: float,
    laser_y: float,
    ranges: Sequence[float],
    angle_min: float,
    angle_increment: float,
    range_min: float = 0.05,
    range_max: float = 12.0,
    angle_window_deg: float = 3.0,
    max_diff_m: float = 0.35,
    clear_margin_m: float = 0.35,
) -> str:
    """Check whether a previously mapped object is still present in a 360-deg LiDAR scan.

    Returns one of: "present", "cleared", "occluded", "unknown".
    """
    obj_r = math.hypot(laser_x, laser_y)
    if obj_r <= 1e-6 or not ranges or angle_increment == 0.0:
        return "unknown"

    obj_angle = math.atan2(laser_y, laser_x)
    win = math.radians(angle_window_deg)
    hits: list[float] = []
    for idx, r in enumerate(ranges):
        if not math.isfinite(r) or r < range_min or r > range_max:
            continue
        beam_angle = angle_min + idx * angle_increment
        diff = math.atan2(math.sin(beam_angle - obj_angle), math.cos(beam_angle - obj_angle))
        if abs(diff) <= win:
            hits.append(float(r))

    if not hits:
        return "unknown"

    hits.sort()
    mid = len(hits) // 2
    lidar_r = hits[mid] if len(hits) % 2 == 1 else 0.5 * (hits[mid - 1] + hits[mid])
    if abs(lidar_r - obj_r) <= max_diff_m:
        return "present"
    if lidar_r > obj_r + clear_margin_m:
        return "cleared"
    if lidar_r < obj_r - clear_margin_m:
        return "occluded"
    return "present"


@dataclass
class SemanticObject:
    object_id: str
    label: str
    x: float
    y: float
    z: float
    confidence: float
    observations: int = 1
    lidar_matches: int = 0
    last_state: str | None = None
    last_seen: float = 0.0
    last_lidar_seen: float = 0.0
    absent_since: float | None = None
    presence: str = "camera"

    def is_confirmed(self, min_observations: int) -> bool:
        return self.observations >= min_observations

    def to_dict(self, min_observations: int, now: float | None = None) -> dict:
        absent_sec = (
            round(max(0.0, now - self.absent_since), 2)
            if (now is not None and self.absent_since is not None)
            else 0.0
        )
        return {
            "object_id": self.object_id,
            "label": self.label,
            "position_m": {
                "x": round(self.x, 3),
                "y": round(self.y, 3),
                "z": round(self.z, 3),
            },
            "confidence": round(self.confidence, 3),
            "observations": self.observations,
            "lidar_matches": self.lidar_matches,
            "lidar_matched": self.lidar_matches > 0,
            "confirmed": self.is_confirmed(min_observations),
            "last_state": self.last_state,
            "presence": self.presence,
            "absent_sec": absent_sec,
        }


@dataclass
class DynamicObject:
    label: str
    x: float
    y: float
    z: float
    confidence: float
    last_seen: float

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "position_m": {
                "x": round(self.x, 3),
                "y": round(self.y, 3),
                "z": round(self.z, 3),
            },
            "confidence": round(self.confidence, 3),
        }


class SemanticMapStore:
    """Clusters static detections in map frame and tracks short-lived dynamic objects."""

    def __init__(
        self,
        map_id: str = "classroom",
        merge_radius_m: float = 0.60,
        min_observations: int = 3,
        dynamic_ttl_sec: float = 1.5,
        allowed_static_classes: Sequence[str] = (),
        min_static_confidence: float = 0.0,
        protected_static_classes: Sequence[str] = DEFAULT_PROTECTED_STATIC_CLASSES,
    ) -> None:
        self.map_id = str(map_id)
        self.merge_radius_m = float(merge_radius_m)
        self.min_observations = int(min_observations)
        self.dynamic_ttl_sec = float(dynamic_ttl_sec)
        self.allowed_static_classes = frozenset(
            s.strip() for s in allowed_static_classes if s and s.strip()
        )
        self.min_static_confidence = float(min_static_confidence)
        self.protected_static_classes = frozenset(
            s.strip() for s in protected_static_classes if s and s.strip()
        )
        self.static_objects: dict[str, SemanticObject] = {}
        self.dynamic_objects: list[DynamicObject] = []
        self._next_idx = 1

    def add_observation(
        self,
        raw_class: str,
        map_x: float,
        map_y: float,
        map_z: float,
        confidence: float,
        timestamp: float,
        lidar_matched: bool = False,
    ) -> SemanticObject | DynamicObject | None:
        label, signal_color = canonical_label(raw_class)
        if is_dynamic_class(label):
            obj = DynamicObject(
                label=label,
                x=float(map_x),
                y=float(map_y),
                z=float(map_z),
                confidence=float(confidence),
                last_seen=float(timestamp),
            )
            self.dynamic_objects.append(obj)
            self.prune_dynamic(timestamp)
            return obj

        if self.allowed_static_classes and label != "traffic_light" and label not in self.allowed_static_classes:
            return None
        if float(confidence) < self.min_static_confidence:
            return None

        best_obj: SemanticObject | None = None
        best_dist = self.merge_radius_m
        for existing in self.static_objects.values():
            if existing.label != label:
                continue
            d = math.hypot(existing.x - map_x, existing.y - map_y)
            if d <= best_dist:
                best_dist = d
                best_obj = existing

        if best_obj is None:
            obj_id = f"{label}_{self._next_idx:03d}"
            self._next_idx += 1
            best_obj = SemanticObject(
                object_id=obj_id,
                label=label,
                x=float(map_x),
                y=float(map_y),
                z=float(map_z),
                confidence=float(confidence),
                observations=1,
                lidar_matches=1 if lidar_matched else 0,
                last_state=signal_color,
                last_seen=float(timestamp),
                last_lidar_seen=float(timestamp) if lidar_matched else 0.0,
                absent_since=None,
                presence="lidar_present" if lidar_matched else "camera",
            )
            self.static_objects[obj_id] = best_obj
            return best_obj

        # Running average weighted gently toward recent observations (capped weight)
        n = min(best_obj.observations, 20)
        best_obj.x = (best_obj.x * n + map_x) / (n + 1)
        best_obj.y = (best_obj.y * n + map_y) / (n + 1)
        best_obj.z = (best_obj.z * n + map_z) / (n + 1)
        best_obj.observations += 1
        best_obj.confidence = max(best_obj.confidence * 0.9, float(confidence))
        if lidar_matched:
            best_obj.lidar_matches += 1
            best_obj.last_lidar_seen = float(timestamp)
            best_obj.presence = "lidar_present"
        else:
            best_obj.presence = "camera"
        best_obj.absent_since = None
        if signal_color is not None:
            best_obj.last_state = signal_color
        best_obj.last_seen = float(timestamp)
        return best_obj

    def apply_lidar_presence(
        self,
        object_id: str,
        status: str,
        now: float,
        absent_ttl_sec: float = 4.0,
    ) -> bool:
        """Update presence state from a 360-deg LiDAR check; returns True if removed."""
        obj = self.static_objects.get(object_id)
        if obj is None or obj.lidar_matches <= 0 or obj.label in self.protected_static_classes:
            return False

        if status == "present":
            obj.last_lidar_seen = float(now)
            obj.absent_since = None
            obj.presence = "lidar_present"
            return False
        if status == "occluded":
            obj.absent_since = None
            obj.presence = "occluded"
            return False
        if status == "cleared":
            if absent_ttl_sec <= 0.0:
                return False
            if obj.absent_since is None:
                obj.absent_since = float(now)
            obj.presence = "lidar_absent"
            if (float(now) - obj.absent_since) >= float(absent_ttl_sec):
                del self.static_objects[object_id]
                return True
        return False

    def clear(self) -> int:
        """Remove all static and dynamic objects; returns removed static object count."""
        removed = len(self.static_objects)
        self.static_objects.clear()
        self.dynamic_objects.clear()
        self._next_idx = 1
        return removed

    def remove_object(self, object_id: str) -> bool:
        """Remove a single static object by ID."""
        return self.static_objects.pop(str(object_id), None) is not None

    def prune_dynamic(self, now: float) -> None:
        cutoff = now - self.dynamic_ttl_sec
        self.dynamic_objects = [o for o in self.dynamic_objects if o.last_seen >= cutoff]

    def confirmed_objects(self) -> list[SemanticObject]:
        return [
            o
            for o in self.static_objects.values()
            if o.is_confirmed(self.min_observations)
        ]

    def traffic_light_zones(self) -> list[SemanticObject]:
        return [o for o in self.confirmed_objects() if o.label == "traffic_light"]

    def to_payload(
        self,
        now: float,
        mapping_mode: bool,
        robot_pose_map: tuple[float, float] | None,
        gating_command: dict,
        stats: dict,
    ) -> dict:
        self.prune_dynamic(now)
        confirmed = self.confirmed_objects()
        zones = self.traffic_light_zones()
        return {
            "map_id": self.map_id,
            "mapping_mode": mapping_mode,
            "robot_pose_map": (
                {"x": round(robot_pose_map[0], 3), "y": round(robot_pose_map[1], 3)}
                if robot_pose_map is not None
                else None
            ),
            "confirmed_objects": [o.to_dict(self.min_observations, now=now) for o in confirmed],
            "traffic_light_zones": [o.to_dict(self.min_observations, now=now) for o in zones],
            "dynamic_objects": [o.to_dict() for o in self.dynamic_objects],
            "gating_command": gating_command,
            "stats": stats,
        }

    def save(self, path: Path) -> None:
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "map_id": self.map_id,
            "merge_radius_m": self.merge_radius_m,
            "min_observations": self.min_observations,
            "objects": [
                {
                    "object_id": o.object_id,
                    "label": o.label,
                    "x": round(o.x, 4),
                    "y": round(o.y, 4),
                    "z": round(o.z, 4),
                    "confidence": round(o.confidence, 4),
                    "observations": o.observations,
                    "lidar_matches": o.lidar_matches,
                    "last_state": o.last_state,
                }
                for o in self.confirmed_objects()
            ],
        }
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".semmap-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def load(self, path: Path, expected_map_id: str | None = None) -> tuple[bool, str]:
        path = Path(path).expanduser()
        if not path.is_file():
            return False, f"file not found: {path}"
        data = json.loads(path.read_text(encoding="utf-8"))
        file_map_id = str(data.get("map_id", ""))
        target_id = self.map_id if expected_map_id is None else str(expected_map_id)
        if file_map_id != target_id:
            return False, f"map_id mismatch: file='{file_map_id}' expected='{target_id}'"
        self.static_objects.clear()
        max_idx = 0
        for row in data.get("objects", []):
            obj_id = str(row["object_id"])
            obj = SemanticObject(
                object_id=obj_id,
                label=str(row["label"]),
                x=float(row["x"]),
                y=float(row["y"]),
                z=float(row["z"]),
                confidence=float(row.get("confidence", 0.5)),
                observations=int(row.get("observations", self.min_observations)),
                lidar_matches=int(row.get("lidar_matches", 0)),
                last_state=row.get("last_state"),
                last_seen=0.0,
            )
            self.static_objects[obj_id] = obj
            tail = obj_id.rsplit("_", 1)[-1]
            if tail.isdigit():
                max_idx = max(max_idx, int(tail))
        self._next_idx = max_idx + 1
        return True, f"loaded {len(self.static_objects)} objects for map_id='{file_map_id}'"


@dataclass
class ZoneGateDecision:
    zone_state_known: bool
    enable_signal_detector: bool
    nearest_zone_m: float | None
    reason: str


class ZoneGateDecider:
    """Strict Fail-safe hysteresis gate driven by semantic traffic-light zones."""

    def __init__(
        self,
        enter_radius_m: float = 2.0,
        exit_radius_m: float = 2.4,
    ) -> None:
        if enter_radius_m <= 0.0 or exit_radius_m < enter_radius_m:
            raise ValueError("Require 0 < enter_radius_m <= exit_radius_m")
        self.enter_radius_m = float(enter_radius_m)
        self.exit_radius_m = float(exit_radius_m)
        self._last_enable: bool = True

    def decide(
        self,
        robot_xy: tuple[float, float] | None,
        zones: Iterable[SemanticObject],
        *,
        mapping_mode: bool = False,
    ) -> ZoneGateDecision:
        if mapping_mode:
            self._last_enable = True
            return ZoneGateDecision(False, True, None, "mapping_mode")
        if robot_xy is None:
            self._last_enable = True
            return ZoneGateDecision(False, True, None, "missing_robot_tf")
        zone_list = list(zones)
        if not zone_list:
            self._last_enable = True
            return ZoneGateDecision(False, True, None, "no_confirmed_signal_zones")

        rx, ry = robot_xy
        nearest = min(math.hypot(z.x - rx, z.y - ry) for z in zone_list)
        if nearest <= self.enter_radius_m:
            self._last_enable = True
            return ZoneGateDecision(True, True, round(nearest, 3), "inside_signal_zone")
        if nearest > self.exit_radius_m:
            self._last_enable = False
            return ZoneGateDecision(True, False, round(nearest, 3), "outside_signal_zone")
        return ZoneGateDecision(
            True,
            self._last_enable,
            round(nearest, 3),
            "hysteresis_hold",
        )
