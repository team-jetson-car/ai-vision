"""Pure-Python data helpers for the PyQt5 ROS 2 monitor UI."""

from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import yaml

UNKNOWN_COLOR_RGB = (45, 50, 58)
FREE_COLOR_RGB = (226, 232, 240)
OCCUPIED_COLOR_RGB = (24, 28, 36)


@dataclass
class MapImageData:
    """Top-down RGB occupancy map image with world-frame metadata.

    Row 0 of ``rgb`` corresponds to the maximum Y edge (top of canvas).
    """

    rgb: np.ndarray
    resolution: float
    origin_x: float
    origin_y: float
    width: int
    height: int
    source_label: str = ""

    @property
    def max_x(self) -> float:
        return self.origin_x + self.width * self.resolution

    @property
    def max_y(self) -> float:
        return self.origin_y + self.height * self.resolution


def occupancy_grid_to_map_image(
    width: int,
    height: int,
    resolution: float,
    origin_x: float,
    origin_y: float,
    data: Sequence[int],
    source_label: str = "/map",
) -> MapImageData:
    """Convert ROS nav_msgs/OccupancyGrid data (row-major, bottom-left origin) to top-down RGB."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid map dimensions: {width}x{height}")
    if resolution <= 0.0:
        raise ValueError(f"Invalid map resolution: {resolution}")
    arr = np.asarray(data, dtype=np.int16)
    expected = width * height
    if arr.size != expected:
        raise ValueError(f"OccupancyGrid size mismatch: got {arr.size}, expected {expected}")

    grid = arr.reshape((height, width))
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:, :] = UNKNOWN_COLOR_RGB

    free_mask = grid == 0
    occ_mask = grid >= 50
    mid_mask = (grid > 0) & (grid < 50)

    rgb[free_mask] = FREE_COLOR_RGB
    rgb[occ_mask] = OCCUPIED_COLOR_RGB
    if np.any(mid_mask):
        t = grid[mid_mask].astype(np.float32) / 50.0
        for ch in range(3):
            rgb[mid_mask, ch] = np.clip(
                FREE_COLOR_RGB[ch] * (1.0 - t) + OCCUPIED_COLOR_RGB[ch] * t,
                0,
                255,
            ).astype(np.uint8)

    # Flip vertically so row 0 corresponds to max Y (top-down display)
    rgb_top_down = np.ascontiguousarray(np.flipud(rgb))
    return MapImageData(
        rgb=rgb_top_down,
        resolution=float(resolution),
        origin_x=float(origin_x),
        origin_y=float(origin_y),
        width=int(width),
        height=int(height),
        source_label=str(source_label),
    )


def load_nav2_yaml_map(yaml_path: str | Path) -> MapImageData:
    """Load a Nav2 map_server YAML + raster image (.pgm/.png) into MapImageData."""
    path = Path(yaml_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Map YAML file not found: {path}")

    meta = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"Invalid map YAML structure: {path}")

    image_rel = str(meta.get("image", "")).strip()
    if not image_rel:
        raise ValueError(f"Missing 'image' field in {path}")
    image_path = Path(image_rel)
    if not image_path.is_absolute():
        image_path = (path.parent / image_path).resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Map image file not found: {image_path}")

    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Failed to read map image: {image_path}")

    resolution = float(meta["resolution"])
    origin = meta.get("origin", [0.0, 0.0, 0.0])
    origin_x = float(origin[0])
    origin_y = float(origin[1])
    mode = str(meta.get("mode", "trinary")).strip().lower()
    negate = int(meta.get("negate", 0))
    occupied_thresh = float(meta.get("occupied_thresh", 0.65))
    free_thresh = float(meta.get("free_thresh", 0.25))

    height, width = gray.shape[:2]
    norm = gray.astype(np.float32) / 255.0
    occ_prob = norm if negate else (1.0 - norm)

    # Convert to occupancy grid conventions (bottom-left origin -> flip back for top-down)
    occ_grid = np.full((height, width), -1, dtype=np.int16)
    occ_grid[occ_prob > occupied_thresh] = 100
    occ_grid[occ_prob < free_thresh] = 0
    if mode == "scale" and occupied_thresh > free_thresh:
        mid_mask = (occ_prob >= free_thresh) & (occ_prob <= occupied_thresh)
        if np.any(mid_mask):
            scaled = (occ_prob[mid_mask] - free_thresh) / (occupied_thresh - free_thresh)
            occ_grid[mid_mask] = np.clip(scaled * 49.0 + 1.0, 1, 49).astype(np.int16)

    # Image file row 0 is already top-down (max Y), so flipud before passing to converter
    occ_bottom_up = np.flipud(occ_grid).reshape(-1)
    return occupancy_grid_to_map_image(
        width=width,
        height=height,
        resolution=resolution,
        origin_x=origin_x,
        origin_y=origin_y,
        data=occ_bottom_up,
        source_label=f"yaml:{path.name}",
    )


def parse_semantic_payload(raw_json: str) -> dict[str, Any] | None:
    """Parse and normalize a /semantic_map/objects JSON message."""
    if not raw_json or not isinstance(raw_json, str):
        return None
    try:
        data = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None

    confirmed = data.get("confirmed_objects")
    zones = data.get("traffic_light_zones")
    dynamics = data.get("dynamic_objects")
    gating = data.get("gating_command")
    stats = data.get("stats")
    robot_pose = data.get("robot_pose_map")

    norm_pose = None
    if isinstance(robot_pose, dict):
        try:
            rx = float(robot_pose["x"])
            ry = float(robot_pose["y"])
            if math.isfinite(rx) and math.isfinite(ry):
                norm_pose = {"x": rx, "y": ry}
        except (KeyError, TypeError, ValueError):
            norm_pose = None

    return {
        "map_id": str(data.get("map_id", "")),
        "mapping_mode": bool(data.get("mapping_mode", False)),
        "robot_pose_map": norm_pose,
        "confirmed_objects": confirmed if isinstance(confirmed, list) else [],
        "traffic_light_zones": zones if isinstance(zones, list) else [],
        "dynamic_objects": dynamics if isinstance(dynamics, list) else [],
        "gating_command": gating if isinstance(gating, dict) else {},
        "stats": stats if isinstance(stats, dict) else {},
    }


def _extract_xy(item: dict[str, Any]) -> tuple[float, float] | None:
    pos = item.get("position_m")
    if isinstance(pos, dict) and "x" in pos and "y" in pos:
        try:
            x, y = float(pos["x"]), float(pos["y"])
            if math.isfinite(x) and math.isfinite(y):
                return x, y
        except (TypeError, ValueError):
            return None
    if "x" in item and "y" in item:
        try:
            x, y = float(item["x"]), float(item["y"])
            if math.isfinite(x) and math.isfinite(y):
                return x, y
        except (TypeError, ValueError):
            return None
    return None


def compute_world_bounds(
    map_image: MapImageData | None,
    semantic_state: dict[str, Any] | None,
    *,
    enter_radius_m: float = 2.0,
    exit_radius_m: float = 2.4,
    padding_m: float = 1.5,
    min_span_m: float = 6.0,
) -> tuple[float, float, float, float]:
    """Compute world-coordinate bounding box (min_x, max_x, min_y, max_y) in meters."""
    xs: list[float] = []
    ys: list[float] = []

    if map_image is not None:
        xs.extend([map_image.origin_x, map_image.max_x])
        ys.extend([map_image.origin_y, map_image.max_y])

    if semantic_state:
        pose = semantic_state.get("robot_pose_map")
        if isinstance(pose, dict):
            pxy = _extract_xy(pose)
            if pxy is not None:
                xs.append(pxy[0])
                ys.append(pxy[1])

        zone_r = max(float(enter_radius_m), float(exit_radius_m), 0.0)
        for obj in semantic_state.get("confirmed_objects", []):
            if not isinstance(obj, dict):
                continue
            xy = _extract_xy(obj)
            if xy is None:
                continue
            if obj.get("label") == "traffic_light":
                xs.extend([xy[0] - zone_r, xy[0] + zone_r])
                ys.extend([xy[1] - zone_r, xy[1] + zone_r])
            else:
                xs.append(xy[0])
                ys.append(xy[1])

        for zobj in semantic_state.get("traffic_light_zones", []):
            if not isinstance(zobj, dict):
                continue
            xy = _extract_xy(zobj)
            if xy is None:
                continue
            xs.extend([xy[0] - zone_r, xy[0] + zone_r])
            ys.extend([xy[1] - zone_r, xy[1] + zone_r])

        for dobj in semantic_state.get("dynamic_objects", []):
            if not isinstance(dobj, dict):
                continue
            xy = _extract_xy(dobj)
            if xy is None:
                continue
            xs.append(xy[0])
            ys.append(xy[1])

    if not xs or not ys:
        half = max(float(min_span_m) * 0.5, 1.0)
        return (-half, half, -half, half)

    pad = max(float(padding_m), 0.0) if map_image is None else max(float(padding_m) * 0.25, 0.2)
    min_x, max_x = min(xs) - pad, max(xs) + pad
    min_y, max_y = min(ys) - pad, max(ys) + pad

    span_x = max_x - min_x
    span_y = max_y - min_y
    if span_x < min_span_m:
        cx = 0.5 * (min_x + max_x)
        min_x, max_x = cx - min_span_m * 0.5, cx + min_span_m * 0.5
    if span_y < min_span_m:
        cy = 0.5 * (min_y + max_y)
        min_y, max_y = cy - min_span_m * 0.5, cy + min_span_m * 0.5

    return (min_x, max_x, min_y, max_y)


def _compute_transform(
    bounds: tuple[float, float, float, float],
    canvas_w: float,
    canvas_h: float,
    margin_px: float,
) -> tuple[float, float, float, float, float]:
    """Return (scale_px_per_m, world_cx, world_cy, canvas_cx, canvas_cy)."""
    min_x, max_x, min_y, max_y = bounds
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    avail_w = max(float(canvas_w) - 2.0 * float(margin_px), 1.0)
    avail_h = max(float(canvas_h) - 2.0 * float(margin_px), 1.0)
    scale = min(avail_w / span_x, avail_h / span_y)
    return (
        scale,
        0.5 * (min_x + max_x),
        0.5 * (min_y + max_y),
        0.5 * float(canvas_w),
        0.5 * float(canvas_h),
    )


def world_to_canvas(
    wx: float,
    wy: float,
    bounds: tuple[float, float, float, float],
    canvas_w: float,
    canvas_h: float,
    margin_px: float = 24.0,
) -> tuple[float, float]:
    """Convert world (x, y) in meters (+X right, +Y up) to canvas pixel (px, py)."""
    scale, wcx, wcy, ccx, ccy = _compute_transform(bounds, canvas_w, canvas_h, margin_px)
    px = ccx + (wx - wcx) * scale
    py = ccy - (wy - wcy) * scale
    return (px, py)


def canvas_to_world(
    px: float,
    py: float,
    bounds: tuple[float, float, float, float],
    canvas_w: float,
    canvas_h: float,
    margin_px: float = 24.0,
) -> tuple[float, float]:
    """Convert canvas pixel (px, py) to world (x, y) in meters (+X right, +Y up)."""
    scale, wcx, wcy, ccx, ccy = _compute_transform(bounds, canvas_w, canvas_h, margin_px)
    wx = wcx + (px - ccx) / scale
    wy = wcy - (py - ccy) / scale
    return (wx, wy)


def quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """Extract planar yaw angle (rad) from a quaternion (x, y, z, w)."""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def laser_scan_to_points(
    ranges: Sequence[float],
    angle_min: float,
    angle_increment: float,
    range_min: float,
    range_max: float,
    *,
    transform_xy_yaw: tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_points: int = 720,
) -> np.ndarray:
    """Convert ROS LaserScan polar ranges into 2D map-frame (N, 2) float32 points."""
    if not ranges or angle_increment == 0.0 or max_points <= 0:
        return np.empty((0, 2), dtype=np.float32)

    r = np.asarray(ranges, dtype=np.float32)
    idx = np.arange(r.size, dtype=np.float32)
    valid = np.isfinite(r) & (r >= float(range_min)) & (r <= float(range_max))
    if not np.any(valid):
        return np.empty((0, 2), dtype=np.float32)

    rv = r[valid]
    angles = float(angle_min) + idx[valid] * float(angle_increment)
    lx = rv * np.cos(angles)
    ly = rv * np.sin(angles)

    tx, ty, yaw = transform_xy_yaw
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    mx = tx + cy * lx - sy * ly
    my = ty + sy * lx + cy * ly
    pts = np.column_stack((mx, my)).astype(np.float32, copy=False)

    if pts.shape[0] > max_points:
        step = int(math.ceil(pts.shape[0] / max_points))
        pts = pts[::step]
    return np.ascontiguousarray(pts)


class RollingRateTracker:
    """Sliding-window event rate (Hz) and staleness tracker."""

    def __init__(self, window_sec: float = 2.0, stale_sec: float = 2.5) -> None:
        if window_sec <= 0.0:
            raise ValueError("window_sec must be > 0.0")
        if stale_sec <= 0.0:
            raise ValueError("stale_sec must be > 0.0")
        self.window_sec = float(window_sec)
        self.stale_sec = float(stale_sec)
        self._samples: deque[float] = deque()
        self._last_t: float | None = None

    def tick(self, now: float) -> None:
        t = float(now)
        self._last_t = t
        self._samples.append(t)
        self._prune(t)

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_sec
        while self._samples and self._samples[0] < cutoff:
            self._samples.popleft()

    def age_sec(self, now: float) -> float | None:
        if self._last_t is None:
            return None
        return max(0.0, float(now) - self._last_t)

    def is_connected(self, now: float) -> bool:
        age = self.age_sec(now)
        return age is not None and age <= self.stale_sec

    def hz(self, now: float) -> float:
        t = float(now)
        self._prune(t)
        if not self._samples:
            return 0.0
        if len(self._samples) == 1:
            return 0.0 if (t - self._samples[0]) > self.stale_sec else 0.0
        span = max(self._samples[-1] - self._samples[0], 1e-6)
        return (len(self._samples) - 1) / span
