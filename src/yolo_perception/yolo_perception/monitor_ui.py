"""PyQt5 ROS 2 monitor UI for dual-engine YOLO and 2D semantic map nodes."""

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any

from cv_bridge import CvBridge, CvBridgeError
from nav_msgs.msg import OccupancyGrid
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from rcl_interfaces.srv import GetParameters, SetParameters
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from .monitor_model import (
    MapImageData,
    RollingRateTracker,
    _compute_transform,
    _extract_xy,
    canvas_to_world,
    compute_world_bounds,
    laser_scan_to_points,
    load_nav2_yaml_map,
    occupancy_grid_to_map_image,
    parse_semantic_payload,
    quat_to_yaw,
    world_to_canvas,
)

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0f172a;
    color: #e2e8f0;
    font-size: 12px;
}
QFrame#card {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 6px;
}
QFrame#toolbarBar {
    background-color: #1e293b;
    border-bottom: 1px solid #334155;
}
QLabel#badge {
    background-color: #0f172a;
    border: 1px solid #475569;
    border-radius: 4px;
    padding: 3px 8px;
    color: #cbd5e1;
    font-size: 11px;
}
QLabel#sectionTitle {
    color: #93c5fd;
    font-weight: bold;
    font-size: 12px;
}
QPushButton {
    background-color: #334155;
    border: 1px solid #475569;
    border-radius: 4px;
    padding: 5px 10px;
    color: #f8fafc;
}
QPushButton:hover {
    background-color: #475569;
}
QPushButton:pressed {
    background-color: #1e293b;
}
QPushButton#btnSafe {
    background-color: #b45309;
    border-color: #f59e0b;
    font-weight: bold;
}
QPushButton#btnSafe:hover {
    background-color: #d97706;
}
QPushButton#btnOn {
    background-color: #15803d;
    border-color: #22c55e;
    font-weight: bold;
}
QPushButton#btnOn:hover {
    background-color: #16a34a;
}
QPushButton#btnOff {
    background-color: #1d4ed8;
    border-color: #60a5fa;
    font-weight: bold;
}
QPushButton#btnOff:hover {
    background-color: #2563eb;
}
QTableWidget {
    background-color: #0f172a;
    alternate-background-color: #162033;
    gridline-color: #334155;
    border: 1px solid #334155;
    border-radius: 4px;
}
QHeaderView::section {
    background-color: #1e293b;
    color: #cbd5e1;
    padding: 4px;
    border: 1px solid #334155;
    font-weight: bold;
}
QTabWidget::pane {
    border: 1px solid #334155;
    background-color: #1e293b;
}
QTabBar::tab {
    background-color: #0f172a;
    color: #94a3b8;
    padding: 5px 12px;
    border: 1px solid #334155;
    border-bottom: none;
}
QTabBar::tab:selected {
    background-color: #1e293b;
    color: #f8fafc;
    font-weight: bold;
}
QPlainTextEdit {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 4px;
    color: #cbd5e1;
    font-family: "DejaVu Sans Mono", monospace;
    font-size: 11px;
}
QSplitter::handle {
    background-color: #334155;
}
"""


class MonitorRosBridge(Node):
    """Thread-safe ROS 2 client running on a background spinner thread."""

    def __init__(
        self,
        *,
        image_topic: str = "/perception/annotated_image",
        objects_topic: str = "/semantic_map/objects",
        map_topic: str = "/map",
        scan_topic: str = "/scan",
        map_frame: str = "map",
        fixed_frame: str | None = None,
        base_frame: str = "base_link",
        yolo_node_name: str = "/yolo_perception",
        semantic_node_name: str = "/semantic_map_node",
    ) -> None:
        super().__init__("ai_vision_monitor_ui")
        self._bridge = CvBridge()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._spin_thread: threading.Thread | None = None

        self._image_rgb: np.ndarray | None = None
        self._image_rate = RollingRateTracker(window_sec=2.0, stale_sec=2.5)

        self._semantic_state: dict[str, Any] | None = None
        self._semantic_rate = RollingRateTracker(window_sec=2.0, stale_sec=2.5)

        self._scan_points: np.ndarray | None = None
        self._scan_rate = RollingRateTracker(window_sec=2.0, stale_sec=2.5)
        self._scan_tf_ok = False

        self._robot_tf_pose: tuple[float, float, float] | None = None
        self._robot_tf_ok = False

        self._map_image: MapImageData | None = None
        self._map_seq = 0

        self._yolo_params: dict[str, Any] | None = None
        self._yolo_params_t: float | None = None
        self._last_rpc_msg: str = "대기 중"
        self._events: list[str] = []
        self._get_pending = False

        self.image_topic = image_topic
        self.objects_topic = objects_topic
        self.map_topic = map_topic
        self.scan_topic = scan_topic
        resolved_fixed = (fixed_frame or map_frame or "map").strip() or "map"
        self.fixed_frame = resolved_fixed
        self.map_frame = resolved_fixed
        self.base_frame = (base_frame or "base_link").strip() or "base_link"
        self.yolo_node_name = yolo_node_name.rstrip("/")
        self.semantic_node_name = semantic_node_name.rstrip("/")

        self._tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self._tf_listener = TransformListener(self._tf_buffer, self)

        image_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        map_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.create_subscription(Image, image_topic, self._on_image, image_qos)
        self.create_subscription(String, objects_topic, self._on_objects, 10)
        self.create_subscription(OccupancyGrid, map_topic, self._on_map, map_qos)
        self.create_subscription(LaserScan, scan_topic, self._on_scan, qos_profile_sensor_data)

        self._cli_get_params = self.create_client(
            GetParameters, f"{self.yolo_node_name}/get_parameters"
        )
        self._cli_set_params = self.create_client(
            SetParameters, f"{self.yolo_node_name}/set_parameters"
        )
        self._cli_sem_clear = self.create_client(Trigger, "/semantic_map/clear")
        self._cli_sem_save = self.create_client(Trigger, "/semantic_map/save")
        self._cli_sem_set_params = self.create_client(
            SetParameters, f"{self.semantic_node_name}/set_parameters"
        )
        self.create_timer(1.0, self._poll_yolo_params)
        self.create_timer(0.1, self._poll_robot_tf)
        self._push_event(
            f"ROS 2 모니터링 시작 (DOMAIN={os.environ.get('ROS_DOMAIN_ID', '0')}, "
            f"fixed_frame={self.fixed_frame}, yolo={self.yolo_node_name})"
        )

    def _push_event(self, text: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {text}"
        with self._lock:
            self._events.append(line)
            if len(self._events) > 200:
                self._events = self._events[-200:]

    def start_background_spin(self) -> None:
        if self._spin_thread is not None:
            return
        self._stop_event.clear()
        self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._spin_thread.start()

    def _spin_loop(self) -> None:
        while not self._stop_event.is_set() and rclpy.ok():
            try:
                rclpy.spin_once(self, timeout_sec=0.05)
            except Exception as exc:
                self._push_event(f"ROS spin 예외: {exc}")
                time.sleep(0.1)

    def stop(self) -> None:
        self._stop_event.set()
        if self._spin_thread is not None:
            self._spin_thread.join(timeout=2.0)
            self._spin_thread = None

    def _on_image(self, msg: Image) -> None:
        try:
            rgb = self._bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except CvBridgeError:
            return
        rgb_copy = np.ascontiguousarray(rgb)
        now = time.monotonic()
        with self._lock:
            self._image_rgb = rgb_copy
            self._image_rate.tick(now)

    def _on_objects(self, msg: String) -> None:
        parsed = parse_semantic_payload(msg.data)
        if parsed is None:
            return
        now = time.monotonic()
        with self._lock:
            self._semantic_state = parsed
            self._semantic_rate.tick(now)

    def _poll_robot_tf(self) -> None:
        try:
            tf_msg = self._tf_buffer.lookup_transform(
                self.fixed_frame,
                self.base_frame,
                Time(),
                timeout=Duration(seconds=0.0),
            )
            tr = tf_msg.transform.translation
            rot = tf_msg.transform.rotation
            pose = (float(tr.x), float(tr.y), quat_to_yaw(rot.x, rot.y, rot.z, rot.w))
            with self._lock:
                self._robot_tf_pose = pose
                self._robot_tf_ok = True
        except TransformException:
            with self._lock:
                self._robot_tf_pose = None
                self._robot_tf_ok = False

    def _on_scan(self, msg: LaserScan) -> None:
        source_frame = msg.header.frame_id
        now = time.monotonic()
        # Strict Fixed Frame = map: never fall back to odom or arbitrary (0, 0, 0)
        if not source_frame:
            with self._lock:
                self._scan_points = None
                self._scan_tf_ok = False
                self._scan_rate.tick(now)
            return
        try:
            tf_msg = self._tf_buffer.lookup_transform(
                self.fixed_frame,
                source_frame,
                Time(),
                timeout=Duration(seconds=0.0),
            )
            tr = tf_msg.transform.translation
            rot = tf_msg.transform.rotation
            tf_xy_yaw = (
                float(tr.x),
                float(tr.y),
                quat_to_yaw(rot.x, rot.y, rot.z, rot.w),
            )
        except TransformException:
            with self._lock:
                self._scan_points = None
                self._scan_tf_ok = False
                self._scan_rate.tick(now)
            return

        pts = laser_scan_to_points(
            msg.ranges,
            float(msg.angle_min),
            float(msg.angle_increment),
            float(msg.range_min),
            float(msg.range_max),
            transform_xy_yaw=tf_xy_yaw,
        )
        with self._lock:
            self._scan_points = pts
            self._scan_tf_ok = True
            self._scan_rate.tick(now)

    def _on_map(self, msg: OccupancyGrid) -> None:
        try:
            map_img = occupancy_grid_to_map_image(
                width=int(msg.info.width),
                height=int(msg.info.height),
                resolution=float(msg.info.resolution),
                origin_x=float(msg.info.origin.position.x),
                origin_y=float(msg.info.origin.position.y),
                data=msg.data,
                source_label=self.map_topic,
            )
        except ValueError as exc:
            self._push_event(f"/map 변환 실패: {exc}")
            return
        with self._lock:
            self._map_image = map_img
            self._map_seq += 1
        self._push_event(
            f"배경 지도 수신 ({self.map_topic}: {map_img.width}x{map_img.height}, "
            f"{map_img.resolution:.3f} m/px)"
        )

    def _poll_yolo_params(self) -> None:
        if self._get_pending:
            return
        if not self._cli_get_params.service_is_ready():
            return
        req = GetParameters.Request()
        req.names = [
            "zone_state_known",
            "enable_signal_detector",
            "zone_state_timeout_sec",
        ]
        self._get_pending = True
        future = self._cli_get_params.call_async(req)
        future.add_done_callback(self._on_get_params_done)

    def _on_get_params_done(self, future) -> None:
        self._get_pending = False
        try:
            resp = future.result()
        except Exception:
            return
        if resp is None or len(resp.values) != 3:
            return
        known = bool(resp.values[0].bool_value)
        enabled = bool(resp.values[1].bool_value)
        timeout_sec = float(resp.values[2].double_value)
        now = time.monotonic()
        with self._lock:
            prev = self._yolo_params
            self._yolo_params = {
                "zone_state_known": known,
                "enable_signal_detector": enabled,
                "zone_state_timeout_sec": timeout_sec,
            }
            self._yolo_params_t = now
        if prev is not None and (
            prev["zone_state_known"] != known
            or prev["enable_signal_detector"] != enabled
        ):
            self._push_event(
                f"yolo_node 게이팅 변경 → known={known}, enable_signal={enabled}"
            )

    def request_gating_override(self, known: bool, enable_signal: bool, label: str) -> None:
        if not self._cli_set_params.service_is_ready():
            msg = f"서비스 미연결 ({self.yolo_node_name}/set_parameters)"
            with self._lock:
                self._last_rpc_msg = msg
            self._push_event(f"오버라이드 실패 [{label}]: {msg}")
            return
        req = SetParameters.Request()
        req.parameters = [
            Parameter("zone_state_known", Parameter.Type.BOOL, bool(known)).to_parameter_msg(),
            Parameter(
                "enable_signal_detector", Parameter.Type.BOOL, bool(enable_signal)
            ).to_parameter_msg(),
        ]
        future = self._cli_set_params.call_async(req)
        future.add_done_callback(lambda fut: self._on_set_params_done(fut, label, known, enable_signal))

    def _on_set_params_done(self, future, label: str, known: bool, enable_signal: bool) -> None:
        try:
            resp = future.result()
        except Exception as exc:
            msg = f"RPC 오류: {exc}"
            with self._lock:
                self._last_rpc_msg = msg
            self._push_event(f"오버라이드 [{label}] {msg}")
            return
        results = list(resp.results) if resp is not None else []
        ok = bool(results) and all(r.successful for r in results)
        reasons = ", ".join(r.reason for r in results if r.reason)
        if ok:
            msg = f"성공: {label} (known={known}, enable={enable_signal})"
        else:
            msg = f"거부: {reasons or 'unknown'}"
        with self._lock:
            self._last_rpc_msg = msg
        self._push_event(msg)
        self._poll_yolo_params()

    def request_map_clear(self) -> None:
        if not self._cli_sem_clear.service_is_ready():
            msg = "서비스 미연결 (/semantic_map/clear)"
            with self._lock:
                self._last_rpc_msg = msg
            self._push_event(msg)
            return
        future = self._cli_sem_clear.call_async(Trigger.Request())
        future.add_done_callback(lambda fut: self._on_trigger_done(fut, "맵 초기화"))

    def request_map_save(self) -> None:
        if not self._cli_sem_save.service_is_ready():
            msg = "서비스 미연결 (/semantic_map/save)"
            with self._lock:
                self._last_rpc_msg = msg
            self._push_event(msg)
            return
        future = self._cli_sem_save.call_async(Trigger.Request())
        future.add_done_callback(lambda fut: self._on_trigger_done(fut, "시맨틱 맵 저장"))

    def _on_trigger_done(self, future, label: str) -> None:
        try:
            resp = future.result()
        except Exception as exc:
            msg = f"{label} 오류: {exc}"
        else:
            if resp is None:
                msg = f"{label} 응답 없음"
            else:
                prefix = "성공" if resp.success else "실패"
                msg = f"{label} {prefix}: {resp.message}"
        with self._lock:
            self._last_rpc_msg = msg
        self._push_event(msg)

    def request_remove_object(self, object_id: str) -> None:
        obj_id = str(object_id).strip()
        if not obj_id:
            return
        if not self._cli_sem_set_params.service_is_ready():
            msg = f"서비스 미연결 ({self.semantic_node_name}/set_parameters)"
            with self._lock:
                self._last_rpc_msg = msg
            self._push_event(msg)
            return
        req = SetParameters.Request()
        req.parameters = [
            Parameter("remove_object_id", Parameter.Type.STRING, obj_id).to_parameter_msg()
        ]
        future = self._cli_sem_set_params.call_async(req)
        future.add_done_callback(lambda fut: self._on_remove_done(fut, obj_id))

    def _on_remove_done(self, future, obj_id: str) -> None:
        try:
            resp = future.result()
        except Exception as exc:
            msg = f"객체 삭제 오류 ({obj_id}): {exc}"
        else:
            results = list(resp.results) if resp is not None else []
            ok = bool(results) and all(r.successful for r in results)
            reasons = ", ".join(r.reason for r in results if r.reason)
            msg = f"객체 삭제 완료: {obj_id}" if ok else f"객체 삭제 실패 ({obj_id}): {reasons}"
        with self._lock:
            self._last_rpc_msg = msg
        self._push_event(msg)

    def get_snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            events = list(self._events)
            self._events.clear()
            yolo_connected = (
                self._yolo_params_t is not None and (now - self._yolo_params_t) <= 3.5
            )
            return {
                "image_rgb": self._image_rgb,
                "image_hz": self._image_rate.hz(now),
                "image_connected": self._image_rate.is_connected(now),
                "semantic_state": self._semantic_state,
                "semantic_hz": self._semantic_rate.hz(now),
                "semantic_connected": self._semantic_rate.is_connected(now),
                "scan_points": self._scan_points,
                "scan_hz": self._scan_rate.hz(now),
                "scan_connected": self._scan_rate.is_connected(now),
                "scan_tf_ok": self._scan_tf_ok,
                "fixed_frame": self.fixed_frame,
                "robot_tf_pose": self._robot_tf_pose,
                "robot_tf_ok": self._robot_tf_ok,
                "map_image": self._map_image,
                "map_seq": self._map_seq,
                "yolo_params": dict(self._yolo_params) if self._yolo_params else None,
                "yolo_connected": yolo_connected,
                "last_rpc_msg": self._last_rpc_msg,
                "events": events,
            }


def _configure_ui_font(app: QApplication) -> str:
    """Select or load a Korean-capable UI font (supports WSL2 Windows fonts fallback)."""
    preferred_families = (
        "Noto Sans CJK KR",
        "NanumGothic",
        "Malgun Gothic",
        "UnDotum",
    )
    font_db = QFontDatabase()
    existing = set(font_db.families())
    chosen = next((name for name in preferred_families if name in existing), "")

    if not chosen:
        candidate_files = (
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
            "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
            "/mnt/c/Windows/Fonts/malgun.ttf",
            "/mnt/c/Windows/Fonts/malgunbd.ttf",
        )
        loaded_families: list[str] = []
        for font_path in candidate_files:
            if not Path(font_path).is_file():
                continue
            font_id = QFontDatabase.addApplicationFont(font_path)
            if font_id >= 0:
                loaded_families.extend(QFontDatabase.applicationFontFamilies(font_id))
        chosen = next(
            (name for name in preferred_families if name in loaded_families),
            loaded_families[0] if loaded_families else "",
        )

    if chosen:
        app.setFont(QFont(chosen, 10))
    return chosen


def _rgb_array_to_qimage(rgb: np.ndarray) -> QImage:
    h, w, ch = rgb.shape
    bytes_per_line = ch * w
    return QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()


class SemanticMapCanvas(QWidget):
    """Interactive 2D canvas displaying occupancy map, semantic objects, zones, and robot pose."""

    def __init__(
        self,
        *,
        enter_radius_m: float = 2.0,
        exit_radius_m: float = 2.4,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setMinimumSize(360, 260)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)

        self.enter_radius_m = float(enter_radius_m)
        self.exit_radius_m = float(exit_radius_m)

        self._map_image: MapImageData | None = None
        self._map_pixmap: QPixmap | None = None
        self._semantic_state: dict[str, Any] | None = None
        self._scan_points: np.ndarray | None = None
        self._show_scan = True
        self._fixed_frame = "map"
        self._robot_tf_pose: tuple[float, float, float] | None = None

        self._auto_fit = True
        self._bounds: tuple[float, float, float, float] = (-3.0, 3.0, -3.0, 3.0)
        self._dragging = False
        self._last_drag_pos = QPointF()
        self._cursor_world: tuple[float, float] | None = None

    def set_fixed_frame(self, frame: str) -> None:
        self._fixed_frame = frame or "map"
        self.update()

    def set_robot_pose(self, pose_xy_yaw: tuple[float, float, float] | None) -> None:
        self._robot_tf_pose = pose_xy_yaw
        self.update()

    def set_scan_points(self, points: np.ndarray | None) -> None:
        self._scan_points = points
        if self._show_scan:
            self.update()

    def set_show_scan(self, enabled: bool) -> None:
        self._show_scan = bool(enabled)
        self.update()

    def set_map_image(self, map_image: MapImageData | None) -> None:
        self._map_image = map_image
        if map_image is not None:
            self._map_pixmap = QPixmap.fromImage(_rgb_array_to_qimage(map_image.rgb))
        else:
            self._map_pixmap = None
        self.reset_view()

    def set_semantic_state(self, state: dict[str, Any] | None) -> None:
        self._semantic_state = state
        if self._auto_fit:
            self._bounds = compute_world_bounds(
                self._map_image,
                self._semantic_state,
                enter_radius_m=self.enter_radius_m,
                exit_radius_m=self.exit_radius_m,
            )
        self.update()

    def reset_view(self) -> None:
        self._auto_fit = True
        self._bounds = compute_world_bounds(
            self._map_image,
            self._semantic_state,
            enter_radius_m=self.enter_radius_m,
            exit_radius_m=self.exit_radius_m,
        )
        self.update()

    def _px_per_m(self) -> float:
        p0 = world_to_canvas(0.0, 0.0, self._bounds, self.width(), self.height())
        p1 = world_to_canvas(1.0, 0.0, self._bounds, self.width(), self.height())
        return max(abs(p1[0] - p0[0]), 1e-3)

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 0.85 if delta > 0 else 1.18
        mx, my = canvas_to_world(
            event.pos().x(), event.pos().y(), self._bounds, self.width(), self.height()
        )
        min_x, max_x, min_y, max_y = self._bounds
        span_x = max(0.5, min(200.0, (max_x - min_x) * factor))
        span_y = max(0.5, min(200.0, (max_y - min_y) * factor))
        fx = (mx - min_x) / max(max_x - min_x, 1e-6)
        fy = (my - min_y) / max(max_y - min_y, 1e-6)
        self._bounds = (
            mx - fx * span_x,
            mx + (1.0 - fx) * span_x,
            my - fy * span_y,
            my + (1.0 - fy) * span_y,
        )
        self._auto_fit = False
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._dragging = True
            self._last_drag_pos = QPointF(event.pos())
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:
        pos = QPointF(event.pos())
        self._cursor_world = canvas_to_world(
            pos.x(), pos.y(), self._bounds, self.width(), self.height()
        )
        if self._dragging:
            dx_px = pos.x() - self._last_drag_pos.x()
            dy_px = pos.y() - self._last_drag_pos.y()
            scale = self._px_per_m()
            dx_m = dx_px / scale
            dy_m = -dy_px / scale
            min_x, max_x, min_y, max_y = self._bounds
            self._bounds = (min_x - dx_m, max_x - dx_m, min_y - dy_m, max_y - dy_m)
            self._last_drag_pos = pos
            self._auto_fit = False
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._dragging = False
            self.setCursor(Qt.ArrowCursor)

    def leaveEvent(self, _event) -> None:
        self._cursor_world = None
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        w = max(self.width(), 1)
        h = max(self.height(), 1)
        painter.fillRect(0, 0, w, h, QColor("#0b1220"))

        # 1) Background OccupancyGrid / YAML map
        if self._map_image is not None and self._map_pixmap is not None:
            tl = world_to_canvas(
                self._map_image.origin_x, self._map_image.max_y, self._bounds, w, h
            )
            br = world_to_canvas(
                self._map_image.max_x, self._map_image.origin_y, self._bounds, w, h
            )
            target = QRectF(tl[0], tl[1], br[0] - tl[0], br[1] - tl[1])
            painter.drawPixmap(target, self._map_pixmap, QRectF(self._map_pixmap.rect()))

        # 2) 1 m metric grid
        w_min = canvas_to_world(0, h, self._bounds, w, h)
        w_max = canvas_to_world(w, 0, self._bounds, w, h)
        scale = self._px_per_m()
        step_m = 1.0 if scale >= 24 else (2.0 if scale >= 12 else 5.0)

        grid_pen = QPen(QColor(71, 85, 105, 95), 1)
        painter.setPen(grid_pen)
        gx = math.floor(w_min[0] / step_m) * step_m
        while gx <= w_max[0]:
            px, _ = world_to_canvas(gx, 0.0, self._bounds, w, h)
            painter.drawLine(QPointF(px, 0), QPointF(px, h))
            gx += step_m
        gy = math.floor(w_min[1] / step_m) * step_m
        while gy <= w_max[1]:
            _, py = world_to_canvas(0.0, gy, self._bounds, w, h)
            painter.drawLine(QPointF(0, py), QPointF(w, py))
            gy += step_m

        # 3) Origin axes (0, 0)
        ox, oy = world_to_canvas(0.0, 0.0, self._bounds, w, h)
        axis_len = min(max(scale * 0.8, 18.0), 48.0)
        painter.setPen(QPen(QColor("#ef4444"), 2))
        painter.drawLine(QPointF(ox, oy), QPointF(ox + axis_len, oy))
        painter.setPen(QPen(QColor("#22c55e"), 2))
        painter.drawLine(QPointF(ox, oy), QPointF(ox, oy - axis_len))

        # 3.5) Live LiDAR /scan points (under semantic markers)
        if self._show_scan and self._scan_points is not None and self._scan_points.shape[0] > 0:
            t_scale, wcx, wcy, ccx, ccy = _compute_transform(self._bounds, w, h, 24.0)
            pxs = ccx + (self._scan_points[:, 0] - wcx) * t_scale
            pys = ccy - (self._scan_points[:, 1] - wcy) * t_scale
            poly = QPolygonF([QPointF(float(px), float(py)) for px, py in zip(pxs, pys)])
            painter.setPen(QPen(QColor("#f43f5e"), 3, Qt.SolidLine, Qt.RoundCap))
            painter.drawPoints(poly)

        state = self._semantic_state or {}
        label_font = QFont(self.font())
        label_font.setPointSize(9)
        painter.setFont(label_font)

        # 4) Signal zones (draw under markers)
        for obj in state.get("confirmed_objects", []):
            if not isinstance(obj, dict) or obj.get("label") != "traffic_light":
                continue
            xy = _extract_xy(obj)
            if xy is None:
                continue
            cx, cy = world_to_canvas(xy[0], xy[1], self._bounds, w, h)
            exit_r = self.exit_radius_m * scale
            enter_r = self.enter_radius_m * scale

            dash_pen = QPen(QColor(251, 146, 60, 170), 1.5, Qt.DashLine)
            painter.setPen(dash_pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(QPointF(cx, cy), exit_r, exit_r)

            painter.setPen(QPen(QColor(245, 158, 11, 210), 1.5))
            painter.setBrush(QColor(245, 158, 11, 36))
            painter.drawEllipse(QPointF(cx, cy), enter_r, enter_r)

        # 5) Confirmed static objects
        for obj in state.get("confirmed_objects", []):
            if not isinstance(obj, dict):
                continue
            xy = _extract_xy(obj)
            if xy is None:
                continue
            cx, cy = world_to_canvas(xy[0], xy[1], self._bounds, w, h)
            obj_id = str(obj.get("object_id", obj.get("label", "obj")))
            label = str(obj.get("label", ""))
            lidar_ok = bool(obj.get("lidar_matched", False))

            if label == "traffic_light":
                sig_state = str(obj.get("last_state") or "").upper()
                if sig_state == "RED":
                    fill = QColor("#ef4444")
                elif sig_state == "YELLOW":
                    fill = QColor("#facc15")
                elif sig_state == "GREEN":
                    fill = QColor("#22c55e")
                else:
                    fill = QColor("#f97316")
                painter.setPen(QPen(QColor("#ffffff"), 2))
                painter.setBrush(fill)
                painter.drawEllipse(QPointF(cx, cy), 8, 8)
                text = f"{obj_id} ({sig_state})" if sig_state else obj_id
            else:
                presence = str(obj.get("presence") or "")
                absent_sec = float(obj.get("absent_sec") or 0.0)
                if presence == "lidar_absent":
                    painter.setPen(QPen(QColor("#fb923c"), 2, Qt.DashLine))
                    painter.setBrush(QColor(251, 146, 60, 110))
                    painter.drawRect(QRectF(cx - 6, cy - 6, 12, 12))
                    text = f"{obj_id} [?{absent_sec:.1f}s]"
                elif presence == "occluded":
                    painter.setPen(QPen(QColor("#facc15"), 2))
                    painter.setBrush(QColor("#2563eb"))
                    painter.drawRect(QRectF(cx - 6, cy - 6, 12, 12))
                    text = f"{obj_id} [OCC]"
                else:
                    border = QColor("#22c55e") if lidar_ok else QColor("#93c5fd")
                    painter.setPen(QPen(border, 2))
                    painter.setBrush(QColor("#2563eb"))
                    painter.drawRect(QRectF(cx - 6, cy - 6, 12, 12))
                    text = f"{obj_id} [L]" if lidar_ok else obj_id

            painter.setPen(QColor("#f8fafc"))
            painter.drawText(QPointF(cx + 10, cy - 6), text)

        # 6) Dynamic objects
        for dobj in state.get("dynamic_objects", []):
            if not isinstance(dobj, dict):
                continue
            xy = _extract_xy(dobj)
            if xy is None:
                continue
            cx, cy = world_to_canvas(xy[0], xy[1], self._bounds, w, h)
            painter.setPen(QPen(QColor("#fdf4ff"), 1.5))
            painter.setBrush(QColor("#e879f9"))
            painter.drawEllipse(QPointF(cx, cy), 6, 6)
            painter.setPen(QColor("#f5d0fe"))
            painter.drawText(QPointF(cx + 8, cy + 4), str(dobj.get("label", "dyn")))

        # 7) Robot pose (prefer direct TF2 map -> base_link with heading arrow)
        if self._robot_tf_pose is not None:
            r_x, r_y, r_yaw = self._robot_tf_pose
            rx, ry = world_to_canvas(r_x, r_y, self._bounds, w, h)
            arrow_len = min(max(scale * 0.45, 16.0), 34.0)
            ax = rx + math.cos(r_yaw) * arrow_len
            ay = ry - math.sin(r_yaw) * arrow_len
            painter.setPen(QPen(QColor("#fde047"), 3))
            painter.drawLine(QPointF(rx, ry), QPointF(ax, ay))
            painter.setPen(QPen(QColor("#0f172a"), 2))
            painter.setBrush(QColor("#facc15"))
            painter.drawEllipse(QPointF(rx, ry), 8, 8)
            painter.setPen(QColor("#fde047"))
            painter.drawText(
                QPointF(rx + 10, ry + 14),
                f"ROBOT ({r_x:.2f}, {r_y:.2f}, {math.degrees(r_yaw):.0f}°)",
            )
        else:
            robot_pose = state.get("robot_pose_map")
            if isinstance(robot_pose, dict):
                rxy = _extract_xy(robot_pose)
                if rxy is not None:
                    rx, ry = world_to_canvas(rxy[0], rxy[1], self._bounds, w, h)
                    painter.setPen(QPen(QColor("#0f172a"), 2))
                    painter.setBrush(QColor("#facc15"))
                    painter.drawEllipse(QPointF(rx, ry), 8, 8)
                    painter.setPen(QColor("#fde047"))
                    painter.drawText(
                        QPointF(rx + 10, ry + 14),
                        f"ROBOT ({rxy[0]:.2f}, {rxy[1]:.2f})",
                    )

        # 8) Fixed Frame tag (top-left), Scale bar (bottom-left) & cursor coordinates (bottom-right)
        painter.setPen(QColor("#93c5fd"))
        painter.drawText(QPointF(12, 18), f"Fixed Frame: {self._fixed_frame}")
        bar_m = step_m
        bar_px = bar_m * scale
        painter.setPen(QPen(QColor("#e2e8f0"), 2))
        y_bar = h - 16
        painter.drawLine(QPointF(16, y_bar), QPointF(16 + bar_px, y_bar))
        painter.drawLine(QPointF(16, y_bar - 4), QPointF(16, y_bar + 4))
        painter.drawLine(QPointF(16 + bar_px, y_bar - 4), QPointF(16 + bar_px, y_bar + 4))
        painter.drawText(QPointF(16, y_bar - 8), f"{bar_m:.1f} m")

        if self._cursor_world is not None:
            coord_text = f"x={self._cursor_world[0]:.2f} m, y={self._cursor_world[1]:.2f} m"
            painter.setPen(QColor("#cbd5e1"))
            painter.drawText(QPointF(max(w - 175, 100), h - 12), coord_text)

        if not state and self._map_image is None:
            painter.setPen(QColor("#94a3b8"))
            painter.drawText(
                QRectF(0, 0, w, h),
                Qt.AlignCenter,
                "/semantic_map/objects 또는 /map 수신 대기 중\n(우측 상단 'YAML 맵 열기'로 배경 지도 로드 가능)",
            )


class MonitorWindow(QMainWindow):
    """Main control console window."""

    def __init__(
        self,
        bridge: MonitorRosBridge | None = None,
        *,
        enter_radius_m: float = 2.0,
        exit_radius_m: float = 2.4,
        initial_map_yaml: str | None = None,
    ) -> None:
        super().__init__()
        self.bridge = bridge
        self._last_map_seq = 0
        self._manual_map_override = False
        self._last_semantic_state: dict[str, Any] | None = None
        self._last_pixmap: QPixmap | None = None

        self.setWindowTitle("AI-Vision Control UI (PyQt5)")
        self.resize(1380, 860)
        self.setStyleSheet(DARK_STYLESHEET)

        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Top toolbar bar
        root_layout.addWidget(self._build_toolbar())

        # Main horizontal splitter
        main_split = QSplitter(Qt.Horizontal)
        main_split.setContentsMargins(8, 8, 8, 8)
        root_layout.addWidget(main_split, 1)

        # Left vertical splitter (camera + 2D semantic map)
        left_split = QSplitter(Qt.Vertical)
        left_split.addWidget(self._build_camera_panel())
        left_split.addWidget(self._build_map_panel(enter_radius_m, exit_radius_m))
        left_split.setStretchFactor(0, 45)
        left_split.setStretchFactor(1, 55)
        main_split.addWidget(left_split)

        # Right panel (status + gating + objects + logs)
        main_split.addWidget(self._build_right_panel())
        main_split.setStretchFactor(0, 62)
        main_split.setStretchFactor(1, 38)

        if initial_map_yaml:
            self.load_map_yaml(initial_map_yaml)

        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(50)
        self._ui_timer.timeout.connect(self._refresh_from_bridge)
        if self.bridge is not None:
            self._ui_timer.start()

    def _build_toolbar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("toolbarBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(8)

        title = QLabel("AI-Vision 관제 콘솔")
        title.setStyleSheet("font-size: 14px; font-weight: bold; color: #f8fafc;")
        layout.addWidget(title)

        domain = os.environ.get("ROS_DOMAIN_ID", "0")
        fixed_frame = self.bridge.fixed_frame if self.bridge is not None else "map"
        self.lbl_domain = self._make_badge(f"DOMAIN: {domain}")
        self.lbl_fixed_frame = self._make_badge(f"Fixed: {fixed_frame}")
        self.lbl_cam_hz = self._make_badge("카메라/YOLO: 대기")
        self.lbl_sem_hz = self._make_badge("시맨틱 맵: 대기")
        self.lbl_scan_hz = self._make_badge("LiDAR: 대기")
        self.lbl_map_src = self._make_badge("배경 맵: 없음")
        for w in (
            self.lbl_domain,
            self.lbl_fixed_frame,
            self.lbl_cam_hz,
            self.lbl_sem_hz,
            self.lbl_scan_hz,
            self.lbl_map_src,
        ):
            layout.addWidget(w)

        layout.addStretch(1)

        btn_load_map = QPushButton("YAML 맵 열기...")
        btn_load_map.clicked.connect(self._on_open_yaml_dialog)
        layout.addWidget(btn_load_map)

        btn_clear_map = QPushButton("배경 맵 초기화")
        btn_clear_map.clicked.connect(self._on_clear_map)
        layout.addWidget(btn_clear_map)

        btn_save_snap = QPushButton("스냅샷 JSON 저장...")
        btn_save_snap.clicked.connect(self._on_save_snapshot)
        layout.addWidget(btn_save_snap)
        return bar

    def _make_badge(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("badge")
        return lbl

    def _build_camera_panel(self) -> QWidget:
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(8, 6, 8, 8)
        layout.setSpacing(4)

        hdr = QLabel("실시간 검출 영상 (/perception/annotated_image)")
        hdr.setObjectName("sectionTitle")
        layout.addWidget(hdr)

        self.lbl_video = QLabel("영상 수신 대기 중...")
        self.lbl_video.setAlignment(Qt.AlignCenter)
        self.lbl_video.setMinimumSize(360, 220)
        self.lbl_video.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.lbl_video.setStyleSheet(
            "background-color: #0b1220; border: 1px solid #334155; color: #94a3b8;"
        )
        layout.addWidget(self.lbl_video, 1)
        return card

    def _build_map_panel(self, enter_radius_m: float, exit_radius_m: float) -> QWidget:
        card = QFrame()
        card.setObjectName("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(8, 6, 8, 8)
        layout.setSpacing(4)

        hdr_row = QHBoxLayout()
        hdr = QLabel("2D 시맨틱 맵 (휠: 줌 / 드래그: 이동)")
        hdr.setObjectName("sectionTitle")
        hdr_row.addWidget(hdr)
        hdr_row.addStretch(1)
        self.chk_show_scan = QCheckBox("LiDAR 점군")
        self.chk_show_scan.setChecked(True)
        self.chk_show_scan.toggled.connect(lambda checked: self.map_canvas.set_show_scan(checked))
        hdr_row.addWidget(self.chk_show_scan)
        btn_fit = QPushButton("뷰 맞춤(Fit)")
        btn_fit.clicked.connect(lambda: self.map_canvas.reset_view())
        hdr_row.addWidget(btn_fit)
        layout.addLayout(hdr_row)

        self.map_canvas = SemanticMapCanvas(
            enter_radius_m=enter_radius_m, exit_radius_m=exit_radius_m
        )
        layout.addWidget(self.map_canvas, 1)
        return card

    def _build_right_panel(self) -> QWidget:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(6, 0, 0, 0)
        layout.setSpacing(8)

        # 1) Map & Node stats card
        stats_card = QFrame()
        stats_card.setObjectName("card")
        stats_layout = QVBoxLayout(stats_card)
        stats_layout.setContentsMargins(10, 8, 10, 8)
        stats_layout.setSpacing(4)
        stats_title = QLabel("맵 & 노드 상태")
        stats_title.setObjectName("sectionTitle")
        stats_layout.addWidget(stats_title)
        self.lbl_map_info = QLabel("map_id: -  |  mode: -  |  robot: -")
        self.lbl_tf_status = QLabel("Fixed Frame: map  |  TF map→base: -  |  map→laser: -")
        self.lbl_tf_status.setStyleSheet("color: #93c5fd; font-size: 11px;")
        self.lbl_stats = QLabel("det: -  |  skip_depth: -  |  skip_tf: -  |  lidar: -")
        self.lbl_stats.setStyleSheet("color: #cbd5e1;")
        stats_layout.addWidget(self.lbl_map_info)
        stats_layout.addWidget(self.lbl_tf_status)
        stats_layout.addWidget(self.lbl_stats)
        layout.addWidget(stats_card)

        # 2) Option B Gating card
        gate_card = QFrame()
        gate_card.setObjectName("card")
        gate_layout = QVBoxLayout(gate_card)
        gate_layout.setContentsMargins(10, 8, 10, 8)
        gate_layout.setSpacing(6)
        gate_title = QLabel("신호등 엔진 게이팅 (옵션 B Fail-safe)")
        gate_title.setObjectName("sectionTitle")
        gate_layout.addWidget(gate_title)

        self.lbl_gate_banner = QLabel("연결 대기")
        self.lbl_gate_banner.setAlignment(Qt.AlignCenter)
        self.lbl_gate_banner.setStyleSheet(
            "background-color: #334155; color: #f8fafc; font-size: 14px; "
            "font-weight: bold; padding: 8px; border-radius: 5px;"
        )
        gate_layout.addWidget(self.lbl_gate_banner)

        self.lbl_yolo_params = QLabel("yolo_node: 미연결")
        self.lbl_sem_gate = QLabel("semantic_map_node: 미수신")
        gate_layout.addWidget(self.lbl_yolo_params)
        gate_layout.addWidget(self.lbl_sem_gate)

        btn_row = QHBoxLayout()
        btn_safe = QPushButton("강제 ON (Fail-safe)")
        btn_safe.setObjectName("btnSafe")
        btn_safe.clicked.connect(
            lambda: self._send_override(False, True, "강제 ON (Fail-safe)")
        )
        btn_on = QPushButton("교차로 구간 ON")
        btn_on.setObjectName("btnOn")
        btn_on.clicked.connect(
            lambda: self._send_override(True, True, "교차로 구간 ON")
        )
        btn_off = QPushButton("비신호 구간 OFF")
        btn_off.setObjectName("btnOff")
        btn_off.clicked.connect(
            lambda: self._send_override(True, False, "비신호 구간 OFF")
        )
        btn_row.addWidget(btn_safe)
        btn_row.addWidget(btn_on)
        btn_row.addWidget(btn_off)
        gate_layout.addLayout(btn_row)

        note = QLabel(
            "※ semantic_map_node 자동 게이팅 활성 시 하트비트로 수동 설정이 덮어씌워질 수 있습니다."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #94a3b8; font-size: 10px;")
        gate_layout.addWidget(note)

        self.lbl_rpc_result = QLabel("최근 제어 응답: 대기 중")
        self.lbl_rpc_result.setStyleSheet("color: #cbd5e1; font-size: 11px;")
        gate_layout.addWidget(self.lbl_rpc_result)
        layout.addWidget(gate_card)

        # 3) Objects tables + management controls
        mgmt_row = QHBoxLayout()
        btn_del_obj = QPushButton("선택 객체 삭제")
        btn_del_obj.clicked.connect(self._on_delete_selected_object)
        btn_clear_objs = QPushButton("맵 객체 초기화")
        btn_clear_objs.clicked.connect(self._on_clear_semantic_objects)
        btn_save_sem = QPushButton("시맨틱 맵 저장")
        btn_save_sem.clicked.connect(self._on_save_semantic_map)
        mgmt_row.addWidget(btn_del_obj)
        mgmt_row.addWidget(btn_clear_objs)
        mgmt_row.addWidget(btn_save_sem)
        layout.addLayout(mgmt_row)

        tabs = QTabWidget()
        self.tbl_confirmed = self._make_table(
            ["ID", "Label", "X(m)", "Y(m)", "Obs", "LiDAR", "Conf", "State"]
        )
        self.tbl_dynamic = self._make_table(["Label", "X(m)", "Y(m)", "Conf"])
        tabs.addTab(self.tbl_confirmed, "확정 객체 (0)")
        tabs.addTab(self.tbl_dynamic, "동적 객체 (0)")
        self._obj_tabs = tabs
        layout.addWidget(tabs, 1)

        # 4) Event log
        log_card = QFrame()
        log_card.setObjectName("card")
        log_layout = QVBoxLayout(log_card)
        log_layout.setContentsMargins(8, 6, 8, 8)
        log_layout.setSpacing(4)
        log_title = QLabel("이벤트 로그")
        log_title.setObjectName("sectionTitle")
        log_layout.addWidget(log_title)
        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumHeight(130)
        self.txt_log.setMaximumBlockCount(200)
        log_layout.addWidget(self.txt_log)
        layout.addWidget(log_card)
        return container

    def _make_table(self, headers: list[str]) -> QTableWidget:
        tbl = QTableWidget(0, len(headers))
        tbl.setHorizontalHeaderLabels(headers)
        tbl.setAlternatingRowColors(True)
        tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        tbl.setSelectionBehavior(QTableWidget.SelectRows)
        tbl.verticalHeader().setVisible(False)
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        tbl.horizontalHeader().setStretchLastSection(True)
        return tbl

    def _append_log(self, text: str) -> None:
        self.txt_log.appendPlainText(text)

    def _send_override(self, known: bool, enable_signal: bool, label: str) -> None:
        if self.bridge is None:
            self.lbl_rpc_result.setText(f"최근 제어 응답: 오프라인 모드 ({label})")
            return
        self.bridge.request_gating_override(known, enable_signal, label)

    def _on_delete_selected_object(self) -> None:
        row = self.tbl_confirmed.currentRow()
        if row < 0:
            self.lbl_rpc_result.setText("최근 제어 응답: 삭제할 확정 객체를 먼저 선택하세요")
            return
        item = self.tbl_confirmed.item(row, 0)
        obj_id = item.text().strip() if item is not None else ""
        if not obj_id:
            return
        if self.bridge is None:
            self.lbl_rpc_result.setText(f"최근 제어 응답: 오프라인 모드 (삭제 {obj_id})")
            return
        self.bridge.request_remove_object(obj_id)

    def _on_clear_semantic_objects(self) -> None:
        if self.bridge is None:
            self.lbl_rpc_result.setText("최근 제어 응답: 오프라인 모드 (맵 초기화)")
            return
        self.bridge.request_map_clear()

    def _on_save_semantic_map(self) -> None:
        if self.bridge is None:
            self.lbl_rpc_result.setText("최근 제어 응답: 오프라인 모드 (시맨틱 맵 저장)")
            return
        self.bridge.request_map_save()

    def _default_maps_dir(self) -> Path:
        candidates = [Path.cwd() / "maps"]
        parents = Path(__file__).resolve().parents
        if len(parents) > 3:
            candidates.append(parents[3] / "maps")
        candidates.append(Path.home() / "maps")
        for candidate in candidates:
            if candidate.is_dir():
                return candidate
        return Path.home()

    def _on_open_yaml_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Nav2 맵 YAML 선택",
            str(self._default_maps_dir()),
            "YAML Files (*.yaml *.yml);;All Files (*)",
        )
        if path:
            self.load_map_yaml(path)

    def load_map_yaml(self, yaml_path: str) -> None:
        try:
            map_img = load_nav2_yaml_map(yaml_path)
        except Exception as exc:
            self._append_log(f"YAML 맵 로드 실패: {exc}")
            return
        self._manual_map_override = True
        self.map_canvas.set_map_image(map_img)
        self.lbl_map_src.setText(f"배경 맵: {map_img.source_label}")
        self._append_log(
            f"YAML 맵 로드 완료: {yaml_path} ({map_img.width}x{map_img.height}, {map_img.resolution:.3f} m/px)"
        )

    def _on_clear_map(self) -> None:
        self._manual_map_override = False
        self.map_canvas.set_map_image(None)
        self.lbl_map_src.setText("배경 맵: 없음")
        self._append_log("배경 맵 초기화됨")

    def _on_save_snapshot(self) -> None:
        if not self._last_semantic_state:
            self._append_log("저장할 시맨틱 맵 스냅샷이 없습니다.")
            return
        default_name = f"semantic_snapshot_{self._last_semantic_state.get('map_id') or 'map'}.json"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "시맨틱 맵 스냅샷 저장",
            str(self._default_maps_dir() / default_name),
            "JSON Files (*.json);;All Files (*)",
        )
        if not path:
            return
        try:
            Path(path).write_text(
                json.dumps(self._last_semantic_state, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            self._append_log(f"스냅샷 저장 완료: {path}")
        except Exception as exc:
            self._append_log(f"스냅샷 저장 실패: {exc}")

    def apply_image_rgb(self, rgb: np.ndarray) -> None:
        qimg = _rgb_array_to_qimage(rgb)
        self._last_pixmap = QPixmap.fromImage(qimg)
        self._render_video_pixmap()

    def _render_video_pixmap(self) -> None:
        if self._last_pixmap is None:
            return
        scaled = self._last_pixmap.scaled(
            self.lbl_video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.lbl_video.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._render_video_pixmap()

    def apply_semantic_state(self, state: dict[str, Any]) -> None:
        self._last_semantic_state = state
        self.map_canvas.set_semantic_state(state)

        map_id = state.get("map_id") or "-"
        mode = "MAPPING" if state.get("mapping_mode") else "DRIVING"
        pose = state.get("robot_pose_map")
        pose_str = (
            f"({pose['x']:.2f}, {pose['y']:.2f}) m"
            if isinstance(pose, dict) and "x" in pose and "y" in pose
            else "-"
        )
        self.lbl_map_info.setText(f"map_id: {map_id}  |  mode: {mode}  |  robot: {pose_str}")

        stats = state.get("stats") or {}
        det_n = stats.get("received_detections", 0)
        skip_d = stats.get("skipped_invalid_depth", 0)
        skip_t = stats.get("skipped_tf_missing", 0)
        l_ok = stats.get("lidar_matched", 0)
        l_no = stats.get("lidar_unmatched", 0)
        self.lbl_stats.setText(
            f"det: {det_n}  |  skip_depth: {skip_d}  |  skip_tf: {skip_t}  |  lidar: {l_ok}/{l_ok + l_no}"
        )

        gc = state.get("gating_command") or {}
        nearest = gc.get("nearest_zone_m")
        nearest_str = f"{float(nearest):.2f} m" if isinstance(nearest, (int, float)) else "-"
        self.lbl_sem_gate.setText(
            f"semantic_map_node: known={gc.get('zone_state_known')}, "
            f"enable={gc.get('enable_signal_detector')}, dist={nearest_str}, "
            f"reason={gc.get('reason', '-')}"
        )

        confirmed = state.get("confirmed_objects", [])
        self._obj_tabs.setTabText(0, f"확정 객체 ({len(confirmed)})")
        self.tbl_confirmed.setRowCount(len(confirmed))
        for row, obj in enumerate(confirmed):
            pos = obj.get("position_m") or {}
            x = pos.get("x", obj.get("x", 0.0))
            y = pos.get("y", obj.get("y", 0.0))
            presence = str(obj.get("presence") or "")
            absent_sec = float(obj.get("absent_sec") or 0.0)
            if presence == "lidar_absent":
                lidar_str = f"ABSENT {absent_sec:.1f}s"
            elif presence == "occluded":
                lidar_str = f"OCCL ({obj.get('lidar_matches', 0)})"
            elif obj.get("lidar_matched"):
                lidar_str = f"YES ({obj.get('lidar_matches', 0)})"
            else:
                lidar_str = "NO"
            vals = [
                str(obj.get("object_id", "")),
                str(obj.get("label", "")),
                f"{float(x):.2f}",
                f"{float(y):.2f}",
                str(obj.get("observations", "")),
                lidar_str,
                f"{float(obj.get('confidence', 0.0)):.2f}",
                str(obj.get("last_state") or "-"),
            ]
            for col, text in enumerate(vals):
                self.tbl_confirmed.setItem(row, col, QTableWidgetItem(text))

        dynamics = state.get("dynamic_objects", [])
        self._obj_tabs.setTabText(1, f"동적 객체 ({len(dynamics)})")
        self.tbl_dynamic.setRowCount(len(dynamics))
        for row, dobj in enumerate(dynamics):
            pos = dobj.get("position_m") or {}
            x = pos.get("x", dobj.get("x", 0.0))
            y = pos.get("y", dobj.get("y", 0.0))
            vals = [
                str(dobj.get("label", "")),
                f"{float(x):.2f}",
                f"{float(y):.2f}",
                f"{float(dobj.get('confidence', 0.0)):.2f}",
            ]
            for col, text in enumerate(vals):
                self.tbl_dynamic.setItem(row, col, QTableWidgetItem(text))

    def apply_gating_status(self, yolo_params: dict[str, Any] | None, connected: bool) -> None:
        if not connected or yolo_params is None:
            self.lbl_gate_banner.setText("연결 대기")
            self.lbl_gate_banner.setStyleSheet(
                "background-color: #334155; color: #f8fafc; font-size: 14px; "
                "font-weight: bold; padding: 8px; border-radius: 5px;"
            )
            self.lbl_yolo_params.setText("yolo_node: 미연결")
            return

        known = bool(yolo_params.get("zone_state_known"))
        enabled = bool(yolo_params.get("enable_signal_detector"))
        timeout_sec = float(yolo_params.get("zone_state_timeout_sec", 0.0))
        self.lbl_yolo_params.setText(
            f"yolo_node: known={known}, enable_signal={enabled}, timeout={timeout_sec:.1f}s"
        )
        if not known:
            self.lbl_gate_banner.setText("ON - Fail-safe (구간 미확정)")
            bg = "#b45309"
        elif enabled:
            self.lbl_gate_banner.setText("ON - Inside Zone (신호등 검출 중)")
            bg = "#15803d"
        else:
            self.lbl_gate_banner.setText("OFF - Outside Zone (신호등 엔진 절전)")
            bg = "#1d4ed8"
        self.lbl_gate_banner.setStyleSheet(
            f"background-color: {bg}; color: #ffffff; font-size: 14px; "
            "font-weight: bold; padding: 8px; border-radius: 5px;"
        )

    def _refresh_from_bridge(self) -> None:
        if self.bridge is None:
            return
        snap = self.bridge.get_snapshot()

        if snap["image_connected"]:
            self.lbl_cam_hz.setText(f"카메라/YOLO: {snap['image_hz']:.1f} FPS")
            self.lbl_cam_hz.setStyleSheet(
                "background-color: #064e3b; border: 1px solid #10b981; border-radius: 4px; padding: 3px 8px; color: #d1fae5; font-size: 11px;"
            )
        else:
            self.lbl_cam_hz.setText("카메라/YOLO: 대기")
            self.lbl_cam_hz.setStyleSheet("")

        if snap["semantic_connected"]:
            self.lbl_sem_hz.setText(f"시맨틱 맵: {snap['semantic_hz']:.1f} Hz")
            self.lbl_sem_hz.setStyleSheet(
                "background-color: #064e3b; border: 1px solid #10b981; border-radius: 4px; padding: 3px 8px; color: #d1fae5; font-size: 11px;"
            )
        else:
            self.lbl_sem_hz.setText("시맨틱 맵: 대기")
            self.lbl_sem_hz.setStyleSheet("")

        fixed = snap["fixed_frame"]
        self.map_canvas.set_fixed_frame(fixed)
        self.map_canvas.set_robot_pose(snap["robot_tf_pose"])
        base_ok = snap["robot_tf_ok"]
        scan_tf_ok = snap["scan_tf_ok"]
        self.lbl_fixed_frame.setText(f"Fixed: {fixed}")
        if base_ok and scan_tf_ok:
            self.lbl_fixed_frame.setStyleSheet(
                "background-color: #064e3b; border: 1px solid #10b981; border-radius: 4px; padding: 3px 8px; color: #d1fae5; font-size: 11px;"
            )
        else:
            self.lbl_fixed_frame.setStyleSheet(
                "background-color: #78350f; border: 1px solid #f59e0b; border-radius: 4px; padding: 3px 8px; color: #fef3c7; font-size: 11px;"
            )
        self.lbl_tf_status.setText(
            f"Fixed Frame: {fixed}  |  TF {fixed}→base: {'OK' if base_ok else 'MISSING'}  |  "
            f"{fixed}→laser: {'OK' if scan_tf_ok else 'MISSING'}"
        )

        if snap["scan_connected"]:
            if scan_tf_ok:
                self.lbl_scan_hz.setText(f"LiDAR: {snap['scan_hz']:.1f} Hz")
                self.lbl_scan_hz.setStyleSheet(
                    "background-color: #064e3b; border: 1px solid #10b981; border-radius: 4px; padding: 3px 8px; color: #d1fae5; font-size: 11px;"
                )
            else:
                self.lbl_scan_hz.setText(f"LiDAR: {snap['scan_hz']:.1f} Hz (TF 없음)")
                self.lbl_scan_hz.setStyleSheet(
                    "background-color: #78350f; border: 1px solid #f59e0b; border-radius: 4px; padding: 3px 8px; color: #fef3c7; font-size: 11px;"
                )
        else:
            self.lbl_scan_hz.setText("LiDAR: 대기")
            self.lbl_scan_hz.setStyleSheet("")

        self.map_canvas.set_scan_points(snap["scan_points"] if scan_tf_ok else None)

        if snap["image_rgb"] is not None:
            self.apply_image_rgb(snap["image_rgb"])

        if snap["semantic_state"] is not None:
            self.apply_semantic_state(snap["semantic_state"])

        if (
            not self._manual_map_override
            and snap["map_image"] is not None
            and snap["map_seq"] != self._last_map_seq
        ):
            self._last_map_seq = snap["map_seq"]
            self.map_canvas.set_map_image(snap["map_image"])
            self.lbl_map_src.setText(f"배경 맵: {snap['map_image'].source_label}")

        self.apply_gating_status(snap["yolo_params"], snap["yolo_connected"])
        self.lbl_rpc_result.setText(f"최근 제어 응답: {snap['last_rpc_msg']}")

        for ev in snap["events"]:
            self._append_log(ev)

    def closeEvent(self, event) -> None:
        self._ui_timer.stop()
        super().closeEvent(event)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI-Vision PyQt5 ROS 2 monitor UI")
    parser.add_argument("--image-topic", default="/perception/annotated_image")
    parser.add_argument("--objects-topic", default="/semantic_map/objects")
    parser.add_argument("--map-topic", default="/map")
    parser.add_argument("--scan-topic", default="/scan")
    parser.add_argument("--fixed-frame", "--map-frame", dest="fixed_frame", default="map")
    parser.add_argument("--base-frame", default="base_link")
    parser.add_argument("--yolo-node", default="/yolo_perception")
    parser.add_argument("--semantic-node", default="/semantic_map_node")
    parser.add_argument("--map-yaml", default="")
    parser.add_argument("--enter-radius", type=float, default=2.0)
    parser.add_argument("--exit-radius", type=float, default=2.4)
    return parser.parse_args(argv)


def main(args: list[str] | None = None) -> int:
    raw_args = sys.argv if args is None else ["monitor_ui", *args]
    clean_args = remove_ros_args(raw_args)[1:]
    opts = _parse_args(clean_args)

    rclpy.init(args=args)
    bridge = MonitorRosBridge(
        image_topic=opts.image_topic,
        objects_topic=opts.objects_topic,
        map_topic=opts.map_topic,
        scan_topic=opts.scan_topic,
        fixed_frame=opts.fixed_frame,
        base_frame=opts.base_frame,
        yolo_node_name=opts.yolo_node,
        semantic_node_name=opts.semantic_node,
    )
    bridge.start_background_spin()

    app = QApplication([raw_args[0]])
    _configure_ui_font(app)
    window = MonitorWindow(
        bridge=bridge,
        enter_radius_m=opts.enter_radius,
        exit_radius_m=opts.exit_radius,
        initial_map_yaml=opts.map_yaml or None,
    )
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    window.show()

    # Periodic no-op timer lets Python process SIGINT promptly inside Qt event loop
    sig_timer = QTimer()
    sig_timer.setInterval(200)
    sig_timer.timeout.connect(lambda: None)
    sig_timer.start()

    try:
        return int(app.exec_())
    finally:
        sig_timer.stop()
        bridge.stop()
        bridge.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
