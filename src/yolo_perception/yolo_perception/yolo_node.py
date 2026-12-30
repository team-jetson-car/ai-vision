import math
from pathlib import Path

import message_filters
import numpy as np
import rclpy
import torch
from cv_bridge import CvBridge, CvBridgeError
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from .detector import (
    DEFAULT_SIGNAL_CLASSES,
    DEFAULT_SIGNAL_CLASS_NAMES,
    DualEngineDetector,
    SignalGatingState,
    load_yolo_model,
)
from .overlay import OverlayBox, draw_overlay


def sample_depth_m(
    depth_image: np.ndarray, encoding: str, center_x: float, center_y: float
) -> float | None:
    if encoding not in ("16UC1", "32FC1"):
        raise ValueError(f"Unsupported depth encoding: {encoding}")

    x = int(round(center_x))
    y = int(round(center_y))
    height, width = depth_image.shape[:2]
    x_min = max(0, x - 2)
    x_max = min(width, x + 3)
    y_min = max(0, y - 2)
    y_max = min(height, y + 3)
    region = depth_image[y_min:y_max, x_min:x_max]

    if encoding == "16UC1":
        valid_depths = region[region > 0].astype(np.float32) / 1000.0
    else:
        values = region.astype(np.float32, copy=False)
        valid_depths = values[np.isfinite(values) & (values > 0)]

    if valid_depths.size == 0:
        return None
    return float(np.median(valid_depths))


def _clean_str_list(values) -> tuple[str, ...]:
    if not values:
        return ()
    return tuple(str(v).strip() for v in values if str(v).strip())


class YoloPerceptionNode(Node):
    def __init__(self) -> None:
        super().__init__("yolo_perception")

        # Existing single-model parameters (defaults preserved for full compatibility)
        self.declare_parameter("image_topic", "/camera/camera/color/image_raw")
        self.declare_parameter(
            "depth_topic", "/camera/camera/aligned_depth_to_color/image_raw"
        )
        self.declare_parameter(
            "camera_info_topic", "/camera/camera/aligned_depth_to_color/camera_info"
        )
        self.declare_parameter(
            "model_path", str(Path.home() / "yolo_venv" / "yolo11n.pt")
        )
        self.declare_parameter("confidence_threshold", 0.25)
        self.declare_parameter("device", "0")
        self.declare_parameter("sync_slop", 0.1)
        self.declare_parameter("annotated_image_topic", "/perception/annotated_image")
        self.declare_parameter("detections_topic", "/perception/detections")

        # Optional 1-process 2-engine & strict Fail-safe (Option B) gating parameters
        self.declare_parameter("signal_model_path", "")
        self.declare_parameter("enable_signal_detector", True)
        self.declare_parameter("zone_state_known", False)
        self.declare_parameter("zone_state_timeout_sec", 0.0)
        self.declare_parameter("imgsz", 640)
        self.declare_parameter("primary_confidence_threshold", -1.0)
        self.declare_parameter("signal_confidence_threshold", -1.0)
        self.declare_parameter("primary_classes", [""])
        self.declare_parameter("primary_exclude_classes", ["__auto__"])
        self.declare_parameter("signal_classes", list(DEFAULT_SIGNAL_CLASSES))
        self.declare_parameter("primary_class_names", [""])
        self.declare_parameter("signal_class_names", list(DEFAULT_SIGNAL_CLASS_NAMES))

        image_topic = str(self.get_parameter("image_topic").value)
        depth_topic = str(self.get_parameter("depth_topic").value)
        camera_info_topic = str(self.get_parameter("camera_info_topic").value)
        model_path = Path(str(self.get_parameter("model_path").value)).expanduser()
        signal_model_raw = str(self.get_parameter("signal_model_path").value).strip()
        signal_model_path = Path(signal_model_raw).expanduser() if signal_model_raw else None

        self.confidence_threshold = float(
            self.get_parameter("confidence_threshold").value
        )
        primary_conf_raw = float(
            self.get_parameter("primary_confidence_threshold").value
        )
        signal_conf_raw = float(
            self.get_parameter("signal_confidence_threshold").value
        )
        primary_conf = self.confidence_threshold if primary_conf_raw < 0.0 else primary_conf_raw
        signal_conf = self.confidence_threshold if signal_conf_raw < 0.0 else signal_conf_raw

        self.device = str(self.get_parameter("device").value)
        imgsz = int(self.get_parameter("imgsz").value)
        sync_slop = float(self.get_parameter("sync_slop").value)
        annotated_image_topic = str(
            self.get_parameter("annotated_image_topic").value
        )
        detections_topic = str(self.get_parameter("detections_topic").value)
        primary_classes = _clean_str_list(self.get_parameter("primary_classes").value)
        primary_exclude_raw = _clean_str_list(
            self.get_parameter("primary_exclude_classes").value
        )
        primary_exclude_classes = (
            None if primary_exclude_raw == ("__auto__",) else primary_exclude_raw
        )
        signal_classes = _clean_str_list(self.get_parameter("signal_classes").value)
        primary_class_names = _clean_str_list(self.get_parameter("primary_class_names").value)
        signal_class_names = _clean_str_list(self.get_parameter("signal_class_names").value)

        init_enable = bool(self.get_parameter("enable_signal_detector").value)
        init_known = bool(self.get_parameter("zone_state_known").value)
        init_timeout = float(self.get_parameter("zone_state_timeout_sec").value)

        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0")
        if not 0.0 <= primary_conf <= 1.0:
            raise ValueError("primary_confidence_threshold must be between 0.0 and 1.0")
        if not 0.0 <= signal_conf <= 1.0:
            raise ValueError("signal_confidence_threshold must be between 0.0 and 1.0")
        if sync_slop <= 0.0:
            raise ValueError("sync_slop must be greater than 0.0")
        if imgsz <= 0:
            raise ValueError("imgsz must be greater than 0")
        if init_timeout < 0.0:
            raise ValueError("zone_state_timeout_sec must be >= 0.0")
        if not model_path.is_file():
            raise FileNotFoundError(f"YOLO model file does not exist: {model_path}")
        if signal_model_path is not None and not signal_model_path.is_file():
            raise FileNotFoundError(f"Signal YOLO model file does not exist: {signal_model_path}")
        if self.device != "cpu" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but torch.cuda.is_available() is false"
            )

        self.gating = SignalGatingState(
            zone_state_known=init_known,
            enable_signal_detector=init_enable,
            zone_state_timeout_sec=init_timeout,
        )
        self._syncing_params = False
        self._pending_param_sync = False
        if not init_known and not init_enable:
            self.get_logger().warning(
                "zone_state_known is False at startup; forcing enable_signal_detector=True (Fail-safe)"
            )
            self._pending_param_sync = True

        self.bridge = CvBridge()
        # Load primary (and optional signal) model ONCE at startup; never reload on ON/OFF toggle
        primary_model = load_yolo_model(model_path)
        signal_model = load_yolo_model(signal_model_path) if signal_model_path is not None else None
        self.detector = DualEngineDetector(
            primary_model,
            signal_model,
            device=self.device,
            imgsz=imgsz,
            primary_conf=primary_conf,
            signal_conf=signal_conf,
            primary_classes=primary_classes,
            primary_exclude_classes=primary_exclude_classes,
            signal_classes=signal_classes,
            primary_class_names=primary_class_names,
            signal_class_names=signal_class_names,
            primary_is_engine=model_path.suffix.lower() == ".engine",
            signal_is_engine=(
                signal_model_path.suffix.lower() == ".engine"
                if signal_model_path is not None
                else False
            ),
        )

        self.intrinsics: tuple[float, float, float, float] | None = None
        self._warned_missing_camera_info = False
        self._reported_depth_encodings: set[str] = set()

        self.add_on_set_parameters_callback(self._on_parameters)
        self._gating_timer = self.create_timer(0.2, self._gating_timer_callback)

        image_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.image_publisher = self.create_publisher(
            Image, annotated_image_topic, image_qos
        )
        self.detections_publisher = self.create_publisher(
            Detection2DArray, detections_topic, 10
        )
        self.camera_info_subscription = self.create_subscription(
            CameraInfo, camera_info_topic, self.camera_info_callback, 10
        )
        self.color_subscriber = message_filters.Subscriber(
            self, Image, image_topic, qos_profile=image_qos
        )
        self.depth_subscriber = message_filters.Subscriber(
            self, Image, depth_topic, qos_profile=image_qos
        )
        self.image_synchronizer = message_filters.ApproximateTimeSynchronizer(
            [self.color_subscriber, self.depth_subscriber],
            queue_size=5,
            slop=sync_slop,
        )
        self.image_synchronizer.registerCallback(self.image_callback)

        mode_desc = (
            f"dual-engine (primary={model_path}, signal={signal_model_path}, "
            f"zone_state_known={self.gating.zone_state_known}, "
            f"enable_signal_detector={self.gating.enable_signal_detector}, "
            f"timeout={self.gating.zone_state_timeout_sec}s)"
            if self.detector.is_dual_mode
            else f"single-model ({model_path})"
        )
        self.get_logger().info(
            f"Loaded {mode_desc} on {self.device}; synchronizing "
            f"{image_topic} with {depth_topic} and publishing "
            f"{annotated_image_topic}, {detections_topic}"
        )

    def _on_parameters(self, params: list[Parameter]) -> SetParametersResult:
        if self._syncing_params:
            return SetParametersResult(successful=True)

        zone_known = None
        enable_signal = None
        timeout_sec = None
        for p in params:
            if p.name == "zone_state_known":
                if p.type_ != Parameter.Type.BOOL:
                    return SetParametersResult(
                        successful=False, reason="zone_state_known must be bool"
                    )
                zone_known = bool(p.value)
            elif p.name == "enable_signal_detector":
                if p.type_ != Parameter.Type.BOOL:
                    return SetParametersResult(
                        successful=False, reason="enable_signal_detector must be bool"
                    )
                enable_signal = bool(p.value)
            elif p.name == "zone_state_timeout_sec":
                if p.type_ not in (Parameter.Type.DOUBLE, Parameter.Type.INTEGER):
                    return SetParametersResult(
                        successful=False, reason="zone_state_timeout_sec must be numeric"
                    )
                timeout_sec = float(p.value)

        if zone_known is None and enable_signal is None and timeout_sec is None:
            return SetParametersResult(successful=True)

        accepted, reason, auto_reverted = self.gating.apply_update(
            zone_state_known=zone_known,
            enable_signal_detector=enable_signal,
            zone_state_timeout_sec=timeout_sec,
        )
        if not accepted:
            self.get_logger().warning(reason)
            return SetParametersResult(successful=False, reason=reason)
        if auto_reverted:
            self.get_logger().warning(
                "Zone certainty lost; auto-reverted enable_signal_detector=True (Fail-safe)"
            )
            self._pending_param_sync = True
        return SetParametersResult(successful=True)

    def _sync_gating_params_if_needed(self) -> None:
        if not self._pending_param_sync or self._syncing_params:
            return
        self._pending_param_sync = False
        self._syncing_params = True
        try:
            self.set_parameters(
                [
                    Parameter(
                        "zone_state_known",
                        Parameter.Type.BOOL,
                        self.gating.zone_state_known,
                    ),
                    Parameter(
                        "enable_signal_detector",
                        Parameter.Type.BOOL,
                        self.gating.enable_signal_detector,
                    ),
                ]
            )
        finally:
            self._syncing_params = False

    def _gating_timer_callback(self) -> None:
        if self.gating.check_timeout():
            self.get_logger().warning(
                "zone_state_known heartbeat timed out; reverting to zone_state_known=False, enable_signal_detector=True"
            )
            self._pending_param_sync = True
        self._sync_gating_params_if_needed()

    def camera_info_callback(self, message: CameraInfo) -> None:
        fx = float(message.k[0])
        fy = float(message.k[4])
        if fx <= 0.0 or fy <= 0.0:
            self.get_logger().error("Camera info contains invalid focal lengths")
            return
        self.intrinsics = (fx, fy, float(message.k[2]), float(message.k[5]))

    def image_callback(self, image_message: Image, depth_message: Image) -> None:
        try:
            image = self.bridge.imgmsg_to_cv2(
                image_message, desired_encoding="bgr8"
            )
            depth_image = self.bridge.imgmsg_to_cv2(
                depth_message, desired_encoding="passthrough"
            )
        except CvBridgeError as error:
            self.get_logger().error(f"Could not convert camera frame: {error}")
            return

        if depth_message.encoding not in ("16UC1", "32FC1"):
            if depth_message.encoding not in self._reported_depth_encodings:
                self.get_logger().error(
                    f"Unsupported depth encoding: {depth_message.encoding}"
                )
                self._reported_depth_encodings.add(depth_message.encoding)
            return
        if depth_image.shape[:2] != image.shape[:2]:
            self.get_logger().error(
                "Color and aligned depth image dimensions do not match"
            )
            return
        if self.intrinsics is None and not self._warned_missing_camera_info:
            self.get_logger().warning(
                "Waiting for aligned depth camera info; 3D positions are unavailable"
            )
            self._warned_missing_camera_info = True

        run_signal, timed_out = self.gating.should_run_signal(self.detector.is_dual_mode)
        if timed_out:
            self.get_logger().warning(
                "zone_state_known expired before inference; running signal detector (Fail-safe)"
            )
            self._pending_param_sync = True
        self._sync_gating_params_if_needed()

        raw_detections, _primary_ms, _signal_ms = self.detector.predict(
            image, run_signal=run_signal
        )

        # Fresh per-frame containers guarantee zero stale detections after OFF transition
        detections_message = Detection2DArray()
        detections_message.header = image_message.header
        overlay_boxes = []
        for det in raw_detections:
            x_min, y_min, x_max, y_max = det.bounds
            center_x = (x_min + x_max) / 2.0
            center_y = (y_min + y_max) / 2.0
            depth_m = sample_depth_m(
                depth_image, depth_message.encoding, center_x, center_y
            )

            detection = Detection2D()
            detection.header = image_message.header
            detection.bbox.center.position.x = center_x
            detection.bbox.center.position.y = center_y
            detection.bbox.size_x = x_max - x_min
            detection.bbox.size_y = y_max - y_min

            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = det.class_name
            hypothesis.hypothesis.score = det.confidence
            distance_m = None
            if depth_m is not None and self.intrinsics is not None:
                fx, fy, cx, cy = self.intrinsics
                position_x = (center_x - cx) * depth_m / fx
                position_y = (center_y - cy) * depth_m / fy
                hypothesis.pose.pose.position.x = position_x
                hypothesis.pose.pose.position.y = position_y
                hypothesis.pose.pose.position.z = depth_m
                distance_m = math.sqrt(
                    position_x**2 + position_y**2 + depth_m**2
                )

            detection.results.append(hypothesis)
            detections_message.detections.append(detection)
            overlay_boxes.append(
                OverlayBox(det.bounds, det.class_name, det.confidence, distance_m)
            )

        annotated = draw_overlay(image, overlay_boxes)
        annotated_image = self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
        annotated_image.header = image_message.header

        self.detections_publisher.publish(detections_message)
        self.image_publisher.publish(annotated_image)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = YoloPerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
