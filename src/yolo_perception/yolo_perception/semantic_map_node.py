"""TF2 + LiDAR/D435 fused 2D semantic map labeling & auto signal-zone gating node."""

import json
import math
from pathlib import Path
import time

from geometry_msgs.msg import TransformStamped
from rcl_interfaces.msg import SetParametersResult
from rcl_interfaces.srv import SetParameters
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformException, TransformListener
from vision_msgs.msg import Detection2DArray
from visualization_msgs.msg import Marker, MarkerArray

from .semantic_map import (
    DEFAULT_ALLOWED_STATIC_CLASSES,
    SemanticMapStore,
    ZoneGateDecider,
    check_lidar_presence,
    is_valid_depth_point,
    match_lidar_range,
)


def _rpy_to_quaternion(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def _rotate_vector_by_quat(
    v: tuple[float, float, float], q: tuple[float, float, float, float]
) -> tuple[float, float, float]:
    vx, vy, vz = v
    qx, qy, qz, qw = q
    # t = 2 * cross(q.xyz, v)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


def _transform_point(
    pt: tuple[float, float, float], tf_msg: TransformStamped
) -> tuple[float, float, float]:
    r = tf_msg.transform.rotation
    t = tf_msg.transform.translation
    rx, ry, rz = _rotate_vector_by_quat(pt, (r.x, r.y, r.z, r.w))
    return rx + t.x, ry + t.y, rz + t.z


class SemanticMapNode(Node):
    def __init__(self) -> None:
        super().__init__("semantic_map_node")

        self.declare_parameter("map_id", "classroom")
        self.declare_parameter("mapping_mode", True)
        self.declare_parameter("semantic_map_file", "")
        self.declare_parameter("detections_topic", "/perception/detections")
        self.declare_parameter("scan_topic", "/scan")
        self.declare_parameter("objects_topic", "/semantic_map/objects")
        self.declare_parameter("markers_topic", "/semantic_map/markers")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("laser_frame", "laser")
        self.declare_parameter("camera_frame", "camera_link")
        self.declare_parameter("publish_camera_tf", True)
        # Provisional mounting offset (update x,y,z,r,p,y once chassis basket is mounted)
        self.declare_parameter("camera_xyz", [0.12, 0.0, 0.14])
        self.declare_parameter("camera_rpy", [0.0, 0.0, 0.0])
        self.declare_parameter("merge_radius_m", 0.60)
        self.declare_parameter("min_observations", 3)
        self.declare_parameter("dynamic_ttl_sec", 1.5)
        self.declare_parameter("min_depth_m", 0.15)
        self.declare_parameter("max_depth_m", 8.0)
        self.declare_parameter("lidar_angle_window_deg", 3.0)
        self.declare_parameter("lidar_max_diff_m", 0.35)
        self.declare_parameter("lidar_clear_margin_m", 0.35)
        self.declare_parameter("lidar_absent_ttl_sec", 4.0)
        self.declare_parameter("allowed_static_classes", list(DEFAULT_ALLOWED_STATIC_CLASSES))
        self.declare_parameter("min_static_confidence", 0.40)
        self.declare_parameter("remove_object_id", "")
        self.declare_parameter("enable_auto_gating", True)
        self.declare_parameter("yolo_node_name", "/yolo_perception")
        self.declare_parameter("zone_enter_radius_m", 2.0)
        self.declare_parameter("zone_exit_radius_m", 2.4)
        self.declare_parameter("gating_heartbeat_sec", 1.0)
        self.declare_parameter("autosave_interval_sec", 0.0)

        self.map_id = str(self.get_parameter("map_id").value)
        self.mapping_mode = bool(self.get_parameter("mapping_mode").value)
        map_file_raw = str(self.get_parameter("semantic_map_file").value).strip()
        self.semantic_map_file = Path(map_file_raw).expanduser() if map_file_raw else None
        self.map_frame = str(self.get_parameter("map_frame").value)
        self.base_frame = str(self.get_parameter("base_frame").value)
        self.laser_frame = str(self.get_parameter("laser_frame").value)
        self.camera_frame = str(self.get_parameter("camera_frame").value)
        self.min_depth_m = float(self.get_parameter("min_depth_m").value)
        self.max_depth_m = float(self.get_parameter("max_depth_m").value)
        self.lidar_angle_window_deg = float(self.get_parameter("lidar_angle_window_deg").value)
        self.lidar_max_diff_m = float(self.get_parameter("lidar_max_diff_m").value)
        self.lidar_clear_margin_m = float(self.get_parameter("lidar_clear_margin_m").value)
        self.lidar_absent_ttl_sec = float(self.get_parameter("lidar_absent_ttl_sec").value)
        allowed_raw = self.get_parameter("allowed_static_classes").value
        allowed_static = [str(v).strip() for v in (allowed_raw or []) if str(v).strip()]
        min_static_conf = float(self.get_parameter("min_static_confidence").value)
        self.enable_auto_gating = bool(self.get_parameter("enable_auto_gating").value)
        self.gating_heartbeat_sec = float(self.get_parameter("gating_heartbeat_sec").value)
        self.autosave_interval_sec = float(self.get_parameter("autosave_interval_sec").value)

        self.store = SemanticMapStore(
            map_id=self.map_id,
            merge_radius_m=float(self.get_parameter("merge_radius_m").value),
            min_observations=int(self.get_parameter("min_observations").value),
            dynamic_ttl_sec=float(self.get_parameter("dynamic_ttl_sec").value),
            allowed_static_classes=allowed_static,
            min_static_confidence=min_static_conf,
        )
        self.gate_decider = ZoneGateDecider(
            enter_radius_m=float(self.get_parameter("zone_enter_radius_m").value),
            exit_radius_m=float(self.get_parameter("zone_exit_radius_m").value),
        )

        if self.semantic_map_file is not None and self.semantic_map_file.is_file():
            ok, msg = self.store.load(self.semantic_map_file, expected_map_id=self.map_id)
            if ok:
                self.get_logger().info(f"Semantic map loaded: {msg}")
            else:
                self.get_logger().warning(f"Semantic map load skipped: {msg}")

        self.tf_buffer = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.static_broadcaster = StaticTransformBroadcaster(self)

        if bool(self.get_parameter("publish_camera_tf").value):
            xyz = [float(v) for v in self.get_parameter("camera_xyz").value]
            rpy = [float(v) for v in self.get_parameter("camera_rpy").value]
            self._publish_static_camera_tf(xyz, rpy)

        self.latest_scan: LaserScan | None = None
        self.stats = {
            "received_detections": 0,
            "skipped_invalid_depth": 0,
            "skipped_tf_missing": 0,
            "skipped_filtered": 0,
            "lidar_matched": 0,
            "lidar_unmatched": 0,
            "lidar_removed": 0,
        }
        self._last_sent_gate: tuple[bool, bool] | None = None
        self._last_gate_sent_t = 0.0
        self._last_autosave_t = time.monotonic()
        self._last_decision_dict = {
            "zone_state_known": False,
            "enable_signal_detector": True,
            "nearest_zone_m": None,
            "reason": "initializing",
        }

        self.create_subscription(
            LaserScan,
            str(self.get_parameter("scan_topic").value),
            self._on_scan,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Detection2DArray,
            str(self.get_parameter("detections_topic").value),
            self._on_detections,
            10,
        )
        self.pub_objects = self.create_publisher(
            String, str(self.get_parameter("objects_topic").value), 10
        )
        self.pub_markers = self.create_publisher(
            MarkerArray, str(self.get_parameter("markers_topic").value), 10
        )
        yolo_node = str(self.get_parameter("yolo_node_name").value).rstrip("/")
        self.cli_set_params = self.create_client(SetParameters, f"{yolo_node}/set_parameters")
        self.create_service(Trigger, "/semantic_map/clear", self._on_clear_service)
        self.create_service(Trigger, "/semantic_map/save", self._on_save_service)
        self.add_on_set_parameters_callback(self._on_parameters)
        self.create_timer(0.5, self._on_timer)

        self.get_logger().info(
            f"semantic_map_node started (map_id={self.map_id}, mapping_mode={self.mapping_mode}, "
            f"auto_gating={self.enable_auto_gating})"
        )

    def _publish_static_camera_tf(self, xyz: list[float], rpy: list[float]) -> None:
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.base_frame
        t.child_frame_id = self.camera_frame
        t.transform.translation.x = xyz[0]
        t.transform.translation.y = xyz[1]
        t.transform.translation.z = xyz[2]
        qx, qy, qz, qw = _rpy_to_quaternion(rpy[0], rpy[1], rpy[2])
        t.transform.rotation.x = qx
        t.transform.rotation.y = qy
        t.transform.rotation.z = qz
        t.transform.rotation.w = qw
        self.static_broadcaster.sendTransform(t)
        self.get_logger().info(
            f"Published static TF {self.base_frame} -> {self.camera_frame} "
            f"xyz={xyz} rpy={rpy} (provisional mounting offset)"
        )

    def _on_scan(self, msg: LaserScan) -> None:
        self.latest_scan = msg

    def _lookup_tf(self, target_frame: str, source_frame: str, stamp) -> TransformStamped | None:
        if not source_frame:
            return None
        try:
            return self.tf_buffer.lookup_transform(
                target_frame,
                source_frame,
                Time.from_msg(stamp),
                timeout=Duration(seconds=0.0),
            )
        except TransformException:
            pass
        try:
            return self.tf_buffer.lookup_transform(
                target_frame,
                source_frame,
                Time(),
                timeout=Duration(seconds=0.0),
            )
        except TransformException:
            return None

    def _on_detections(self, msg: Detection2DArray) -> None:
        source_frame = msg.header.frame_id
        now = time.monotonic()
        tf_map = self._lookup_tf(self.map_frame, source_frame, msg.header.stamp)
        tf_laser = self._lookup_tf(self.laser_frame, source_frame, msg.header.stamp)

        for det in msg.detections:
            if not det.results:
                continue
            self.stats["received_detections"] += 1
            res = det.results[0]
            pos = res.pose.pose.position
            if not is_valid_depth_point(
                pos.x, pos.y, pos.z, min_z=self.min_depth_m, max_z=self.max_depth_m
            ):
                self.stats["skipped_invalid_depth"] += 1
                continue
            if tf_map is None:
                self.stats["skipped_tf_missing"] += 1
                continue

            mx, my, mz = _transform_point((pos.x, pos.y, pos.z), tf_map)
            lidar_matched = False
            if tf_laser is not None and self.latest_scan is not None:
                lx, ly, _ = _transform_point((pos.x, pos.y, pos.z), tf_laser)
                lidar_matched, _, _ = match_lidar_range(
                    lx,
                    ly,
                    self.latest_scan.ranges,
                    self.latest_scan.angle_min,
                    self.latest_scan.angle_increment,
                    range_min=self.latest_scan.range_min,
                    range_max=self.latest_scan.range_max,
                    angle_window_deg=self.lidar_angle_window_deg,
                    max_diff_m=self.lidar_max_diff_m,
                )
            added = self.store.add_observation(
                raw_class=res.hypothesis.class_id,
                map_x=mx,
                map_y=my,
                map_z=mz,
                confidence=float(res.hypothesis.score),
                timestamp=now,
                lidar_matched=lidar_matched,
            )
            if added is None:
                self.stats["skipped_filtered"] += 1
                continue
            if lidar_matched:
                self.stats["lidar_matched"] += 1
            else:
                self.stats["lidar_unmatched"] += 1

    def _get_robot_xy(self) -> tuple[float, float] | None:
        try:
            tf_msg = self.tf_buffer.lookup_transform(
                self.map_frame, self.base_frame, Time(), timeout=Duration(seconds=0.02)
            )
            t = tf_msg.transform.translation
            return float(t.x), float(t.y)
        except TransformException:
            return None

    def _send_gating(self, known: bool, enable: bool) -> None:
        if not self.cli_set_params.service_is_ready():
            return
        req = SetParameters.Request()
        req.parameters = [
            Parameter("zone_state_known", Parameter.Type.BOOL, known).to_parameter_msg(),
            Parameter(
                "enable_signal_detector", Parameter.Type.BOOL, enable if known else True
            ).to_parameter_msg(),
        ]
        self.cli_set_params.call_async(req)
        self._last_sent_gate = (known, enable)
        self._last_gate_sent_t = time.monotonic()

    def _publish_markers(self, now_msg) -> None:
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)

        mid = 1
        for obj in self.store.confirmed_objects():
            m = Marker()
            m.header.frame_id = self.map_frame
            m.header.stamp = now_msg
            m.ns = "semantic_static"
            m.id = mid
            mid += 1
            m.type = Marker.SPHERE if obj.label == "traffic_light" else Marker.CUBE
            m.action = Marker.ADD
            m.pose.position.x = obj.x
            m.pose.position.y = obj.y
            m.pose.position.z = max(0.15, obj.z)
            m.pose.orientation.w = 1.0
            m.scale.x = 0.25
            m.scale.y = 0.25
            m.scale.z = 0.25
            m.color.a = 0.9
            if obj.label == "traffic_light":
                if obj.last_state == "RED":
                    m.color.r, m.color.g, m.color.b = 1.0, 0.2, 0.2
                elif obj.last_state == "YELLOW":
                    m.color.r, m.color.g, m.color.b = 1.0, 0.85, 0.1
                else:
                    m.color.r, m.color.g, m.color.b = 0.2, 0.9, 0.3
            else:
                m.color.r, m.color.g, m.color.b = 0.25, 0.65, 1.0
            arr.markers.append(m)

            txt = Marker()
            txt.header = m.header
            txt.ns = "semantic_labels"
            txt.id = mid
            mid += 1
            txt.type = Marker.TEXT_VIEW_FACING
            txt.action = Marker.ADD
            txt.pose.position.x = obj.x
            txt.pose.position.y = obj.y
            txt.pose.position.z = max(0.45, obj.z + 0.3)
            txt.pose.orientation.w = 1.0
            txt.scale.z = 0.18
            txt.color.r, txt.color.g, txt.color.b, txt.color.a = 1.0, 1.0, 1.0, 1.0
            state_suffix = f" ({obj.last_state})" if obj.last_state else ""
            txt.text = f"{obj.object_id}{state_suffix}"
            arr.markers.append(txt)

            if obj.label == "traffic_light":
                zone = Marker()
                zone.header = m.header
                zone.ns = "signal_zones"
                zone.id = mid
                mid += 1
                zone.type = Marker.CYLINDER
                zone.action = Marker.ADD
                zone.pose.position.x = obj.x
                zone.pose.position.y = obj.y
                zone.pose.position.z = 0.02
                zone.pose.orientation.w = 1.0
                d = self.gate_decider.enter_radius_m * 2.0
                zone.scale.x = d
                zone.scale.y = d
                zone.scale.z = 0.02
                zone.color.r, zone.color.g, zone.color.b, zone.color.a = 1.0, 0.6, 0.1, 0.18
                arr.markers.append(zone)

        for dobj in self.store.dynamic_objects:
            dm = Marker()
            dm.header.frame_id = self.map_frame
            dm.header.stamp = now_msg
            dm.ns = "semantic_dynamic"
            dm.id = mid
            mid += 1
            dm.type = Marker.CYLINDER
            dm.action = Marker.ADD
            dm.pose.position.x = dobj.x
            dm.pose.position.y = dobj.y
            dm.pose.position.z = 0.4
            dm.pose.orientation.w = 1.0
            dm.scale.x = 0.35
            dm.scale.y = 0.35
            dm.scale.z = 0.8
            dm.color.r, dm.color.g, dm.color.b, dm.color.a = 1.0, 0.35, 0.8, 0.75
            arr.markers.append(dm)

        self.pub_markers.publish(arr)

    def _on_parameters(self, params: list[Parameter]) -> SetParametersResult:
        for p in params:
            if p.name == "remove_object_id" and p.type_ == Parameter.Type.STRING:
                obj_id = str(p.value).strip()
                if obj_id:
                    removed = self.store.remove_object(obj_id)
                    if removed:
                        self.get_logger().info(f"Removed semantic object: {obj_id}")
                        return SetParametersResult(successful=True, reason=f"removed:{obj_id}")
                    return SetParametersResult(successful=False, reason=f"not_found:{obj_id}")
        return SetParametersResult(successful=True)

    def _on_clear_service(self, _req: Trigger.Request, resp: Trigger.Response) -> Trigger.Response:
        count = self.store.clear()
        resp.success = True
        resp.message = f"cleared {count} static objects"
        self.get_logger().info(resp.message)
        return resp

    def _on_save_service(self, _req: Trigger.Request, resp: Trigger.Response) -> Trigger.Response:
        target = self.semantic_map_file or Path(f"/tmp/{self.map_id}_semantic.json")
        try:
            self.store.save(target)
            resp.success = True
            resp.message = f"saved {len(self.store.confirmed_objects())} objects to {target}"
            self.get_logger().info(resp.message)
        except Exception as exc:
            resp.success = False
            resp.message = f"save failed: {exc}"
            self.get_logger().error(resp.message)
        return resp

    def _update_lidar_presence(self, now: float) -> None:
        if self.latest_scan is None or not self.store.static_objects:
            return
        try:
            tf_laser_from_map = self.tf_buffer.lookup_transform(
                self.laser_frame, self.map_frame, Time(), timeout=Duration(seconds=0.0)
            )
        except TransformException:
            return

        scan = self.latest_scan
        for obj_id in list(self.store.static_objects.keys()):
            obj = self.store.static_objects.get(obj_id)
            if obj is None or obj.lidar_matches <= 0:
                continue
            if obj.label in self.store.protected_static_classes:
                continue
            lx, ly, _ = _transform_point((obj.x, obj.y, obj.z), tf_laser_from_map)
            status = check_lidar_presence(
                lx,
                ly,
                scan.ranges,
                scan.angle_min,
                scan.angle_increment,
                range_min=scan.range_min,
                range_max=scan.range_max,
                angle_window_deg=self.lidar_angle_window_deg,
                max_diff_m=self.lidar_max_diff_m,
                clear_margin_m=self.lidar_clear_margin_m,
            )
            if self.store.apply_lidar_presence(
                obj_id, status, now=now, absent_ttl_sec=self.lidar_absent_ttl_sec
            ):
                self.stats["lidar_removed"] += 1
                self.get_logger().info(f"Removed cleared object via LiDAR TTL: {obj_id}")

    def _on_timer(self) -> None:
        now = time.monotonic()
        self._update_lidar_presence(now)
        robot_xy = self._get_robot_xy()
        decision = self.gate_decider.decide(
            robot_xy,
            self.store.traffic_light_zones(),
            mapping_mode=self.mapping_mode,
        )
        self._last_decision_dict = {
            "zone_state_known": decision.zone_state_known,
            "enable_signal_detector": decision.enable_signal_detector,
            "nearest_zone_m": decision.nearest_zone_m,
            "reason": decision.reason,
        }

        if self.enable_auto_gating:
            pair = (decision.zone_state_known, decision.enable_signal_detector)
            heartbeat_due = (
                self.gating_heartbeat_sec > 0.0
                and (now - self._last_gate_sent_t) >= self.gating_heartbeat_sec
            )
            if pair != self._last_sent_gate or heartbeat_due:
                self._send_gating(pair[0], pair[1])

        payload = self.store.to_payload(
            now=now,
            mapping_mode=self.mapping_mode,
            robot_pose_map=robot_xy,
            gating_command=self._last_decision_dict,
            stats=self.stats,
        )
        self.pub_objects.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        self._publish_markers(self.get_clock().now().to_msg())

        if (
            self.semantic_map_file is not None
            and self.autosave_interval_sec > 0.0
            and (now - self._last_autosave_t) >= self.autosave_interval_sec
        ):
            self.save_map()
            self._last_autosave_t = now

    def save_map(self) -> None:
        if self.semantic_map_file is None:
            return
        try:
            self.store.save(self.semantic_map_file)
            self.get_logger().info(
                f"Saved semantic map ({len(self.store.confirmed_objects())} objects) to {self.semantic_map_file}"
            )
        except Exception as exc:
            self.get_logger().error(f"Failed to save semantic map: {exc}")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SemanticMapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.semantic_map_file is not None and node.mapping_mode:
            node.save_map()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
