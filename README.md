# ai-vision — Jetson Car 비전 인식 & 2D 시맨틱 맵

`team-jetson-car` 프로젝트의 **AI 비전 담당 저장소**입니다.  
RealSense D435 RGB-D 영상과 LiDAR `/scan`·TF2를 융합해 다음 기능을 제공합니다.

- **1-프로세스 2-엔진 TensorRT FP16 객체·신호등 검출** (`yolo_node`)
  - 상시 엔진 (`primary`): `COCO yolo11n` FP16 (`traffic light`·`cell phone` 자동 제외, 나머지 78클래스로 맵 시맨틱 라벨링 지원)
  - 조건부 엔진 (`signal`): `yolo11s_traffic_light_v2` FP16 (가로·세로 3구 LCD 빨강/노랑/초록 전담)
  - **옵션 B 엄격 Fail-safe 게이팅**: `zone_state_known=False`(기본값)이거나 해제·타임아웃 시 신호등 엔진 자동 `ON` 복귀
- **TF2 + LiDAR/Depth 융합 2D 시맨틱 맵 라벨링 & 교차로 존 자동 게이팅** (`semantic_map_node`)
  - 유효 깊이 필터 및 LiDAR `/scan` 거리 정합
  - 신호등 3색 → 고정 `"traffic_light"` 존 통합, 동적 객체(`person`, `car` 등) TTL 분리
  - 주행 모드에서 신호등 존 반경(`≤ 2.0 m` ON / `> 2.4 m` OFF 히스테리시스) 기반 자동 게이팅

---

## 디렉터리 구조

```text
ai-vision/
├── src/yolo_perception/        # ROS 2 Jazzy 패키지 (yolo_node, semantic_map_node, monitor_ui, 테스트)
├── maps/                       # Nav2 배경 지도(.yaml/.pgm) 및 시맨틱 맵 JSON
├── docs/
│   ├── PROJECT_CONTEXT.md      # 모델 선정 근거·실험·벤치마크 전체 기록
│   ├── vision-interfaces.md    # 팀 인터페이스 초안
│   └── vision-abcd/            # 초기 실험 차트(PNG/CSV) 및 데이터 검수 문서
├── evidence/                   # 실측 검증 JSON 4종 (단독 TRT / 옵션B / Nav2 통합 / v2 원거리)
└── README.md
```

---

## ROS 2 인터페이스 (`ROS_DOMAIN_ID=60`)

### 토픽
| 노드 | 방향 | 토픽 | 메시지 | 비고 |
| --- | --- | --- | --- | --- |
| `yolo_node` | 입력 | `/camera/camera/color/image_raw` | `sensor_msgs/msg/Image` | Best Effort, depth 1 |
| `yolo_node` | 입력 | `/camera/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/msg/Image` | 정렬 깊이 `16UC1`/`32FC1` |
| `yolo_node` | 입력 | `/camera/camera/aligned_depth_to_color/camera_info` | `sensor_msgs/msg/CameraInfo` | 내부 파라미터 |
| `yolo_node` | 출력 | `/perception/detections` | `vision_msgs/msg/Detection2DArray` | 클래스명, 점수, 카메라 광학 좌표 XYZ(m) |
| `yolo_node` | 출력 | `/perception/annotated_image` | `sensor_msgs/msg/Image` | 디버깅 시각화 |
| `semantic_map_node` | 입력 | `/perception/detections`, `/scan` | `Detection2DArray`, `LaserScan` | TF2(`map`/`laser`) 기준 변환 |
| `semantic_map_node` | 출력 | `/semantic_map/objects` | `std_msgs/msg/String` (JSON) | `map_id`, 확정·동적 객체, 신호등 존, 게이팅 상태 |
| `semantic_map_node` | 출력 | `/semantic_map/markers` | `visualization_msgs/msg/MarkerArray` | RViz 시각화 마커 |

### 주요 파라미터
- `yolo_node`:
  - `model_path` (기본 `~/yolo_venv/yolo11n.pt`), `signal_model_path` (기본 `""` → 단일 모델 호환)
  - `device` (`"0"` / `"cpu"`), `confidence_threshold` (`0.25`), `imgsz` (`640`)
  - `zone_state_known` (`false`), `enable_signal_detector` (`true`), `zone_state_timeout_sec` (`0.0`)
  - `primary_exclude_classes` (기본 `["__auto__"]` → 2-엔진 모드에서만 `"traffic light"`, `"cell phone"` 자동 제외)
- `semantic_map_node`:
  - `map_id` (`"classroom"`), `mapping_mode` (`true`), `semantic_map_file` (`""`)
  - `publish_camera_tf` (`true`), `camera_xyz` (`[0.12, 0.0, 0.14]` 임시값), `camera_rpy` (`[0.0, 0.0, 0.0]`)
  - `allowed_static_classes` (기본 `["traffic_light", "stop sign", "chair", "bench", "potted plant", "bottle"]`, `[""]` 시 전체 허용)
  - `min_static_confidence` (`0.40`), `lidar_absent_ttl_sec` (`4.0`, `0.0` 시 자동 삭제 끔), `lidar_clear_margin_m` (`0.35`)
  - `zone_enter_radius_m` (`2.0`), `zone_exit_radius_m` (`2.4`), `enable_auto_gating` (`true`)
  - 관리 서비스/파라미터: `/semantic_map/clear`, `/semantic_map/save` (`std_srvs/srv/Trigger`), `remove_object_id` (`SetParameters`)

> 인터페이스(토픽명, 프레임, 좌표 단위, 클래스 ID, `ROS_DOMAIN_ID=60`) 변경 시 반드시 팀원과 사전 공유합니다.

---

## 빌드 · 테스트 · 실행 (ROS 2 Jazzy)

### 1. WSL2 / 로컬 빌드 및 단위 테스트
```bash
export ROS_DOMAIN_ID=60
source /opt/ros/jazzy/setup.bash
colcon build --base-paths src --symlink-install --packages-select yolo_perception
source install/setup.bash
PYTHONPATH="$PWD/src/yolo_perception:$PYTHONPATH" python3 -m unittest discover -s src/yolo_perception/test -v
```
*(단위 테스트 실행 시 `yolo_perception`의 `torch`/`ultralytics`/`vision_msgs`가 설치된 Python 환경을 사용하세요.)*

### 2. Jetson 실행 예시 (2-엔진 TensorRT FP16)
```bash
export ROS_DOMAIN_ID=60
source /opt/ros/jazzy/setup.bash
source install/setup.bash

ros2 run --prefix "$HOME/yolo_venv/bin/python" yolo_perception yolo_node --ros-args \
  -p model_path:="$HOME/jetson-benchmarks/dual-trt-1224/yolo11n_coco_fp16.engine" \
  -p signal_model_path:="$HOME/jetson-benchmarks/dual-trt-1224/yolo11s_traffic_light_v2_fp16.engine" \
  -p device:="'0'" -p confidence_threshold:=0.25 -p imgsz:=640
```

### 3. 시맨틱 맵 라벨링 노드 실행 예시
```bash
ros2 run yolo_perception semantic_map_node --ros-args \
  -p map_id:=classroom -p mapping_mode:=true \
  -p semantic_map_file:="$PWD/maps/classroom_semantic.json"
```

### 4. PyQt5 원격 관제 UI 실행 (WSL2 / 로컬)
```bash
export ROS_DOMAIN_ID=60
source /opt/ros/jazzy/setup.bash
source install/setup.bash

ros2 run yolo_perception monitor_ui
# Nav2 배경 지도(.yaml/.pgm)를 미리 띄우려면:
ros2 run yolo_perception monitor_ui --map-yaml "$PWD/maps/classroom.yaml"
```
*(특정 맵에 고정되지 않으며, `/map` 토픽이나 `--map-yaml` 파일, `/semantic_map/objects`의 `map_id`를 범용 표시합니다.)*

---

## 모델 가중치 · 엔진 배치 (Git 미포함)

대용량 파일(`*.pt`, `*.onnx`, `*.engine`)은 `.gitignore`로 제외되어 있으며, Jetson 로컬 또는 팀 공유 저장소에 별도 보관합니다.

| 파일 | 역할 | SHA-256 |
| --- | --- | --- |
| `yolo11n.pt` | 상시 `primary` 원본 (`COCO` 80클래스) | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |
| `yolo11s_traffic_light_v2.pt` | **확정 `signal` v2** (`E+LCD+P+Dist-last`) | `fe4229578e84ef2254f7482721f8c246e6feb34dfb357109eb3309c62a306464` |
| `yolo11s_traffic_light_v2.onnx` | v2 정적 ONNX (`640×640`, opset 17) | `c09683d3de654d7086059847858ba3cd4aa38a18c19c61c40ad13990ddfdd1da` |
| `yolo11s_traffic_light_v2_fp16.engine` | Jetson Orin Nano TensorRT FP16 엔진 | `387fcb9d0efa0e6f177f7101831e010def8965465821640a10ac95b84e5f20a4` |

*(이전 v1 `yolo11s_traffic_light.*` 체크섬은 `docs/PROJECT_CONTEXT.md`에 기록되어 있습니다.)*

---

## 주요 실측 요약 (`Jetson Orin Nano`, `evidence/`)

- **신호등 정확도 (`v2`)**: 자체 가로형 3구 LCD `30/30`(오판 0), 원거리 시뮬 `0.50x` `30/30` · `0.35x` `30/30` · `0.25x` `29/30`, 세로형 LCD `48/48`, 저조도 `18/18`
- **단독 벤치마크 (Nav2 미실행, 60초 지속)**: ON `32.9 FPS` (`30.38 ms`) / OFF `69.6 FPS` (`14.37 ms`), 2번째 엔진 추가 `VmRSS +39.7 MiB`
- **Nav2 + LiDAR + RF2O + D435 동시 실행 (STM32 제외)**:
  - `/scan`·`/odom_rf2o` 주파수 하락 `0 Hz` (`7.33 Hz` 유지), Nav2 6개 노드 전원 `active [3]` 유지
  - ON `19.48 FPS` (`E2E 100.88 ms`, GPU `21.5%`, 전력 `9.31 W`) vs OFF `18.93 FPS` (`E2E 74.11 ms`, GPU `7.9%`, 전력 `7.78 W`)
  - 60초 교대 안정성: `MemAvailable 4,647.6 → 4,646.0 MiB` (`-1.6 MiB`), `SwapUsed 0`
