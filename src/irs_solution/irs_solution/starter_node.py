"""Main rover node: ArUco+encoder localization, TF/odom output, and /move_to_pose execution."""

import math
import threading
import time
from typing import Optional

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration as DurationMsg
import cv2
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry, Path
import numpy as np
import rclpy
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState, Range
from std_msgs.msg import Bool
from tf2_msgs.msg import TFMessage
import tf2_ros
from tf2_ros import TransformBroadcaster

from .controller import ControlPhase, PathFollowerController
from .localization import ArucoDetectorWrapper, PoseEstimator, StaticTransformGraph
from .math_utils import quat_to_yaw, wrap_angle, yaw_to_quat
from .planning import GridData


def _stamp_to_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _decode_raw_image(msg: Image) -> Optional[np.ndarray]:
    """Decode sensor_msgs/Image into a BGR uint8 array without cv_bridge dependency."""
    h = int(msg.height)
    w = int(msg.width)
    step = int(msg.step)
    if h <= 0 or w <= 0 or step <= 0:
        return None
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if buf.size < h * step:
        return None

    enc = msg.encoding.lower()
    if enc in ('bgr8', 'rgb8'):
        channels = 3
    elif enc in ('bgra8', 'rgba8'):
        channels = 4
    elif enc in ('mono8', '8uc1'):
        channels = 1
    else:
        return None

    row_bytes = w * channels
    if step < row_bytes:
        return None
    rows = buf[: h * step].reshape(h, step)
    if channels == 1:
        return rows[:, :w].copy()
    img = rows[:, :row_bytes].reshape(h, w, channels)
    if enc == 'bgr8':
        return img.copy()
    if enc == 'rgb8':
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if enc == 'bgra8':
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if enc == 'rgba8':
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    return None


class StarterNode(Node):
    """Autonomous localization, planning orchestration, and path-following controller."""

    def __init__(self):
        super().__init__('participant_starter')
        self._lock = threading.Lock()
        self._action_group = ReentrantCallbackGroup()
        self._loc_pub_group = MutuallyExclusiveCallbackGroup()
        self._cmd_pub_group = MutuallyExclusiveCallbackGroup()
        self._cam_group = MutuallyExclusiveCallbackGroup()
        self._sensor_group = ReentrantCallbackGroup()

        self._ready = False
        self._last_pub_ns = 0
        self._last_clock_ns = 0
        self._ready_clock_start_ns: Optional[int] = None

        self._tf_graph = StaticTransformGraph()
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        self._estimator = PoseEstimator()
        self._detector = ArucoDetectorWrapper()

        self._K: Optional[np.ndarray] = None
        self._D: Optional[np.ndarray] = None
        self._camera_frame: Optional[str] = None
        self._map_grid: Optional[GridData] = None
        self._costmap_grid: Optional[GridData] = None
        self._left_idx: Optional[int] = None
        self._right_idx: Optional[int] = None
        self._ranges: dict[str, float] = {}
        self._range_frames: dict[str, str] = {}

        self._got_compressed = False
        self._raw_img_sub = None

        self._desired_v = 0.0
        self._desired_w = 0.0
        self._goal_active = False
        self._goal_seq = 0
        self._completed_stages = 0
        self._cancel_requested = False

        self._last_path_seq = 0
        self._last_path_msg: Optional[Path] = None

        latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        tf_static_qos = QoSProfile(
            depth=100,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        self._compressed_sub = self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self._on_image,
            qos_profile_sensor_data,
            callback_group=self._cam_group,
        )
        self.create_subscription(
            CameraInfo,
            '/camera/camera_info',
            self._on_camera_info,
            qos_profile_sensor_data,
            callback_group=self._sensor_group,
        )
        self.create_subscription(
            JointState,
            '/joint_states',
            self._on_joint_states,
            qos_profile_sensor_data,
            callback_group=self._sensor_group,
        )
        self.create_subscription(
            Range, '/range/left', self._on_left_range, qos_profile_sensor_data, callback_group=self._sensor_group
        )
        self.create_subscription(
            Range, '/range/right', self._on_right_range, qos_profile_sensor_data, callback_group=self._sensor_group
        )
        self.create_subscription(
            OccupancyGrid, '/map', self._on_map, latched, callback_group=self._sensor_group
        )
        self.create_subscription(
            OccupancyGrid,
            '/global_costmap/costmap',
            self._on_costmap,
            latched,
            callback_group=self._sensor_group,
        )
        self.create_subscription(
            TFMessage, '/tf_static', self._on_tf_static, tf_static_qos, callback_group=self._sensor_group
        )
        self.create_subscription(
            Bool, '/simulation/ready', self._on_ready, latched, callback_group=self._sensor_group
        )
        self.create_subscription(
            Path, '/planned_path', self._on_planned_path, 10, callback_group=self._sensor_group
        )

        self._cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self._odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self._tf_pub = TransformBroadcaster(self)

        self._plan_client = ActionClient(
            self, ComputePathToPose, '/compute_path_to_pose', callback_group=self._action_group
        )
        self._move_server = ActionServer(
            self,
            NavigateToPose,
            '/move_to_pose',
            execute_callback=self._on_move,
            goal_callback=self._accept_goal,
            cancel_callback=self._accept_cancel,
            callback_group=self._action_group,
        )

        self.create_timer(0.04, self._publish_localization, callback_group=self._loc_pub_group)
        self.create_timer(0.05, self._publish_cmd_vel, callback_group=self._cmd_pub_group)
        self.create_timer(0.5, self._check_camera_fallback, callback_group=self._sensor_group)
        self.get_logger().info('Autonomous rover starter node initialized.')

    @staticmethod
    def _accept_goal(_request) -> GoalResponse:
        return GoalResponse.ACCEPT

    def _accept_cancel(self, _goal_handle) -> CancelResponse:
        with self._lock:
            self._cancel_requested = True
            self._desired_v = 0.0
            self._desired_w = 0.0
        return CancelResponse.ACCEPT

    def _is_free_world(self, x: float, y: float) -> bool:
        if self._map_grid is not None:
            val = self._map_grid.sample_world(x, y, default=-1)
            return 0 <= val < 65
        if self._costmap_grid is not None:
            val = self._costmap_grid.sample_world(x, y, default=100)
            return 0 <= val < 99
        return True

    def _check_camera_fallback(self) -> None:
        now_ns = self.get_clock().now().nanoseconds
        if now_ns <= 0:
            return
        should_subscribe_raw = False
        with self._lock:
            if self._got_compressed or self._raw_img_sub is not None:
                return
            if not self._ready:
                self._ready_clock_start_ns = None
                return
            if self._ready_clock_start_ns is None:
                self._ready_clock_start_ns = now_ns
                return
            if now_ns - self._ready_clock_start_ns >= 2_000_000_000:
                should_subscribe_raw = True

        if should_subscribe_raw:
            sub = self.create_subscription(
                Image,
                '/camera/image_raw',
                self._on_raw_image,
                qos_profile_sensor_data,
                callback_group=self._cam_group,
            )
            with self._lock:
                if self._got_compressed or self._raw_img_sub is not None:
                    self.destroy_subscription(sub)
                else:
                    self._raw_img_sub = sub
                    self.get_logger().warn(
                        'No /camera/image_raw/compressed frames for 2s; switched to /camera/image_raw fallback.'
                    )

    def _on_ready(self, message: Bool) -> None:
        ready = bool(message.data)
        with self._lock:
            prev = self._ready
            self._ready = ready
            if not ready or (ready and not prev):
                self._estimator.reset()
                self._ranges.clear()
                self._last_pub_ns = 0
                self._ready_clock_start_ns = None
                self._desired_v = 0.0
                self._desired_w = 0.0
                if not ready and self._goal_active:
                    self._cancel_requested = True
        self._cmd_pub.publish(Twist())
        self.get_logger().info(f'Simulation ready: {ready}')

    def _on_map(self, message: OccupancyGrid) -> None:
        if message.info.width == 0 or message.info.height == 0 or message.info.resolution <= 0.0:
            return
        if len(message.data) != int(message.info.width) * int(message.info.height):
            return
        grid = GridData.from_ros_msg(message)
        with self._lock:
            self._map_grid = grid
            self._tf_graph.refresh_markers(self._is_free_world)

    def _on_costmap(self, message: OccupancyGrid) -> None:
        if message.info.width == 0 or message.info.height == 0 or message.info.resolution <= 0.0:
            return
        if len(message.data) != int(message.info.width) * int(message.info.height):
            return
        grid = GridData.from_ros_msg(message)
        with self._lock:
            self._costmap_grid = grid
            self._tf_graph.refresh_markers(self._is_free_world)

    def _on_tf_static(self, message: TFMessage) -> None:
        with self._lock:
            for tr in message.transforms:
                t = tr.transform.translation
                q = tr.transform.rotation
                self._tf_graph.add_transform(
                    tr.header.frame_id,
                    tr.child_frame_id,
                    float(t.x),
                    float(t.y),
                    float(t.z),
                    float(q.x),
                    float(q.y),
                    float(q.z),
                    float(q.w),
                )
            self._tf_graph.refresh_markers(self._is_free_world)
            self._update_camera_tf_locked()

    def _lookup_static_locked(self, child_frame: str) -> Optional[np.ndarray]:
        clean = child_frame.lstrip('/')
        T = self._tf_graph.lookup('base_footprint', clean)
        if T is None:
            try:
                tf = self._tf_buffer.lookup_transform(
                    'base_footprint', clean, rclpy.time.Time()
                )
                t = tf.transform.translation
                q = tf.transform.rotation
                self._tf_graph.add_transform(
                    'base_footprint',
                    clean,
                    float(t.x),
                    float(t.y),
                    float(t.z),
                    float(q.x),
                    float(q.y),
                    float(q.z),
                    float(q.w),
                )
                T = self._tf_graph.lookup('base_footprint', clean)
            except Exception:
                T = None
        return T

    def _update_camera_tf_locked(self) -> None:
        if self._camera_frame:
            T_bc = self._lookup_static_locked(self._camera_frame)
            if T_bc is not None:
                self._estimator.set_camera_transform(T_bc)

        range_tfs: dict[str, tuple[float, float, float]] = {}
        for side, frame in self._range_frames.items():
            if not frame:
                continue
            T_br = self._lookup_static_locked(frame)
            if T_br is None:
                continue
            rx = float(T_br[0, 3])
            ry = float(T_br[1, 3])
            if abs(float(T_br[2, 0])) < 0.6:
                ryaw = math.atan2(float(T_br[1, 0]), float(T_br[0, 0]))
            else:
                ryaw = math.atan2(float(T_br[1, 2]), float(T_br[0, 2]))
            range_tfs[side] = (rx, ry, ryaw)
        if range_tfs:
            self._estimator.set_range_transforms(range_tfs)

    def _on_camera_info(self, message: CameraInfo) -> None:
        K = np.asarray(message.k, dtype=np.float64).reshape(3, 3)
        D = np.asarray(message.d, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(K)) or K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
            return
        if not np.all(np.isfinite(D)):
            D = np.zeros(5, dtype=np.float64)
        with self._lock:
            self._K = K
            self._D = D if D.size > 0 else np.zeros(5, dtype=np.float64)
            if message.header.frame_id and self._camera_frame != message.header.frame_id:
                self._camera_frame = message.header.frame_id
                self._update_camera_tf_locked()

    def _on_joint_states(self, message: JointState) -> None:
        if len(message.position) < 2:
            return
        with self._lock:
            if self._left_idx is None or self._right_idx is None:
                try:
                    self._left_idx = message.name.index('left_wheel_joint')
                    self._right_idx = message.name.index('right_wheel_joint')
                except ValueError:
                    self._left_idx = 0
                    self._right_idx = 1
            if self._left_idx >= len(message.position) or self._right_idx >= len(message.position):
                return

            stamp_ns = _stamp_to_ns(message.header.stamp)
            if stamp_ns <= 0:
                stamp_ns = self.get_clock().now().nanoseconds
            if stamp_ns <= 0:
                return

            left_pos = float(message.position[self._left_idx])
            right_pos = float(message.position[self._right_idx])
            self._estimator.update_wheel_odom(stamp_ns, left_pos, right_pos)

    def _on_left_range(self, message: Range) -> None:
        val = float(message.range)
        if math.isfinite(val):
            with self._lock:
                self._ranges['left'] = val
                if message.header.frame_id and self._range_frames.get('left') != message.header.frame_id:
                    self._range_frames['left'] = message.header.frame_id
                    self._update_camera_tf_locked()

    def _on_right_range(self, message: Range) -> None:
        val = float(message.range)
        if math.isfinite(val):
            with self._lock:
                self._ranges['right'] = val
                if message.header.frame_id and self._range_frames.get('right') != message.header.frame_id:
                    self._range_frames['right'] = message.header.frame_id
                    self._update_camera_tf_locked()

    def _on_planned_path(self, message: Path) -> None:
        with self._lock:
            self._last_path_msg = message
            self._last_path_seq += 1

    def _on_image(self, message: CompressedImage) -> None:
        raw_sub_to_destroy = None
        with self._lock:
            self._got_compressed = True
            if self._raw_img_sub is not None:
                raw_sub_to_destroy = self._raw_img_sub
                self._raw_img_sub = None
        if raw_sub_to_destroy is not None:
            try:
                self.destroy_subscription(raw_sub_to_destroy)
            except Exception:
                pass

        if not message.data:
            return
        buf = np.frombuffer(message.data, dtype=np.uint8)
        if buf.size == 0:
            return
        try:
            frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except cv2.error:
            return
        if frame is None:
            return
        self._process_camera_frame(frame, message.header.stamp)

    def _on_raw_image(self, message: Image) -> None:
        with self._lock:
            if self._got_compressed:
                return
        frame = _decode_raw_image(message)
        if frame is None:
            return
        self._process_camera_frame(frame, message.header.stamp)

    def _process_camera_frame(self, frame: np.ndarray, stamp_msg) -> None:
        with self._lock:
            if self._K is None or self._D is None or not self._tf_graph.markers:
                return
            K = self._K.copy()
            D = self._D.copy()

        observations = self._detector.detect(frame, K, D)
        if not observations:
            return

        stamp_ns = _stamp_to_ns(stamp_msg)
        if stamp_ns <= 0:
            stamp_ns = self.get_clock().now().nanoseconds
        if stamp_ns <= 0:
            return

        with self._lock:
            if not self._tf_graph.markers:
                return
            ranges_snap = dict(self._ranges)
            self._estimator.update_aruco(
                stamp_ns,
                observations,
                self._tf_graph.markers,
                K,
                D,
                self._is_free_world,
                latest_ranges=ranges_snap,
            )

    def _publish_cmd_vel(self) -> None:
        with self._lock:
            v = self._desired_v if self._goal_active else 0.0
            w = self._desired_w if self._goal_active else 0.0
        if not (math.isfinite(v) and math.isfinite(w)):
            v, w = 0.0, 0.0
        twist = Twist()
        twist.linear.x = float(v)
        twist.angular.z = float(w)
        self._cmd_pub.publish(twist)

    def _publish_localization(self) -> None:
        now = self.get_clock().now()
        now_ns = now.nanoseconds
        if now_ns <= 0:
            return

        with self._lock:
            if now_ns < self._last_clock_ns - 500_000_000:
                self._estimator.reset()
                self._last_pub_ns = 0
                self._ready_clock_start_ns = None
            self._last_clock_ns = now_ns

            # Strictly monotonic timestamps required by referee.
            if now_ns <= self._last_pub_ns:
                return

            ox, oy, oth = self._estimator.odom_pose
            mx, my, mth = self._estimator.map_to_odom
            v_odom = self._estimator.v_odom
            w_odom = self._estimator.w_odom
            if not all(math.isfinite(val) for val in (ox, oy, oth, mx, my, mth, v_odom, w_odom)):
                return
            self._last_pub_ns = now_ns

        stamp = now.to_msg()

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_footprint'
        odom.pose.pose.position.x = ox
        odom.pose.pose.position.y = oy
        odom.pose.pose.position.z = 0.0
        oqx, oqy, oqz, oqw = yaw_to_quat(oth)
        odom.pose.pose.orientation.x = oqx
        odom.pose.pose.orientation.y = oqy
        odom.pose.pose.orientation.z = oqz
        odom.pose.pose.orientation.w = oqw
        odom.twist.twist.linear.x = v_odom
        odom.twist.twist.angular.z = w_odom
        self._odom_pub.publish(odom)

        map_to_odom = TransformStamped()
        map_to_odom.header.stamp = stamp
        map_to_odom.header.frame_id = 'map'
        map_to_odom.child_frame_id = 'odom'
        map_to_odom.transform.translation.x = mx
        map_to_odom.transform.translation.y = my
        map_to_odom.transform.translation.z = 0.0
        mqx, mqy, mqz, mqw = yaw_to_quat(mth)
        map_to_odom.transform.rotation.x = mqx
        map_to_odom.transform.rotation.y = mqy
        map_to_odom.transform.rotation.z = mqz
        map_to_odom.transform.rotation.w = mqw

        odom_to_base = TransformStamped()
        odom_to_base.header.stamp = stamp
        odom_to_base.header.frame_id = 'odom'
        odom_to_base.child_frame_id = 'base_footprint'
        odom_to_base.transform.translation.x = ox
        odom_to_base.transform.translation.y = oy
        odom_to_base.transform.translation.z = 0.0
        odom_to_base.transform.rotation.x = oqx
        odom_to_base.transform.rotation.y = oqy
        odom_to_base.transform.rotation.z = oqz
        odom_to_base.transform.rotation.w = oqw

        self._tf_pub.sendTransform([map_to_odom, odom_to_base])

    def _set_cmd(self, v: float, w: float) -> None:
        with self._lock:
            self._desired_v = float(v)
            self._desired_w = float(w)

    def _stop_robot_now(self) -> None:
        self._set_cmd(0.0, 0.0)
        self._cmd_pub.publish(Twist())

    def _sim_now_sec(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def _check_interrupted(self, my_goal_seq: int, goal_handle) -> Optional[str]:
        """Return 'cancel' or 'abort' if goal should terminate; never deadlocks."""
        if not rclpy.ok():
            return 'abort'
        reason: Optional[str] = None
        with self._lock:
            if goal_handle.is_cancel_requested:
                reason = 'cancel'
            elif self._cancel_requested or self._goal_seq != my_goal_seq:
                reason = 'abort'
            if reason is not None:
                self._desired_v = 0.0
                self._desired_w = 0.0
                if self._goal_seq == my_goal_seq:
                    self._goal_active = False
        if reason is not None:
            self._cmd_pub.publish(Twist())
        return reason

    def _finish_interrupted(self, reason: str, goal_handle, result: NavigateToPose.Result) -> NavigateToPose.Result:
        if reason == 'cancel' and goal_handle.is_cancel_requested:
            goal_handle.canceled()
        else:
            result.error_msg = 'Goal interrupted by simulation reset or shutdown.'
            goal_handle.abort()
        return result

    def _wait_sim_duration(
        self, seconds: float, my_goal_seq: int, goal_handle
    ) -> Optional[str]:
        """Sleep for `seconds` of simulation time; returns interruption reason or None."""
        start_s = self._sim_now_sec()
        wall_deadline = time.monotonic() + max(5.0, seconds * 20.0)
        while time.monotonic() < wall_deadline:
            reason = self._check_interrupted(my_goal_seq, goal_handle)
            if reason is not None:
                return reason
            now_s = self._sim_now_sec()
            if now_s < start_s:
                start_s = now_s
            if now_s - start_s >= seconds:
                return None
            time.sleep(0.02)
        return 'abort'

    def _call_planner(
        self, goal_pose_stamped: PoseStamped, my_goal_seq: int, goal_handle
    ) -> Optional[Path]:
        if not self._plan_client.wait_for_server(timeout_sec=3.0):
            return None

        with self._lock:
            px, py, pth = self._estimator.map_pose
            seq_before = self._last_path_seq

        plan_goal = ComputePathToPose.Goal()
        plan_goal.goal = goal_pose_stamped
        plan_goal.use_start = True
        plan_goal.start.header.stamp = self.get_clock().now().to_msg()
        plan_goal.start.header.frame_id = 'map'
        plan_goal.start.pose.position.x = px
        plan_goal.start.pose.position.y = py
        qx, qy, qz, qw = yaw_to_quat(pth)
        plan_goal.start.pose.orientation.x = qx
        plan_goal.start.pose.orientation.y = qy
        plan_goal.start.pose.orientation.z = qz
        plan_goal.start.pose.orientation.w = qw

        done_goal = threading.Event()
        goal_future = self._plan_client.send_goal_async(plan_goal)
        goal_future.add_done_callback(lambda _f: done_goal.set())
        if not done_goal.wait(timeout=5.0):
            return None
        plan_handle = goal_future.result()
        if plan_handle is None or not plan_handle.accepted:
            return None

        done_res = threading.Event()
        res_future = plan_handle.get_result_async()
        res_future.add_done_callback(lambda _f: done_res.set())
        if not done_res.wait(timeout=10.0):
            return None
        plan_response = res_future.result()
        if plan_response is None or plan_response.status != GoalStatus.STATUS_SUCCEEDED:
            return None

        # Confirm /planned_path arrived over DDS before allowing forward motion.
        wait_start = self._sim_now_sec()
        wall_wait = time.monotonic() + 3.0
        while time.monotonic() < wall_wait:
            if self._check_interrupted(my_goal_seq, goal_handle) is not None:
                return None
            with self._lock:
                if self._last_path_seq > seq_before:
                    break
            now_s = self._sim_now_sec()
            if now_s < wait_start:
                wait_start = now_s
            if now_s - wait_start >= 0.50:
                break
            time.sleep(0.01)

        if self._wait_sim_duration(0.35, my_goal_seq, goal_handle) is not None:
            return None
        return plan_response.result.path

    def _on_move(self, goal_handle):
        result = NavigateToPose.Result()
        with self._lock:
            self._goal_seq += 1
            my_goal_seq = self._goal_seq
            self._goal_active = True
            self._cancel_requested = False
            self._desired_v = 0.0
            self._desired_w = 0.0

        try:
            # 1) Wait for /simulation/ready=True, /clock>0, camera_info, markers, /map, and joint_states.
            wait_boot = time.monotonic() + 30.0
            raw_map_wait = time.monotonic() + 2.0
            boot_ok = False
            while time.monotonic() < wait_boot:
                reason = self._check_interrupted(my_goal_seq, goal_handle)
                if reason is not None:
                    return self._finish_interrupted(reason, goal_handle, result)
                with self._lock:
                    ready = self._ready
                    has_map = self._map_grid is not None or (
                        self._costmap_grid is not None and time.monotonic() >= raw_map_wait
                    )
                    has_sensors = (
                        self._K is not None
                        and bool(self._tf_graph.markers)
                        and has_map
                        and self._estimator.has_wheel_odom
                    )
                if ready and has_sensors and self._sim_now_sec() > 0.0:
                    boot_ok = True
                    break
                time.sleep(0.05)

            if not boot_ok:
                self._stop_robot_now()
                result.error_msg = 'Simulation sensors or /simulation/ready did not become ready.'
                goal_handle.abort()
                return result

            # 2) Full 360-deg scan in place (linear.x = 0) to observe all markers and wall ranges.
            with self._lock:
                is_stage_rescan = self._completed_stages > 0
                if is_stage_rescan and self._estimator.scan_ready:
                    self._estimator.start_stage_rescan()
                scan_ready = self._estimator.scan_ready
                pos_var = float(self._estimator.P[0, 0] + self._estimator.P[1, 1])

            if not scan_ready:
                if is_stage_rescan:
                    self.get_logger().info('New Task 3 stage; refreshing multiview localization before planning...')
                else:
                    self.get_logger().info('Scanning in place for multiview ArUco localization...')
                search_start = self._sim_now_sec()
                search_wall = time.monotonic() + 35.0
                while time.monotonic() < search_wall:
                    reason = self._check_interrupted(my_goal_seq, goal_handle)
                    if reason is not None:
                        return self._finish_interrupted(reason, goal_handle, result)
                    now_s = self._sim_now_sec()
                    if now_s < search_start:
                        search_start = now_s
                    if now_s - search_start >= 14.0:
                        break
                    with self._lock:
                        scan_ready = self._estimator.scan_ready
                        accum_ang = self._estimator.scan_angle_accum
                    if scan_ready or accum_ang >= 2.0 * math.pi + 0.15:
                        break
                    self._set_cmd(0.0, 0.78)
                    time.sleep(0.02)

                self._stop_robot_now()
                with self._lock:
                    scan_ready = self._estimator.scan_ready
                    best_yaw = self._estimator._best_marker_odom_yaw

                if not scan_ready and best_yaw is not None:
                    turn_start = self._sim_now_sec()
                    turn_wall = time.monotonic() + 10.0
                    while time.monotonic() < turn_wall:
                        reason = self._check_interrupted(my_goal_seq, goal_handle)
                        if reason is not None:
                            return self._finish_interrupted(reason, goal_handle, result)
                        now_s = self._sim_now_sec()
                        if now_s < turn_start:
                            turn_start = now_s
                        if now_s - turn_start >= 3.5:
                            break
                        with self._lock:
                            curr_oyaw = self._estimator.odom_pose[2]
                        err_y = wrap_angle(best_yaw - curr_oyaw)
                        if abs(err_y) <= 0.06:
                            break
                        self._set_cmd(0.0, math.copysign(min(0.78, max(0.18, 2.2 * abs(err_y))), err_y))
                        time.sleep(0.02)
                    self._stop_robot_now()
                    reason = self._wait_sim_duration(0.45, my_goal_seq, goal_handle)
                    if reason is not None:
                        return self._finish_interrupted(reason, goal_handle, result)

                with self._lock:
                    markers_snap = self._tf_graph.markers
                    K_snap = self._K.copy() if self._K is not None else None
                    D_snap = self._D.copy() if self._D is not None else None
                    if not self._estimator.scan_ready:
                        self._estimator.finalize_scan(
                            markers_snap, K_snap, D_snap, self._is_free_world
                        )
                    localized = self._estimator.localized

                if not localized:
                    # Fallback slower 360 sweep if fast sweep missed markers.
                    slow_start = self._sim_now_sec()
                    slow_wall = time.monotonic() + 25.0
                    while time.monotonic() < slow_wall:
                        reason = self._check_interrupted(my_goal_seq, goal_handle)
                        if reason is not None:
                            return self._finish_interrupted(reason, goal_handle, result)
                        now_s = self._sim_now_sec()
                        if now_s < slow_start:
                            slow_start = now_s
                        if now_s - slow_start >= 15.0:
                            break
                        with self._lock:
                            if self._estimator.localized:
                                break
                        self._set_cmd(0.0, 0.45)
                        time.sleep(0.02)
            elif pos_var > 0.025:
                self.get_logger().info('High covariance before stage; scanning in place for ArUco...')
                scan_start = self._sim_now_sec()
                scan_wall = time.monotonic() + 20.0
                while time.monotonic() < scan_wall:
                    reason = self._check_interrupted(my_goal_seq, goal_handle)
                    if reason is not None:
                        return self._finish_interrupted(reason, goal_handle, result)
                    now_s = self._sim_now_sec()
                    if now_s < scan_start:
                        scan_start = now_s
                    if now_s - scan_start >= 8.8:
                        break
                    with self._lock:
                        pos_var = float(self._estimator.P[0, 0] + self._estimator.P[1, 1])
                    if pos_var <= 0.012:
                        break
                    self._set_cmd(0.0, 0.72)
                    time.sleep(0.02)

            # Stop and settle briefly to accumulate clean stationary marker detections before planning.
            self._stop_robot_now()
            reason = self._wait_sim_duration(0.40, my_goal_seq, goal_handle)
            if reason is not None:
                return self._finish_interrupted(reason, goal_handle, result)

            with self._lock:
                localized = self._estimator.localized
            if not localized:
                result.error_msg = 'Failed to localize from ArUco markers.'
                goal_handle.abort()
                return result

            # 3) Plan and publish /planned_path ONCE BEFORE any linear.x != 0 command.
            path_msg = self._call_planner(goal_handle.request.pose, my_goal_seq, goal_handle)
            reason = self._check_interrupted(my_goal_seq, goal_handle)
            if reason is not None:
                return self._finish_interrupted(reason, goal_handle, result)
            if path_msg is None or not path_msg.poses:
                result.error_msg = 'Path planning failed.'
                goal_handle.abort()
                return result

            path_xy = [
                (float(ps.pose.position.x), float(ps.pose.position.y))
                for ps in path_msg.poses
            ]
            g_pos = goal_handle.request.pose.pose.position
            g_ori = goal_handle.request.pose.pose.orientation
            goal_pose = (
                float(g_pos.x),
                float(g_pos.y),
                quat_to_yaw(float(g_ori.x), float(g_ori.y), float(g_ori.z), float(g_ori.w)),
            )

            nav_start_sec = self._sim_now_sec()
            controller = PathFollowerController(
                path_xy=path_xy,
                goal_pose=goal_pose,
                start_time_sec=nav_start_sec,
                hold_duration_sec=3.3,
                max_reapproaches=3,
            )

            # 4) Execute path following and precision stopping.
            last_fb_sec = nav_start_sec
            while rclpy.ok():
                reason = self._check_interrupted(my_goal_seq, goal_handle)
                if reason is not None:
                    return self._finish_interrupted(reason, goal_handle, result)

                with self._lock:
                    pose = self._estimator.map_pose
                    v_odom = self._estimator.v_odom
                    w_odom = self._estimator.w_odom
                    latest_ranges = (
                        self._ranges.get('left'),
                        self._ranges.get('right'),
                    )

                now_sec = self._sim_now_sec()
                elapsed = now_sec - nav_start_sec

                v_cmd, w_cmd = controller.step(
                    pose,
                    v_odom,
                    w_odom,
                    now_sec,
                    allow_reapproach=True,
                    latest_ranges=latest_ranges,
                )
                self._set_cmd(v_cmd, w_cmd)

                if controller.phase == ControlPhase.HOLDING:
                    self._cmd_pub.publish(Twist())

                if now_sec - last_fb_sec >= 0.2:
                    last_fb_sec = now_sec
                    fb = NavigateToPose.Feedback()
                    fb.current_pose.header.stamp = self.get_clock().now().to_msg()
                    fb.current_pose.header.frame_id = 'map'
                    fb.current_pose.pose.position.x = pose[0]
                    fb.current_pose.pose.position.y = pose[1]
                    qx, qy, qz, qw = yaw_to_quat(pose[2])
                    fb.current_pose.pose.orientation.x = qx
                    fb.current_pose.pose.orientation.y = qy
                    fb.current_pose.pose.orientation.z = qz
                    fb.current_pose.pose.orientation.w = qw
                    fb.distance_remaining = controller.remaining_distance(pose)
                    elapsed_pos = max(0.0, elapsed)
                    sec_i = int(elapsed_pos)
                    nsec_i = min(999_999_999, max(0, int((elapsed_pos - sec_i) * 1e9)))
                    fb.navigation_time = DurationMsg(sec=sec_i, nanosec=nsec_i)
                    goal_handle.publish_feedback(fb)

                if controller.phase == ControlPhase.DONE:
                    break

                time.sleep(0.02)

            self._stop_robot_now()
            with self._lock:
                if self._goal_seq == my_goal_seq:
                    self._goal_active = False
                self._completed_stages += 1
            result.error_msg = ''
            goal_handle.succeed()
            return result
        except Exception as exc:
            self.get_logger().error(f'Unhandled exception in _on_move: {exc}')
            self._stop_robot_now()
            result.error_msg = str(exc)
            try:
                goal_handle.abort()
            except Exception:
                pass
            return result
        finally:
            with self._lock:
                if self._goal_seq == my_goal_seq:
                    self._goal_active = False
                    self._desired_v = 0.0
                    self._desired_w = 0.0
            try:
                if rclpy.ok():
                    self._cmd_pub.publish(Twist())
            except Exception:
                pass


def main(args=None):
    rclpy.init(args=args)
    node = StarterNode()
    executor = MultiThreadedExecutor(num_threads=6)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if rclpy.ok():
                node._cmd_pub.publish(Twist())
        except Exception:
            pass
        try:
            executor.shutdown()
        except Exception:
            pass
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
