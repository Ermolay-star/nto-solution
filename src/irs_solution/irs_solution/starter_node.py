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
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, JointState, Range
from std_msgs.msg import Bool
from tf2_msgs.msg import TFMessage
from tf2_ros import TransformBroadcaster

from .controller import ControlPhase, PathFollowerController
from .localization import ArucoDetectorWrapper, PoseEstimator, StaticTransformGraph
from .math_utils import quat_to_yaw, wrap_angle, yaw_to_quat
from .planning import GridData


def _stamp_to_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


class StarterNode(Node):
    """Autonomous localization, planning orchestration, and path-following controller."""

    def __init__(self):
        super().__init__('participant_starter')
        self._lock = threading.Lock()
        self._action_group = ReentrantCallbackGroup()

        self._ready = False
        self._last_pub_ns = 0
        self._last_clock_ns = 0

        self._tf_graph = StaticTransformGraph()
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

        self._desired_v = 0.0
        self._desired_w = 0.0
        self._goal_active = False
        self._goal_seq = 0
        self._cancel_requested = False

        self._last_path_seq = 0
        self._last_path_msg: Optional[Path] = None

        latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            CompressedImage, '/camera/image_raw/compressed', self._on_image, qos_profile_sensor_data
        )
        self.create_subscription(
            CameraInfo, '/camera/camera_info', self._on_camera_info, qos_profile_sensor_data
        )
        self.create_subscription(
            JointState, '/joint_states', self._on_joint_states, qos_profile_sensor_data
        )
        self.create_subscription(Range, '/range/left', self._on_left_range, qos_profile_sensor_data)
        self.create_subscription(Range, '/range/right', self._on_right_range, qos_profile_sensor_data)
        self.create_subscription(OccupancyGrid, '/map', self._on_map, latched)
        self.create_subscription(OccupancyGrid, '/global_costmap/costmap', self._on_costmap, latched)
        self.create_subscription(TFMessage, '/tf_static', self._on_tf_static, latched)
        self.create_subscription(Bool, '/simulation/ready', self._on_ready, latched)
        self.create_subscription(Path, '/planned_path', self._on_planned_path, 10)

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

        self.create_timer(0.04, self._publish_localization)  # 25 Hz (>= 10 Hz required)
        self.create_timer(0.05, self._publish_cmd_vel)       # 20 Hz (keeps < 0.5 s watchdog)
        self.get_logger().info('Autonomous rover starter node initialized.')

    @staticmethod
    def _accept_goal(_request) -> GoalResponse:
        return GoalResponse.ACCEPT

    def _accept_cancel(self, _goal_handle) -> CancelResponse:
        with self._lock:
            self._cancel_requested = True
        return CancelResponse.ACCEPT

    def _is_free_world(self, x: float, y: float) -> bool:
        if self._map_grid is not None:
            val = self._map_grid.sample_world(x, y, default=-1)
            return 0 <= val < 65
        if self._costmap_grid is not None:
            val = self._costmap_grid.sample_world(x, y, default=100)
            return 0 <= val < 99
        return True

    def _on_ready(self, message: Bool) -> None:
        ready = bool(message.data)
        with self._lock:
            prev = self._ready
            self._ready = ready
            if not ready or (ready and not prev):
                self._estimator.reset()
                self._last_pub_ns = 0
                self._desired_v = 0.0
                self._desired_w = 0.0
                if not ready:
                    self._cancel_requested = True
        self._cmd_pub.publish(Twist())
        self.get_logger().info(f'Simulation ready: {ready}')

    def _on_map(self, message: OccupancyGrid) -> None:
        grid = GridData.from_ros_msg(message)
        with self._lock:
            self._map_grid = grid
            self._tf_graph.refresh_markers(self._is_free_world)

    def _on_costmap(self, message: OccupancyGrid) -> None:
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

    def _update_camera_tf_locked(self) -> None:
        if self._camera_frame:
            T_bc = self._tf_graph.lookup('base_footprint', self._camera_frame)
            if T_bc is not None:
                self._estimator.set_camera_transform(T_bc)

    def _on_camera_info(self, message: CameraInfo) -> None:
        K = np.asarray(message.k, dtype=np.float64).reshape(3, 3)
        D = np.asarray(message.d, dtype=np.float64).reshape(-1)
        if K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
            return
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
        with self._lock:
            self._ranges['left'] = float(message.range)

    def _on_right_range(self, message: Range) -> None:
        with self._lock:
            self._ranges['right'] = float(message.range)

    def _on_planned_path(self, message: Path) -> None:
        with self._lock:
            self._last_path_msg = message
            self._last_path_seq += 1

    def _on_image(self, message: CompressedImage) -> None:
        with self._lock:
            if self._K is None or self._D is None or not self._tf_graph.markers:
                return
            K = self._K.copy()
            D = self._D.copy()

        buf = np.frombuffer(message.data, dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame is None:
            return

        observations = self._detector.detect(frame, K, D)
        if not observations:
            return

        stamp_ns = _stamp_to_ns(message.header.stamp)
        if stamp_ns <= 0:
            stamp_ns = self.get_clock().now().nanoseconds
        if stamp_ns <= 0:
            return

        with self._lock:
            self._estimator.update_aruco(
                stamp_ns, observations, self._tf_graph.markers, K, D, self._is_free_world
            )

    def _publish_cmd_vel(self) -> None:
        with self._lock:
            v = self._desired_v if self._goal_active else 0.0
            w = self._desired_w if self._goal_active else 0.0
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
            self._last_clock_ns = now_ns

            # Strictly monotonic timestamps required by referee.
            if now_ns <= self._last_pub_ns:
                return
            self._last_pub_ns = now_ns

            ox, oy, oth = self._estimator.odom_pose
            mx, my, mth = self._estimator.map_to_odom
            v_odom = self._estimator.v_odom
            w_odom = self._estimator.w_odom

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

    def _wait_sim_duration(self, seconds: float) -> bool:
        """Sleep for `seconds` of simulation time; returns False if cancelled."""
        start_s = self._sim_now_sec()
        while self._sim_now_sec() - start_s < seconds:
            with self._lock:
                if self._cancel_requested:
                    return False
            time.sleep(0.02)
        return True

    def _call_planner(self, goal_pose_stamped: PoseStamped) -> Optional[Path]:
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
        while self._sim_now_sec() - wait_start < 0.35:
            with self._lock:
                if self._last_path_seq > seq_before:
                    break
            time.sleep(0.01)
        self._wait_sim_duration(0.10)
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
            # 1) Wait briefly for /simulation/ready and /clock.
            wait_boot = time.monotonic() + 15.0
            while time.monotonic() < wait_boot:
                with self._lock:
                    ready = self._ready
                    has_sensors = (
                        self._K is not None
                        and bool(self._tf_graph.markers)
                        and (self._map_grid is not None or self._costmap_grid is not None)
                    )
                if ready and has_sensors and self._sim_now_sec() > 0.0:
                    break
                time.sleep(0.05)

            # 2) Scan in place (linear.x = 0) until multiview bearing triangulation locks (>= 2 markers)
            # or a full 360-degree sweep completes. Also refresh if covariance grew large (Task 3).
            with self._lock:
                scan_ready = self._estimator.scan_ready
                pos_var = float(self._estimator.P[0, 0] + self._estimator.P[1, 1])
            if not scan_ready:
                self.get_logger().info('Scanning in place for multiview ArUco localization...')
                search_start = self._sim_now_sec()
                while self._sim_now_sec() - search_start < 15.0:
                    with self._lock:
                        if self._cancel_requested or goal_handle.is_cancel_requested:
                            self._stop_robot_now()
                            goal_handle.canceled()
                            return result
                        scan_ready = self._estimator.scan_ready
                        accum_ang = self._estimator.scan_angle_accum
                    if scan_ready or accum_ang >= 2.0 * math.pi + 0.30:
                        break
                    self._set_cmd(0.0, 0.55)
                    time.sleep(0.02)

                self._stop_robot_now()
                with self._lock:
                    scan_ready = self._estimator.scan_ready
                    best_yaw = self._estimator._best_marker_odom_yaw

                # If < 3 markers locked bearing triangulation, face best marker and settle
                # stationary so elevation calibrates marker size and PnP averages cleanly.
                if not scan_ready and best_yaw is not None:
                    turn_start = self._sim_now_sec()
                    while self._sim_now_sec() - turn_start < 3.5:
                        with self._lock:
                            if self._cancel_requested or goal_handle.is_cancel_requested:
                                self._stop_robot_now()
                                goal_handle.canceled()
                                return result
                            curr_oyaw = self._estimator.odom_pose[2]
                        err_y = wrap_angle(best_yaw - curr_oyaw)
                        if abs(err_y) <= 0.06:
                            break
                        self._set_cmd(0.0, math.copysign(min(0.6, max(0.18, 2.0 * abs(err_y))), err_y))
                        time.sleep(0.02)
                    self._stop_robot_now()
                    if not self._wait_sim_duration(0.50):
                        goal_handle.canceled()
                        return result

                with self._lock:
                    if not self._estimator.scan_ready:
                        self._estimator.finalize_scan(
                            self._tf_graph.markers, self._K, self._D, self._is_free_world
                        )
            elif pos_var > 0.04:
                self.get_logger().info('High covariance before stage; scanning in place for ArUco...')
                scan_start = self._sim_now_sec()
                while self._sim_now_sec() - scan_start < 6.0:
                    with self._lock:
                        if self._cancel_requested or goal_handle.is_cancel_requested:
                            self._stop_robot_now()
                            goal_handle.canceled()
                            return result
                        pos_var = float(self._estimator.P[0, 0] + self._estimator.P[1, 1])
                    if pos_var <= 0.015:
                        break
                    self._set_cmd(0.0, 0.50)
                    time.sleep(0.02)

            # Stop and settle briefly to accumulate clean stationary marker detections.
            self._stop_robot_now()
            if not self._wait_sim_duration(0.40):
                goal_handle.canceled()
                return result

            with self._lock:
                localized = self._estimator.localized
            if not localized:
                result.error_msg = 'Failed to localize from ArUco markers.'
                goal_handle.abort()
                return result

            # 3) Plan and publish /planned_path BEFORE any linear.x != 0 command.
            path_msg = self._call_planner(goal_handle.request.pose)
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
                hold_duration_sec=3.2,
            )

            # 4) Execute path following and precision stopping.
            last_fb_sec = nav_start_sec
            while rclpy.ok():
                with self._lock:
                    if self._cancel_requested or goal_handle.is_cancel_requested:
                        self._stop_robot_now()
                        goal_handle.canceled()
                        return result
                    pose = self._estimator.map_pose
                    v_odom = self._estimator.v_odom
                    w_odom = self._estimator.w_odom

                now_sec = self._sim_now_sec()
                elapsed = now_sec - nav_start_sec
                allow_reapproach = True

                v_cmd, w_cmd = controller.step(
                    pose, v_odom, w_odom, now_sec, allow_reapproach=allow_reapproach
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
            result.error_msg = ''
            goal_handle.succeed()
            return result
        finally:
            with self._lock:
                if self._goal_seq == my_goal_seq:
                    self._goal_active = False
                    self._desired_v = 0.0
                    self._desired_w = 0.0
            self._cmd_pub.publish(Twist())


def main(args=None):
    rclpy.init(args=args)
    node = StarterNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node._cmd_pub.publish(Twist())
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
