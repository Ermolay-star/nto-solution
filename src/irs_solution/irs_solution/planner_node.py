"""ROS 2 path planning action server (/compute_path_to_pose) and /planned_path publisher."""

import math
import threading
import time
from typing import Optional

from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import ComputePathToPose
from nav_msgs.msg import OccupancyGrid, Path
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
import tf2_ros

from .math_utils import quat_to_yaw, yaw_to_quat
from .planning import GridData, SafeMapModel, plan_safe_path


class PlannerNode(Node):
    """Builds obstacle-free paths in map frame and publishes /planned_path."""

    def __init__(self):
        super().__init__('participant_planner')
        self._lock = threading.Lock()
        self._raw_map: Optional[GridData] = None
        self._costmap: Optional[GridData] = None
        self._map_model: Optional[SafeMapModel] = None

        self._cb_group = ReentrantCallbackGroup()
        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, self)

        latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(OccupancyGrid, '/map', self._on_map, latched)
        self.create_subscription(OccupancyGrid, '/global_costmap/costmap', self._on_costmap, latched)

        self._path_pub = self.create_publisher(Path, '/planned_path', 10)
        self._plan_server = ActionServer(
            self,
            ComputePathToPose,
            '/compute_path_to_pose',
            execute_callback=self._on_plan,
            goal_callback=self._accept_goal,
            cancel_callback=self._accept_cancel,
            callback_group=self._cb_group,
        )
        self.get_logger().info('Planner node ready.')

    @staticmethod
    def _accept_goal(_request) -> GoalResponse:
        return GoalResponse.ACCEPT

    @staticmethod
    def _accept_cancel(_goal_handle) -> CancelResponse:
        return CancelResponse.ACCEPT

    def _on_map(self, msg: OccupancyGrid) -> None:
        if msg.info.width == 0 or msg.info.height == 0 or msg.info.resolution <= 0.0:
            return
        if len(msg.data) != int(msg.info.width) * int(msg.info.height):
            return
        grid = GridData.from_ros_msg(msg)
        with self._lock:
            self._raw_map = grid
            self._rebuild_model_locked()

    def _on_costmap(self, msg: OccupancyGrid) -> None:
        if msg.info.width == 0 or msg.info.height == 0 or msg.info.resolution <= 0.0:
            return
        if len(msg.data) != int(msg.info.width) * int(msg.info.height):
            return
        grid = GridData.from_ros_msg(msg)
        with self._lock:
            self._costmap = grid
            self._rebuild_model_locked()

    def _rebuild_model_locked(self) -> None:
        if self._raw_map is None and self._costmap is None:
            return
        self._map_model = SafeMapModel(self._raw_map, self._costmap)

    def _lookup_robot_start(self, timeout_sec: float = 1.5) -> Optional[tuple[float, float]]:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            try:
                tf = self._tf_buffer.lookup_transform(
                    'map', 'base_footprint', rclpy.time.Time()
                )
                return (
                    float(tf.transform.translation.x),
                    float(tf.transform.translation.y),
                )
            except Exception:
                time.sleep(0.05)
        return None

    def _on_plan(self, goal_handle):
        result = ComputePathToPose.Result()

        # Wait briefly for raw /map (preferred over costmap-only) if node just booted.
        deadline = time.monotonic() + 3.0
        raw_map_wait_deadline = time.monotonic() + 1.5
        map_model: Optional[SafeMapModel] = None
        while time.monotonic() < deadline:
            with self._lock:
                map_model = self._map_model
                has_raw = self._raw_map is not None
            if map_model is not None and (has_raw or time.monotonic() >= raw_map_wait_deadline):
                break
            time.sleep(0.05)

        if map_model is None:
            result.error_code = getattr(ComputePathToPose.Result, 'UNKNOWN', 1)
            result.error_msg = 'Map and costmap are not available yet.'
            goal_handle.abort()
            return result

        req = goal_handle.request
        if req.use_start:
            start_xy = (
                float(req.start.pose.position.x),
                float(req.start.pose.position.y),
            )
        else:
            start_xy = self._lookup_robot_start()
            if start_xy is None:
                result.error_code = getattr(ComputePathToPose.Result, 'TF_ERROR', 3)
                result.error_msg = 'Could not resolve TF map -> base_footprint.'
                goal_handle.abort()
                return result

        goal_pos = req.goal.pose.position
        goal_ori = req.goal.pose.orientation
        goal_xy = (float(goal_pos.x), float(goal_pos.y))
        goal_yaw = quat_to_yaw(
            float(goal_ori.x), float(goal_ori.y), float(goal_ori.z), float(goal_ori.w)
        )
        if not (
            math.isfinite(start_xy[0])
            and math.isfinite(start_xy[1])
            and math.isfinite(goal_xy[0])
            and math.isfinite(goal_xy[1])
            and math.isfinite(goal_yaw)
        ):
            result.error_code = getattr(ComputePathToPose.Result, 'NO_VALID_PATH', 9)
            result.error_msg = 'Non-finite start or goal pose.'
            goal_handle.abort()
            return result

        with self._lock:
            map_model = self._map_model
        waypoints = plan_safe_path(map_model, start_xy, goal_xy, goal_yaw, sample_step=0.05)
        if not waypoints:
            result.error_code = getattr(ComputePathToPose.Result, 'NO_VALID_PATH', 9)
            result.error_msg = f'Failed to plan safe path from {start_xy} to {goal_xy}.'
            goal_handle.abort()
            return result

        clock_deadline = time.monotonic() + 2.0
        now_time = self.get_clock().now()
        while now_time.nanoseconds <= 0 and rclpy.ok() and time.monotonic() < clock_deadline:
            time.sleep(0.02)
            now_time = self.get_clock().now()
        stamp = now_time.to_msg()
        path = Path()
        path.header.stamp = stamp
        path.header.frame_id = 'map'

        for px, py, pyaw in waypoints:
            ps = PoseStamped()
            ps.header.stamp = stamp
            ps.header.frame_id = 'map'
            ps.pose.position.x = float(px)
            ps.pose.position.y = float(py)
            ps.pose.position.z = 0.0
            qx, qy, qz, qw = yaw_to_quat(pyaw)
            ps.pose.orientation.x = qx
            ps.pose.orientation.y = qy
            ps.pose.orientation.z = qz
            ps.pose.orientation.w = qw
            path.poses.append(ps)

        self._path_pub.publish(path)
        self.get_logger().info(
            f'Published /planned_path with {len(path.poses)} poses from '
            f'({start_xy[0]:.2f}, {start_xy[1]:.2f}) to ({goal_xy[0]:.2f}, {goal_xy[1]:.2f}).'
        )

        result.path = path
        result.error_code = getattr(ComputePathToPose.Result, 'NONE', 0)
        result.error_msg = ''
        goal_handle.succeed()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = PlannerNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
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
