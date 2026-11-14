"""Small ROS 2 scaffold. It observes inputs and deliberately does not navigate."""

import math

import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, CompressedImage, JointState, Range
from std_msgs.msg import Bool
from tf2_msgs.msg import TFMessage
from tf2_ros import TransformBroadcaster


class StarterNode(Node):
    """One place to start learning ROS topics, actions, and published outputs."""

    def __init__(self):
        super().__init__('participant_starter')
        self._ready = False
        self._inputs = {}
        self._last_report_ns = 0
        self._path = Path()
        self._action_group = ReentrantCallbackGroup()

        latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        for topic, msg_type in (
            ('/camera/image_raw/compressed', CompressedImage),
            ('/camera/camera_info', CameraInfo),
            ('/joint_states', JointState),
            ('/range/left', Range),
            ('/range/right', Range),
            ('/clock', Clock),
            ('/map', OccupancyGrid),
            ('/global_costmap/costmap', OccupancyGrid),
            ('/tf_static', TFMessage),
        ):
            qos = latched if topic in ('/map', '/global_costmap/costmap', '/tf_static') else qos_profile_sensor_data
            self.create_subscription(msg_type, topic, self._remember(topic), qos)
        self.create_subscription(Bool, '/simulation/ready', self._on_ready, latched)

        self._cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self._odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self._pose_pub = self.create_publisher(PoseStamped, '/solution/pose', 10)
        self._path_pub = self.create_publisher(Path, '/planned_path', 10)
        self._tf_pub = TransformBroadcaster(self)

        self._move_server = ActionServer(
            self,
            NavigateToPose,
            '/move_to_pose',
            execute_callback=self._on_move,
            goal_callback=self._accept_goal,
            cancel_callback=self._accept_cancel,
            callback_group=self._action_group,
        )
        self._plan_server = ActionServer(
            self,
            ComputePathToPose,
            '/compute_path_to_pose',
            execute_callback=self._on_plan,
            callback_group=self._action_group,
        )
        self.create_timer(0.1, self._publish_example_outputs)
        self.get_logger().info('Starter is running. It reads the simulator but does not drive.')

    def _remember(self, topic):
        def callback(message):
            self._inputs[topic] = message
        return callback

    def _on_ready(self, message):
        self._ready = message.data
        self.get_logger().info(f'Simulation ready: {self._ready}')

    @staticmethod
    def _accept_goal(_request):
        return GoalResponse.ACCEPT

    @staticmethod
    def _accept_cancel(_goal_handle):
        return CancelResponse.ACCEPT

    def _zero_pose(self):
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = 'map'
        pose.pose.orientation.w = 1.0
        return pose

    def _empty_path(self):
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = 'map'
        return path

    def _publish_example_outputs(self):
        """Publish zero-valued placeholders; replace these with estimates/control."""
        now = self.get_clock().now().to_msg()
        self._cmd_pub.publish(Twist())  # Safe stop; no controller is implemented.

        odom = Odometry()
        odom.header.stamp = now
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_footprint'
        odom.pose.pose.orientation.w = 1.0
        self._odom_pub.publish(odom)

        pose = self._zero_pose()
        self._pose_pub.publish(pose)
        self._path = self._empty_path()
        self._path_pub.publish(self._path)

        map_to_odom = TransformStamped()
        map_to_odom.header.stamp = now
        map_to_odom.header.frame_id = 'map'
        map_to_odom.child_frame_id = 'odom'
        map_to_odom.transform.rotation.w = 1.0

        odom_to_base = TransformStamped()
        odom_to_base.header.stamp = now
        odom_to_base.header.frame_id = 'odom'
        odom_to_base.child_frame_id = 'base_footprint'
        odom_to_base.transform.rotation.w = 1.0
        self._tf_pub.sendTransform([map_to_odom, odom_to_base])

        now_ns = self.get_clock().now().nanoseconds
        if now_ns - self._last_report_ns >= 5_000_000_000:
            self._last_report_ns = now_ns
            self.get_logger().info(
                f'Ready={self._ready}; received {len(self._inputs)}/9 input streams')

    def _on_move(self, goal_handle):
        """Action example: report a pose, then abort because motion is unimplemented."""
        target = goal_handle.request.pose.pose.position
        feedback = NavigateToPose.Feedback()
        feedback.current_pose = self._zero_pose()
        feedback.distance_remaining = math.hypot(target.x, target.y)
        feedback.navigation_time = Duration()
        goal_handle.publish_feedback(feedback)

        result = NavigateToPose.Result()
        result.error_msg = 'Starter only: implement localization, planning, and control.'
        goal_handle.abort()
        return result

    def _on_plan(self, goal_handle):
        """Action example: publish an empty path and report that planning is unimplemented."""
        result = ComputePathToPose.Result()
        result.path = self._empty_path()
        result.error_code = ComputePathToPose.Result.UNKNOWN
        result.error_msg = 'Starter only: implement a safe planner before returning a path.'
        self._path_pub.publish(result.path)
        goal_handle.abort()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = StarterNode()
    executor = MultiThreadedExecutor(num_threads=2)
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
