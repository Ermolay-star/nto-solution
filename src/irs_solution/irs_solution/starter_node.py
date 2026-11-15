"""Учебный узел: принимает данные симулятора и показывает интерфейс навигации."""

import math

import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, JointState, Range
from std_msgs.msg import Bool
from tf2_msgs.msg import TFMessage
from tf2_ros import TransformBroadcaster


class StarterNode(Node):
    """Заготовка для локализации, управления и приёма навигационных целей."""

    def __init__(self):
        super().__init__('participant_starter')
        self._ready = False
        self._inputs = {}
        self._last_report_ns = 0
        self._action_group = ReentrantCallbackGroup()

        # Карта и статические TF передаются с сохранением последнего сообщения.
        latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        # Каждый вход имеет отдельный callback: здесь можно добавить обработку датчика.
        self.create_subscription(CompressedImage, '/camera/image_raw/compressed', self._on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, '/camera/camera_info', self._on_camera_info, qos_profile_sensor_data)
        self.create_subscription(JointState, '/joint_states', self._on_joint_states, qos_profile_sensor_data)
        self.create_subscription(Range, '/range/left', self._on_left_range, qos_profile_sensor_data)
        self.create_subscription(Range, '/range/right', self._on_right_range, qos_profile_sensor_data)
        self.create_subscription(OccupancyGrid, '/map', self._on_map, latched)
        self.create_subscription(OccupancyGrid, '/global_costmap/costmap', self._on_costmap, latched)
        self.create_subscription(TFMessage, '/tf_static', self._on_tf_static, latched)
        self.create_subscription(Bool, '/simulation/ready', self._on_ready, latched)

        # Публикации и TF должны быть заменены реальными оценками и командами.
        self._cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self._odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self._tf_pub = TransformBroadcaster(self)
        # Клиент запрашивает путь у отдельного узла планирования.
        self._plan_client = ActionClient(
            self, ComputePathToPose, '/compute_path_to_pose', callback_group=self._action_group
        )

        # Этот сервер принимает текущую цель от проверяющей системы.
        self._move_server = ActionServer(
            self,
            NavigateToPose,
            '/move_to_pose',
            execute_callback=self._on_move,
            goal_callback=self._accept_goal,
            cancel_callback=self._accept_cancel,
            callback_group=self._action_group,
        )
        self.create_timer(0.1, self._publish_example_outputs)
        self.get_logger().info('Starter is running. It reads the simulator but does not drive.')

    def _on_image(self, message):
        self._inputs['/camera/image_raw/compressed'] = message

    def _on_camera_info(self, message):
        self._inputs['/camera/camera_info'] = message

    def _on_joint_states(self, message):
        self._inputs['/joint_states'] = message

    def _on_left_range(self, message):
        self._inputs['/range/left'] = message

    def _on_right_range(self, message):
        self._inputs['/range/right'] = message

    def _on_map(self, message):
        self._inputs['/map'] = message

    def _on_costmap(self, message):
        self._inputs['/global_costmap/costmap'] = message

    def _on_tf_static(self, message):
        self._inputs['/tf_static'] = message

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
        # Временная заглушка для feedback; это не оценка положения робота.
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = 'map'
        pose.pose.orientation.w = 1.0
        return pose

    def _publish_example_outputs(self):
        """Публикует нулевые заглушки до реализации одометрии и управления."""
        now = self.get_clock().now().to_msg()
        self._cmd_pub.publish(Twist())  # Нулевая скорость удерживает робота на месте.

        odom = Odometry()
        odom.header.stamp = now
        odom.header.frame_id = 'odom'
        odom.child_frame_id = 'base_footprint'
        odom.pose.pose.orientation.w = 1.0
        self._odom_pub.publish(odom)

        # Два динамических TF образуют цепочку map → odom → base_footprint.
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
                f'Ready={self._ready}; received {len(self._inputs)}/8 input streams')

    async def _on_move(self, goal_handle):
        """Передаёт цель планировщику; движение по пути пока не реализовано."""
        target = goal_handle.request.pose.pose.position
        # Демонстрационный feedback использует нулевую позу вместо локализации.
        feedback = NavigateToPose.Feedback()
        feedback.current_pose = self._zero_pose()
        feedback.distance_remaining = math.hypot(target.x, target.y)
        feedback.navigation_time = Duration()
        goal_handle.publish_feedback(feedback)

        result = NavigateToPose.Result()
        if not self._plan_client.wait_for_server(timeout_sec=2.0):
            result.error_msg = 'Planner action server is unavailable.'
            goal_handle.abort()
            return result

        plan_goal = ComputePathToPose.Goal()
        plan_goal.goal = goal_handle.request.pose
        # Стартовую позу планировщик должен определить по собственной оценке.
        plan_goal.use_start = False
        plan_handle = await self._plan_client.send_goal_async(plan_goal)
        if not plan_handle.accepted:
            result.error_msg = 'Planner rejected the goal.'
            goal_handle.abort()
            return result

        plan_response = await plan_handle.get_result_async()
        if plan_response.status != GoalStatus.STATUS_SUCCEEDED:
            result.error_msg = plan_response.result.error_msg or 'Planner could not compute a path.'
            goal_handle.abort()
            return result

        # Здесь участник должен начать движение по полученному пути.
        self.get_logger().info(f'Planner returned {len(plan_response.result.path.poses)} poses.')
        result.error_msg = 'Starter only: implement localization and path following.'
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
