"""Учебный сервер построения пути к целевой позе."""

import rclpy
from nav2_msgs.action import ComputePathToPose
from nav_msgs.msg import Path
from rclpy.action import ActionServer
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node


class PlannerNode(Node):
    def __init__(self):
        super().__init__('participant_planner')
        # Путь публикуется в системе координат map после запроса на планирование.
        self._path_pub = self.create_publisher(Path, '/planned_path', 10)
        self._plan_server = ActionServer(
            self,
            ComputePathToPose,
            '/compute_path_to_pose',
            execute_callback=self._on_plan,
        )

    def _on_plan(self, goal_handle):
        """Возвращает отказ, пока участник не реализует планировщик."""
        # Замените пустой Path маршрутом, построенным по карте к goal_handle.request.goal.
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = 'map'

        result = ComputePathToPose.Result()
        result.path = path
        result.error_code = ComputePathToPose.Result.UNKNOWN
        result.error_msg = 'Starter only: implement a safe planner before returning a path.'
        self._path_pub.publish(path)
        goal_handle.abort()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = PlannerNode()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
