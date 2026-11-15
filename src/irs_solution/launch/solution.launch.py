from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    # Оба узла используют время симуляции из /clock через use_sim_time.
    return LaunchDescription([
        Node(
            package='irs_solution',
            executable='starter_node',
            name='participant_starter',
            parameters=[{'use_sim_time': True}],
            output='screen',
        ),
        Node(
            package='irs_solution',
            executable='planner_node',
            name='participant_planner',
            parameters=[{'use_sim_time': True}],
            output='screen',
        ),
    ])
