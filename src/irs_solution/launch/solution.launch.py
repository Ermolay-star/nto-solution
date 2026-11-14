from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='irs_solution',
            executable='starter_node',
            name='participant_starter',
            parameters=[{'use_sim_time': True}],
            output='screen',
        ),
    ])
