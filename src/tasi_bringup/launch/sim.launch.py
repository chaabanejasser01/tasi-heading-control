"""Warehouse world in Gazebo with robot r1, bridged to ROS 2 (gui:=false for headless)."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument,
                            IncludeLaunchDescription)
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    desc = get_package_share_directory('tasi_description')
    bringup = get_package_share_directory('tasi_bringup')
    gz_launch = os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
    world = 'warehouse.sdf'  # by name: the full path contains a space
    models_path = AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.join(desc, 'models'))
    worlds_path = AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.join(desc, 'worlds'))

    gazebo_gui = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gz_launch),
        launch_arguments={'gz_args': f'-r {world}'}.items(),
        condition=IfCondition(LaunchConfiguration('gui')))
    gazebo_headless = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gz_launch),
        launch_arguments={'gz_args': f'-r -s {world}'}.items(),
        condition=UnlessCondition(LaunchConfiguration('gui')))

    clock_bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge', name='clock_bridge',
        arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'], output='screen')

    robot_r1 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(bringup, 'launch', 'spawn_robot.launch.py')),
        launch_arguments={'name': 'r1', 'x': '-2.0', 'y': '2.0', 'yaw': '3.14159'}.items())

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        models_path, worlds_path, gazebo_gui, gazebo_headless, clock_bridge, robot_r1,
    ])
