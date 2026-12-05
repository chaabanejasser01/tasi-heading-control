"""Spawn one amr_q3 robot in the running world, with its bridge and static TFs.

Usage: ros2 launch tasi_bringup spawn_robot.launch.py name:=r2 x:=-2.0 y:=0.0 yaw:=3.14159
"""
import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

WORLD = 'warehouse_world'

LIDARS = {
    'lidar_front': (0.3835, 0.2335, 0.19, 0.785398),
    'lidar_rear': (-0.3835, -0.2335, 0.19, -2.356194),
}


def robot_nodes(context):
    name = LaunchConfiguration('name').perform(context)
    x = LaunchConfiguration('x').perform(context)
    y = LaunchConfiguration('y').perform(context)
    yaw = LaunchConfiguration('yaw').perform(context)

    model_file = os.path.join(
        get_package_share_directory('tasi_description'), 'models', 'amr_q3', 'model.sdf')

    spawn = Node(
        package='ros_gz_sim', executable='create', output='screen',
        arguments=['-world', WORLD, '-file', model_file, '-name', name,
                   '-x', x, '-y', y, '-z', '0.10', '-Y', yaw])

    template = os.path.join(get_package_share_directory('tasi_bringup'), 'config', 'robot_bridge.yaml')
    with open(template) as f:
        bridge_cfg = f.read().replace('ROBOT', name)
    cfg_file = os.path.join(tempfile.gettempdir(), f'amr_bridge_{name}.yaml')
    with open(cfg_file, 'w') as f:
        f.write(bridge_cfg)

    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge', name='gz_bridge',
        namespace=name, output='screen',
        parameters=[{'config_file': cfg_file, 'use_sim_time': True}])

    static_tfs = [
        Node(package='tf2_ros', executable='static_transform_publisher',
             name=f'{lidar}_tf', namespace=name,
             arguments=['--x', str(px), '--y', str(py), '--z', str(pz), '--yaw', str(pyaw),
                        '--frame-id', 'base_footprint', '--child-frame-id', lidar],
             remappings=[('/tf_static', 'tf_static')],
             parameters=[{'use_sim_time': True}])
        for lidar, (px, py, pz, pyaw) in LIDARS.items()
    ]

    return [spawn, bridge, *static_tfs]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('name', default_value='r1', description='robot name = namespace'),
        DeclareLaunchArgument('x', default_value='-2.0', description='spawn x [m] (world frame)'),
        DeclareLaunchArgument('y', default_value='2.0', description='spawn y [m] (world frame)'),
        DeclareLaunchArgument('yaw', default_value='3.14159', description='spawn heading [rad]'),
        OpaqueFunction(function=robot_nodes),
    ])
