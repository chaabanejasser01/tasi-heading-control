"""Common ROS 2 node for the heading controllers: odometry, error, saturation, command and CSV log."""
import csv
import math
import os

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node

W_MAX = 3.49
WARMUP = 1.0


def yaw_from_quaternion(q):
    """Odometry gives the orientation as a quaternion (x, y, z, w)."""
    return 2.0 * math.atan2(q.z, q.w)


def wrap(angle):
    """Bring an angle back into [-π, +π]."""
    return math.atan2(math.sin(angle), math.cos(angle))


class HeadingController(Node):
    """Step test: start at the current heading, then ask for current + step_deg."""

    def __init__(self, name):
        super().__init__(name)
        self.step = math.radians(self.declare_parameter('step_deg', 90.0).value)
        self.duration = self.declare_parameter('duration', 8.0).value
        self.out = self.declare_parameter('out', f'results/{name}.csv').value
        self.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])

        self.cmd_pub = self.create_publisher(Twist, '/r1/cmd_vel', 10)
        self.create_subscription(Odometry, '/r1/odom', self.on_odom, 10)

        self.t_ready = None
        self.t0 = None
        self.t_prev = None
        self.target = None
        self.log = []
        self.done = False

    def compute(self, e, dt):
        raise NotImplementedError

    def on_odom(self, msg):
        if self.done:
            return
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        theta = yaw_from_quaternion(msg.pose.pose.orientation)

        if self.t_ready is None:
            self.t_ready = t
        if t - self.t_ready < WARMUP:
            self.cmd_pub.publish(Twist())
            return

        if self.t0 is None:
            self.t0, self.t_prev, self.theta0 = t, t, theta
            self.target = wrap(theta + self.step)
            self.get_logger().info(
                f'start: θ={math.degrees(theta):.1f}°  target={math.degrees(self.target):.1f}°')
            return

        dt = t - self.t_prev
        if dt <= 0.0:
            return
        self.t_prev = t

        e = wrap(self.target - theta)
        w = self.compute(e, dt)
        w = max(-W_MAX, min(W_MAX, w))

        cmd = Twist()
        cmd.angular.z = w
        self.cmd_pub.publish(cmd)

        self.log.append([t - self.t0, math.degrees(self.step),
                         math.degrees(wrap(theta - self.theta0)), math.degrees(e), w,
                         msg.twist.twist.angular.z])

        if t - self.t0 >= self.duration:
            self.finish()

    def finish(self):
        """Always end by stopping the robot: Gazebo keeps the last command forever."""
        self.done = True
        self.cmd_pub.publish(Twist())
        os.makedirs(os.path.dirname(self.out) or '.', exist_ok=True)
        with open(self.out, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['t', 'target_deg', 'theta_deg', 'error_deg', 'w_cmd', 'w_meas'])
            writer.writerows(self.log)
        self.get_logger().info(f'test finished, {len(self.log)} samples saved to {self.out}')


def run(controller):
    """Spin until the test is done; stop the robot even on Ctrl+C or a crash."""
    try:
        while rclpy.ok() and not controller.done:
            rclpy.spin_once(controller, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if not controller.done:
            controller.finish()
        controller.destroy_node()
        rclpy.try_shutdown()
