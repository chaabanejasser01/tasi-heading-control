"""PID heading controller.

Usage: ros2 run tasi_control pid --ros-args -p kp:=3.0 -p ki:=0.0 -p kd:=0.2
"""
import rclpy

from tasi_control.controller_base import W_MAX, HeadingController, run


class PID(HeadingController):

    def __init__(self):
        super().__init__('pid')
        self.kp = self.declare_parameter('kp', 2.0).value
        self.ki = self.declare_parameter('ki', 0.0).value
        self.kd = self.declare_parameter('kd', 0.0).value
        self.integral = 0.0
        self.e_prev = None
        self.get_logger().info(f'PID  Kp={self.kp}  Ki={self.ki}  Kd={self.kd}')

    def compute(self, e, dt):
        p = self.kp * e

        de_dt = 0.0 if self.e_prev is None else (e - self.e_prev) / dt
        self.e_prev = e
        d = self.kd * de_dt

        w_unsat = p + self.ki * self.integral + d
        if abs(w_unsat) < W_MAX:  # anti-windup
            self.integral += e * dt
        i = self.ki * self.integral

        return p + i + d


def main():
    rclpy.init()
    run(PID())


if __name__ == '__main__':
    main()
