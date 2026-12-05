"""Record the MLP dataset: the fuzzy controller drives random heading steps, (e, de/dt, w) is logged at 20 Hz."""
import csv
import math
import os
import random

import rclpy
from geometry_msgs.msg import Twist

from tasi_control.controller_base import run, wrap
from tasi_control.fuzzy_controller import Fuzzy


class Collector(Fuzzy):

    def __init__(self):
        super().__init__('collect')
        self.n_steps = self.declare_parameter('n_steps', 150).value
        self.hold = self.declare_parameter('hold', 3.0).value
        random.seed(self.declare_parameter('seed', 0).value)
        self.duration = self.n_steps * self.hold
        self.step_id = 0
        self.data = []
        self.create_timer(self.hold, self.new_target)

    def new_target(self):
        if self.target is None:
            return
        self.target = wrap(self.target + math.radians(random.uniform(-180.0, 180.0)))
        self.e_prev = None
        self.step_id += 1

    def compute(self, e, dt):
        w = super().compute(e, dt)
        self.data.append([self.step_id, e, self.de_dt, w])
        return w

    def finish(self):
        self.done = True
        self.cmd_pub.publish(Twist())
        os.makedirs(os.path.dirname(self.out) or '.', exist_ok=True)
        with open(self.out, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['step', 'e', 'de_dt', 'w'])
            writer.writerows(self.data)
        self.get_logger().info(f'{len(self.data)} samples ({self.step_id + 1} steps) -> {self.out}')


def main():
    rclpy.init()
    run(Collector())


if __name__ == '__main__':
    main()
