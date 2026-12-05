"""MLP heading controller (weights from multilayer_perceptron_model/mlp.npz, forward pass in NumPy)."""
import math

import numpy as np
import rclpy

from tasi_control.controller_base import HeadingController, run


def mlp_forward(p, e, de_dt):
    """One decision of the network."""
    x = np.array([e / p['e_scale'], de_dt / p['de_scale']])
    h = np.maximum(0.0, p['W1'] @ x + p['b1'])
    h = np.maximum(0.0, p['W2'] @ h + p['b2'])
    return float(p['w_max'] * np.tanh(p['W3'] @ h + p['b3'])[0])


class NeuralNet(HeadingController):

    def __init__(self):
        super().__init__('nn')
        path = self.declare_parameter('model', 'multilayer_perceptron_model/mlp.npz').value
        self.p = dict(np.load(path))
        self.e_prev = None
        self.get_logger().info(f'loaded {path}')

    def compute(self, e, dt):
        de_dt = 0.0 if self.e_prev is None else (e - self.e_prev) / dt
        self.e_prev = e
        return mlp_forward(self.p, e, de_dt)


def main():
    rclpy.init()
    run(NeuralNet())


if __name__ == '__main__':
    main()
