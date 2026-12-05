"""Mamdani fuzzy heading controller (min/max inference, centroid defuzzification)."""
import math

import rclpy

from tasi_control.controller_base import W_MAX, HeadingController, run

LABELS = ['NB', 'NS', 'Z', 'PS', 'PB']

E_PEAKS = [-45.0, -22.5, 0.0, 22.5, 45.0]  # deg
DE_PEAKS = [-10.0, -5.0, 0.0, 5.0, 10.0]  # rad/s
W_PEAKS = [-W_MAX, -W_MAX / 2, 0.0, W_MAX / 2, W_MAX]

# rows: e, columns: de/dt
RULES = [
    ['NB', 'NB', 'NB', 'NS', 'Z'],
    ['NB', 'NS', 'NS', 'Z', 'PS'],
    ['NB', 'NS', 'Z', 'PS', 'PB'],
    ['NS', 'Z', 'PS', 'PS', 'PB'],
    ['Z', 'PS', 'PB', 'PB', 'PB'],
]

W_SAMPLES = [-W_MAX + 2 * W_MAX * k / 300 for k in range(301)]


def triangle(x, peaks, i):
    """Membership of x in set i: a triangle from the previous peak to the next one."""
    width = peaks[1] - peaks[0]
    if i == 0 and x <= peaks[0]:
        return 1.0
    if i == len(peaks) - 1 and x >= peaks[-1]:
        return 1.0
    return max(0.0, 1.0 - abs(x - peaks[i]) / width)


def fuzzify(x, peaks):
    """One number -> its degree in each of the 5 sets."""
    return [triangle(x, peaks, i) for i in range(len(peaks))]


def infer(mu_e, mu_de):
    """Fire the 25 rules and combine them."""
    combined = [0.0] * len(W_SAMPLES)
    for i in range(5):
        for j in range(5):
            strength = min(mu_e[i], mu_de[j])
            if strength == 0.0:
                continue
            out = LABELS.index(RULES[i][j])
            for k, w in enumerate(W_SAMPLES):
                clipped = min(strength, triangle(w, W_PEAKS, out))
                combined[k] = max(combined[k], clipped)
    return combined


def defuzzify(combined):
    """Centroid (center of gravity) of the combined shape."""
    area = sum(combined)
    if area == 0.0:
        return 0.0
    return sum(w * m for w, m in zip(W_SAMPLES, combined)) / area


def fuzzy_omega(e_deg, de_dt):
    """The whole controller in one call: (e in deg, de/dt in rad/s) -> ω in rad/s."""
    return defuzzify(infer(fuzzify(e_deg, E_PEAKS), fuzzify(de_dt, DE_PEAKS)))


class Fuzzy(HeadingController):

    def __init__(self, name='fuzzy'):
        super().__init__(name)
        self.e_prev = None

    def compute(self, e, dt):
        de_dt = 0.0 if self.e_prev is None else (e - self.e_prev) / dt
        self.e_prev = e
        self.de_dt = de_dt
        return fuzzy_omega(math.degrees(e), de_dt)


def main():
    rclpy.init()
    run(Fuzzy())


if __name__ == '__main__':
    main()
