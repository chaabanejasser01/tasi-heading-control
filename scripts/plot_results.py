"""Plot step-test CSV files and print rise time, overshoot, settling time and IAE.

Usage: python3 scripts/plot_results.py a.csv b.csv -o out.png [-l label_a label_b]
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load(path):
    with open(path) as f:
        rows = [list(map(float, r)) for r in list(csv.reader(f))[1:]]
    cols = ['t', 'target', 'theta', 'error', 'w_cmd', 'w_meas']
    d = {c: [r[i] for r in rows] for i, c in enumerate(cols)}
    for i in range(1, len(d['theta'])):
        while d['theta'][i] - d['theta'][i - 1] > 180:
            d['theta'][i] -= 360
        while d['theta'][i] - d['theta'][i - 1] < -180:
            d['theta'][i] += 360
    return d


def metrics(d):
    t, th, target = d['t'], d['theta'], d['target'][0]
    rise = next((t[i] for i, v in enumerate(th) if v >= 0.9 * target), None)
    overshoot = max(0.0, (max(th) - target) / target * 100)
    band = 0.02 * abs(target)
    settle = None
    for i in range(len(th)):
        if all(abs(v - target) <= band for v in th[i:]):
            settle = t[i]
            break
    iae = sum(abs(e) * (t[i] - t[i - 1]) for i, e in enumerate(d['error']) if i > 0)
    return rise, overshoot, settle, target - th[-1], iae


def fmt(x, unit='s'):
    return '  never' if x is None else f'{x:6.2f}{unit}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('files', nargs='+')
    ap.add_argument('-o', '--out', default='results/comparison.png')
    ap.add_argument('-t', '--title', default='Heading step response')
    ap.add_argument('-l', '--labels', nargs='+', help='legend text, one per file')
    args = ap.parse_args()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                                   gridspec_kw={'height_ratios': [2, 1]})
    print(f'{"test":<22}{"rise":>9}{"overshoot":>11}{"settling":>10}{"final err":>11}{"IAE":>9}')
    for k, path in enumerate(args.files):
        d = load(path)
        name = os.path.splitext(os.path.basename(path))[0]
        label = args.labels[k] if args.labels else name
        rise, os_, settle, err, iae = metrics(d)
        print(f'{name:<22}{fmt(rise):>9}{os_:>10.1f}%{fmt(settle):>10}{err:>10.2f}°{iae:>9.1f}')
        ax1.plot(d['t'], d['theta'], label=label)
        ax2.plot(d['t'], d['w_cmd'], label=label)

    target = load(args.files[0])['target'][0]
    ax1.axhline(target, color='k', ls='--', lw=1, label='target')
    ax1.axhspan(0.98 * target, 1.02 * target, color='k', alpha=0.07, label='±2 % band')
    ax1.set_ylabel('heading θ [deg]')
    ax1.set_title(args.title)
    ax1.legend(loc='lower right')
    ax1.grid(alpha=0.3)
    for lim in (3.49, -3.49):
        ax2.axhline(lim, color='r', ls=':', lw=1)
    ax2.set_ylabel('command ω [rad/s]')
    ax2.set_xlabel('time [s]')
    ax2.grid(alpha=0.3)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f'figure saved: {args.out}')


if __name__ == '__main__':
    main()
