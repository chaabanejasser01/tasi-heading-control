"""Figures for the paper (paper/figures/)."""
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'tasi_control'))
from tasi_control.fuzzy_controller import (DE_PEAKS, E_PEAKS, LABELS, RULES, W_PEAKS,  # noqa: E402
                                           W_SAMPLES, defuzzify, fuzzify, fuzzy_omega,
                                           infer, triangle)

OUT = 'paper/figures'
BLUE, ORANGE, GREY, RED, GREEN = '#1f5f99', '#d98a12', '#56646f', '#b2433b', '#2e7d46'
SET_COLORS = ['#b2433b', '#e08a3c', '#56646f', '#4a8fc7', '#1f5f99']
plt.rcParams.update({'font.size': 13, 'font.family': 'DejaVu Sans', 'axes.titlesize': 13})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def box(ax, x, y, w, h, text, color='black', fill='white', size=12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='square,pad=0.02',
                                ec=color, fc=fill, lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=size)


def arrow(ax, x0, y0, x1, y1, color='black', ls='-'):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='-|>', color=color, lw=1.0, ls=ls))


def flowchart():
    """Offline learning pipeline (left) and online control loop (right)."""
    fig, ax = plt.subplots(figsize=(7.2, 8.0))
    ax.set_xlim(0, 10), ax.set_ylim(0.8, 11.4), ax.axis('off')
    ax.text(2.45, 11.1, '(a) Offline: data and learning', ha='center')
    ax.text(7.55, 11.1, '(b) Online: control loop (20 Hz)', ha='center')
    left = ['Tuned fuzzy controller drives\nthe robot in Gazebo\n(151 turns)',
            'Log (turn, e, de/dt, ω)\n9,000 samples, 20 Hz',
            'Pre-processing: scale\ne/π, (de/dt)/3.49',
            'Split by turn, in time order\n70 % / 15 % / 15 %',
            'Train MLP 2-32-32-1\nMSE, Adam, early stopping',
            'Test on 22 unseen turns\nRMSE, MAE, R²']
    right = ['Heading θ from odometry\nθ = 2·atan2(qz, qw)',
             'Error e = wrap(θref − θ)\nde/dt = (e − e_prev)/Δt',
             'Controller: PD, fuzzy\n(Mamdani) or MLP',
             'Saturation |ω| ≤ 3.49 rad/s',
             'Command ω → robot\n(ROS 2 /cmd_vel)',
             'Step tests 30°, 90°, 170°\nrise, overshoot, settling']
    ys = [9.55, 7.85, 6.15, 4.45, 2.75, 1.05]
    for col, (x, items, color) in enumerate(((0.1, left, 'black'), (5.5, right, 'black'))):
        for k, (y, t) in enumerate(zip(ys, items)):
            box(ax, x, y, 4.2, 1.25, t, color=color, size=10.5)
            if k:
                arrow(ax, x + 2.1, ys[k - 1], x + 2.1, y + 1.25)
    ax.plot([9.7, 9.9, 9.9], [3.37, 3.37, 10.17], color='black', lw=1.0)
    arrow(ax, 9.9, 10.17, 9.72, 10.17)
    arrow(ax, 4.3, 3.37, 5.5, 6.6, ls='--')
    ax.text(4.9, 5.0, 'deploy (NumPy)', color='black', fontsize=10, ha='center', va='center',
            rotation=63, bbox=dict(fc='white', ec='none', pad=1))
    save(fig, 'fig1_flowchart.png')


def architecture():
    """(a) Mamdani fuzzy controller, (b) MLP."""
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.set_xlim(0, 10), ax.set_ylim(0, 8.6), ax.axis('off')
    ax.text(0.0, 8.3, '(a) Fuzzy controller (Mamdani)')
    ax.text(0.05, 6.7, 'e (deg)\nde/dt\n(rad/s)', ha='left', va='center', fontsize=11)
    box(ax, 1.3, 6.05, 2.1, 1.3, 'Fuzzification\n5 triangles\nper input', size=10)
    box(ax, 3.75, 6.05, 2.5, 1.3, 'Inference\n25 rules\nAND = min\nimplication = min', size=10)
    box(ax, 3.75, 7.55, 2.5, 0.55, 'Rule base (Table I)', size=10.5)
    box(ax, 6.6, 6.05, 2.5, 1.3, 'Max aggregation\n+ centroid\ndefuzzification', size=10)
    arrow(ax, 0.85, 6.7, 1.3, 6.7)
    arrow(ax, 3.4, 6.7, 3.75, 6.7)
    arrow(ax, 5.0, 7.55, 5.0, 7.35)
    arrow(ax, 6.25, 6.7, 6.6, 6.7)
    arrow(ax, 9.1, 6.7, 9.55, 6.7)
    ax.text(9.6, 6.7, 'ω', va='center', fontsize=13)

    ax.text(0.0, 5.2, '(b) MLP 2-32-32-1 (1,185 parameters)')
    cols = [(0.9, 2, ['e/π', '(de/dt)/3.49']), (3.6, 7, None), (6.2, 7, None), (8.6, 1, ['ω'])]
    pos = []
    for x, n, _ in cols:
        ys = [2.4] if n == 1 else [2.4 - (k - (n - 1) / 2) * (0.5 if n == 7 else 1.1)
                                   for k in range(n)]
        pos.append([(x, y) for y in ys])
    for a, b in zip(pos[:-1], pos[1:]):
        for (x0, y0) in a:
            for (x1, y1) in b:
                ax.plot([x0, x1], [y0, y1], color='#c9d3dc', lw=0.6, zorder=1)
    for k, ((x, n, names), ps) in enumerate(zip(cols, pos)):
        for i, (px, py) in enumerate(ps):
            ax.add_patch(plt.Circle((px, py), 0.17, fc='#d9d9d9' if k in (1, 2) else 'white',
                                    ec='black', lw=1.0, zorder=2))
            if names:
                ax.text(px + (-0.3 if k == 0 else 0.3), py, names[i],
                        ha='right' if k == 0 else 'left', va='center', fontsize=11.5)
    for x, t in ((0.9, 'input (2)'), (3.6, 'hidden 1\n32 ReLU'), (6.2, 'hidden 2\n32 ReLU'),
                 (8.6, 'output (1)\n3.49·tanh')):
        ax.text(x, 4.45, t, ha='center', va='center', fontsize=11)
    ax.text(4.9, 0.25, 'parameters: (2·32 + 32) + (32·32 + 32) + (32 + 1) = 1,185',
            ha='center', fontsize=11)
    save(fig, 'fig2_architecture.png')


def membership():
    """Membership functions of e, de/dt and ω."""
    fig, axs = plt.subplots(3, 1, figsize=(7.2, 7.4))
    specs = [(axs[0], E_PEAKS, np.linspace(-90, 90, 721), 'error e (deg)'),
             (axs[1], DE_PEAKS, np.linspace(-15, 15, 601), 'de/dt (rad/s)'),
             (axs[2], W_PEAKS, np.linspace(-3.49, 3.49, 601), 'command ω (rad/s)')]
    for ax, peaks, xs, unit in specs:
        for i, lab in enumerate(LABELS):
            if peaks is W_PEAKS:
                ys = [max(0.0, 1 - abs(v - peaks[i]) / (peaks[1] - peaks[0])) for v in xs]
            else:
                ys = [triangle(v, peaks, i) for v in xs]
            ax.plot(xs, ys, color=SET_COLORS[i], lw=2, label=lab)
        ax.set_xlabel(unit)
        ax.set_ylabel('μ')
        ax.set_ylim(-0.03, 1.12)
        ax.grid(alpha=0.3)
    axs[0].legend(ncol=5, loc='upper center', fontsize=11, bbox_to_anchor=(0.5, 1.33))
    fig.tight_layout()
    save(fig, 'fig3_membership.png')


def training():
    """Training and validation loss per epoch."""
    c = np.load('multilayer_perceptron_model/training_curves.npz')
    ep = np.arange(1, len(c['train']) + 1)
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.semilogy(ep, c['train'], color=BLUE, lw=2, label='training')
    ax.semilogy(ep, c['val'], color=ORANGE, lw=2, label='validation')
    ax.axvline(int(c['best']), color='k', ls='--', lw=1.2,
               label=f'best epoch ({int(c["best"])})')
    ax.set_xlabel('epoch')
    ax.set_ylabel('MSE loss ((rad/s)²)')
    ax.grid(alpha=0.3, which='both')
    ax.legend()
    fig.tight_layout()
    save(fig, 'fig4_training.png')


def mlp_forward(p, e, de_dt):
    x = np.stack([e / p['e_scale'], de_dt / p['de_scale']], axis=-1)
    h = np.maximum(0, x @ p['W1'].T + p['b1'])
    h = np.maximum(0, h @ p['W2'].T + p['b2'])
    return p['w_max'] * np.tanh(h @ p['W3'].T + p['b3'])[..., 0]


def surface():
    """Fuzzy surface and |MLP - fuzzy| over the whole input plane."""
    p = dict(np.load('multilayer_perceptron_model/mlp.npz'))
    E, DE = np.meshgrid(np.linspace(-math.pi, math.pi, 61), np.linspace(-3.49, 3.49, 61))
    w_fz = np.vectorize(lambda e, d: fuzzy_omega(math.degrees(e), d))(E, DE)
    w_nn = mlp_forward(p, E, DE)
    print(f'whole plane (61 x 61): RMSE {np.sqrt(np.mean((w_nn - w_fz) ** 2)):.3f} rad/s, '
          f'max {np.abs(w_nn - w_fz).max():.2f} rad/s')
    step, e, de_dt, _ = np.loadtxt('multilayer_perceptron_model/fuzzy_dataset.csv', delimiter=',', skiprows=1).T
    train = step < round(0.70 * (int(step.max()) + 1))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6))
    c0 = axs[0].contourf(np.degrees(E), DE, w_fz, levels=21, cmap='coolwarm',
                         vmin=-3.49, vmax=3.49)
    fig.colorbar(c0, ax=axs[0], label='ω (rad/s)', shrink=0.9)
    axs[0].set_title('(a) fuzzy output ω')
    c1 = axs[1].contourf(np.degrees(E), DE, np.abs(w_nn - w_fz), levels=21, cmap='viridis')
    fig.colorbar(c1, ax=axs[1], label='|error| (rad/s)', shrink=0.9)
    axs[1].plot(np.degrees(e[train]), de_dt[train], 'w.', ms=1, alpha=0.4)
    axs[1].set_title('(b) |MLP − fuzzy| (dots: training)')
    for ax in axs:
        ax.set_xlabel('e (deg)')
    axs[0].set_ylabel('de/dt (rad/s)')
    axs[1].set_ylabel('de/dt (rad/s)')
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.75)
    save(fig, 'fig5_surface.png')


def step170():
    """170° step in Gazebo, the three controllers."""
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True)
    for name, label, color, ls in (('pid', 'PD', RED, '-'), ('fuzzy', 'fuzzy', BLUE, '-'),
                                   ('nn', 'MLP', ORANGE, '--')):
        d = np.genfromtxt(f'results/cmp_{name}_170.csv', delimiter=',', names=True)
        a.plot(d['t'], np.degrees(np.unwrap(np.radians(d['theta_deg']))), color=color, ls=ls, lw=2, label=label)
        b.plot(d['t'], d['w_cmd'], color=color, ls=ls, lw=2, label=label)
    a.axhline(170, color='k', ls=':', lw=1.2, label='target')
    a.axhspan(0.98 * 170, 1.02 * 170, color='k', alpha=0.07)
    a.set_ylabel('heading θ (deg)')
    a.set_ylim(0, 225)
    b.set_xlim(0, 4.5)
    a.legend(loc='lower right', fontsize=11)
    b.axhline(3.49, color=GREY, ls=':', lw=1)
    b.axhline(-3.49, color=GREY, ls=':', lw=1)
    b.set_ylabel('command ω (rad/s)')
    b.set_xlabel('time (s)')
    for ax in (a, b):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, 'fig6_step170.png')


def tuning():
    """Tuning runs on the 90° step in Gazebo: (a) P / PD / PI, (b) fuzzy before and after."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for f, label, color, ls in (('p_only_kp1.0', 'P, Kp = 1', GREY, ':'),
                                ('p_only_kp3.0', 'P, Kp = 3', ORANGE, '--'),
                                ('pi_ki1.0', 'PI, Kp = 3, Ki = 1', RED, '-.'),
                                ('pd_kd0.2', 'PD, Kp = 3, Kd = 0.2 (kept)', BLUE, '-')):
        d = np.genfromtxt(f'results/{f}.csv', delimiter=',', names=True)
        a.plot(d['t'], d['theta_deg'], color=color, ls=ls, lw=2, label=label)
    for f, label, color, ls in (('fuzzy_v1', 'first version', GREY, '--'),
                                ('fuzzy_tuned', 'tuned (kept)', BLUE, '-')):
        d = np.genfromtxt(f'results/{f}.csv', delimiter=',', names=True)
        b.plot(d['t'], d['theta_deg'], color=color, ls=ls, lw=2, label=label)
    a.set_title('(a) P, PI and PD')
    b.set_title('(b) fuzzy controller')
    a.set_ylabel('heading θ (deg)')
    for ax in (a, b):
        ax.axhline(90, color='k', ls=':', lw=1.2)
        ax.axhspan(0.98 * 90, 1.02 * 90, color='k', alpha=0.07)
        ax.set_xlim(0, 5)
        ax.set_xlabel('time (s)')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, 'fig7_tuning.png')


def steps_small():
    """30° and 90° steps in Gazebo, the three controllers."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, amp in zip(axes, (30, 90)):
        for name, label, color, ls in (('pid', 'PD', RED, '-'), ('fuzzy', 'fuzzy', BLUE, '-'),
                                       ('nn', 'MLP', ORANGE, '--')):
            d = np.genfromtxt(f'results/cmp_{name}_{amp}.csv', delimiter=',', names=True)
            ax.plot(d['t'], d['theta_deg'], color=color, ls=ls, lw=2, label=label)
        ax.axhline(amp, color='k', ls=':', lw=1.2)
        ax.axhspan(0.98 * amp, 1.02 * amp, color='k', alpha=0.07)
        ax.set_title(f'{amp}° turn')
        ax.set_xlim(0, 3)
        ax.set_xlabel('time (s)')
        ax.set_ylabel('heading θ (deg)')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, 'fig8_steps_30_90.png')


def fuzzy_example():
    """One fuzzy decision: e = 30°, de/dt = -2 rad/s -> 4 rules -> centroid."""
    e, de = 30.0, -2.0
    mu_e, mu_de = fuzzify(e, E_PEAKS), fuzzify(de, DE_PEAKS)
    combined = infer(mu_e, mu_de)
    w = defuzzify(combined)
    ws = np.array(W_SAMPLES)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for k, lab in enumerate(LABELS):
        ax.plot(ws, [triangle(v, W_PEAKS, k) for v in ws], color=SET_COLORS[k], lw=1, ls=':')
    for i in range(5):
        for j in range(5):
            st = min(mu_e[i], mu_de[j])
            if st > 0:
                out = LABELS.index(RULES[i][j])
                clip = [min(st, triangle(v, W_PEAKS, out)) for v in ws]
                ax.plot(ws, clip, color=SET_COLORS[out], lw=1.5)
                print(f'rule ({LABELS[i]}, {LABELS[j]}) -> {RULES[i][j]}  strength {st:.2f}')
    ax.fill_between(ws, combined, color=GREY, alpha=0.25, label='combined (max)')
    ax.axvline(w, color='k', lw=2, label=f'centroid ω = {w:.2f} rad/s')
    for k, lab in enumerate(LABELS):
        ax.text(W_PEAKS[k], 1.04, lab, ha='center', color=SET_COLORS[k], fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel('command ω (rad/s)')
    ax.set_ylabel('μ')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.08), ncol=2, fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, 'fig9_fuzzy_example.png')
    print(f'example: e = 30°, de/dt = -2 -> ω = {w:.3f} rad/s')


def test_fit():
    """Network vs fuzzy on the test turns: one turn in time, and all test samples."""
    p = dict(np.load('multilayer_perceptron_model/mlp.npz'))
    step, e, de_dt, w_fz = np.loadtxt('multilayer_perceptron_model/fuzzy_dataset.csv', delimiter=',', skiprows=1).T
    n_steps = int(step.max()) + 1
    test = step >= round(0.70 * n_steps) + round(0.15 * n_steps)
    w_nn = mlp_forward(p, e, de_dt)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={'width_ratios': [1.4, 1]})
    m = step == 147
    t = np.arange(m.sum()) / 20
    a.plot(t, w_fz[m], 'o', color=BLUE, ms=3, label='fuzzy (label)')
    a.plot(t, w_nn[m], color=ORANGE, lw=2, label='network')
    a.set_title(f'(a) one test turn ({np.degrees(e[m][0]):.0f}°)')
    a.set_xlabel('time (s)')
    a.set_ylabel('ω (rad/s)')
    a.legend(fontsize=10)
    a.grid(alpha=0.3)
    b.plot(w_fz[test], w_nn[test], 'o', color=BLUE, ms=2, alpha=0.35)
    b.plot([-3.2, 3.2], [-3.2, 3.2], color=GREY, lw=1.2, label='network = fuzzy')
    b.set_title(f'(b) all {test.sum():,} test samples')
    b.set_xlabel('fuzzy ω (rad/s)')
    b.set_ylabel('network ω (rad/s)')
    b.set_aspect('equal')
    b.legend(loc='lower right', fontsize=10)
    b.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, 'fig10_test_fit.png')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    flowchart()
    architecture()
    membership()
    training()
    surface()
    step170()
    tuning()
    steps_small()
    fuzzy_example()
    test_fit()
    print('saved in', OUT)
