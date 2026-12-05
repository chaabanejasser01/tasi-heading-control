"""Extra checks on the trained MLP: NumPy vs PyTorch, error over the input plane, timing."""
import math
import os
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'tasi_control'))
from tasi_control.fuzzy_controller import fuzzy_omega   # noqa: E402
from tasi_control.nn_controller import mlp_forward      # noqa: E402
from train_mlp import MLP, W_MAX, load_data             # noqa: E402

model = MLP()
model.load_state_dict(torch.load('multilayer_perceptron_model/mlp.pt'))
p = dict(np.load('multilayer_perceptron_model/mlp.npz'))


def nn_torch(e, de_dt):
    with torch.no_grad():
        return model(torch.tensor([[e / math.pi, de_dt / W_MAX]], dtype=torch.float32)).item()


grid = [(e, d) for e in np.linspace(-3, 3, 13) for d in np.linspace(-3, 3, 13)]
diff = max(abs(mlp_forward(p, e, d) - nn_torch(e, d)) for e, d in grid)
print(f'NumPy vs PyTorch, largest difference: {diff:.1e} rad/s')

E, DE = np.meshgrid(np.linspace(-math.pi, math.pi, 61), np.linspace(-W_MAX, W_MAX, 61))
w_fuzzy = np.vectorize(lambda e, d: fuzzy_omega(math.degrees(e), d))(E, DE)
w_nn = np.vectorize(lambda e, d: mlp_forward(p, e, d))(E, DE)
print(f'whole plane: RMSE {np.sqrt(np.mean((w_nn - w_fuzzy) ** 2)):.3f} rad/s')

fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, z, title in ((axs[0], w_fuzzy, 'fuzzy controller'),
                     (axs[1], w_nn, 'MLP')):
    c = ax.contourf(np.degrees(E), DE, z, levels=21, cmap='coolwarm', vmin=-W_MAX, vmax=W_MAX)
    ax.set_title(title)
fig.colorbar(c, ax=axs[:2], label='ω [rad/s]')
c = axs[2].contourf(np.degrees(E), DE, np.abs(w_nn - w_fuzzy), levels=21, cmap='viridis')
x_train = load_data()[0].numpy()
axs[2].plot(np.degrees(x_train[:, 0] * math.pi), x_train[:, 1] * W_MAX, 'w.', ms=1,
            alpha=0.4, label='training samples')
axs[2].legend(loc='upper right', markerscale=8)
axs[2].set_title('|MLP − fuzzy|')
fig.colorbar(c, ax=axs[2], label='|error| [rad/s]')
for ax in axs:
    ax.set_xlabel('error e [deg]')
    ax.set_ylabel('de/dt [rad/s]')
fig.savefig('multilayer_perceptron_model/nn_vs_fuzzy.png', dpi=120, bbox_inches='tight')


def ms_per_call(fn, n=2000):
    start = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - start) / n * 1000


print(f'time per decision: fuzzy {ms_per_call(lambda: fuzzy_omega(30.0, -0.7), 500):.3f} ms, '
      f'network PyTorch {ms_per_call(lambda: nn_torch(0.5, -0.7)):.3f} ms, '
      f'network NumPy {ms_per_call(lambda: mlp_forward(p, 0.5, -0.7)):.3f} ms')
