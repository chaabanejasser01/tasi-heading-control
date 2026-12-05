"""Linear least-squares baseline, same train/test split as train_mlp.py."""
import numpy as np

step, e, de_dt, w = np.loadtxt('multilayer_perceptron_model/fuzzy_dataset.csv', delimiter=',', skiprows=1).T
n_steps = int(step.max()) + 1
end_train = round(0.70 * n_steps)
end_val = end_train + round(0.15 * n_steps)
train, test = step < end_train, step >= end_val

X = np.stack([e / np.pi, de_dt / 3.49, np.ones_like(e)], axis=1)
coef, *_ = np.linalg.lstsq(X[train], w[train], rcond=None)
y, y_hat = w[test], np.clip(X[test] @ coef, -3.49, 3.49)
err = y_hat - y
print(f'a, b, c = {coef.round(4)}')
print(f'test: RMSE {np.sqrt(np.mean(err ** 2)):.3f} rad/s, MAE {np.mean(np.abs(err)):.3f} rad/s, '
      f'R² {1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2):.3f}')
