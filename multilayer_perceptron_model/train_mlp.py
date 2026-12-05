"""Train the MLP on fuzzy_dataset.csv; saves mlp.pt, mlp.npz and the loss curves in this folder."""
import csv
import math
import time

import numpy as np
import torch
from torch import nn

SEED = 0
HIDDEN = 32
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
MAX_EPOCHS = 300
PATIENCE = 20
W_MAX = 3.49


class MLP(nn.Module):
    """2 inputs -> 32 -> 32 -> 1 output."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, 1), nn.Tanh(),
        )

    def forward(self, x):
        return W_MAX * self.net(x)


def load_data():
    """Read the CSV and cut it by step, in time order: 70 % train, 15 % validation, 15 % test."""
    with open('multilayer_perceptron_model/fuzzy_dataset.csv') as f:
        rows = np.array([[float(v) for v in r] for r in list(csv.reader(f))[1:]])
    step, e, de_dt, w = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]

    x = torch.tensor(np.stack([e / math.pi, de_dt / W_MAX], axis=1), dtype=torch.float32)
    y = torch.tensor(w, dtype=torch.float32).unsqueeze(1)

    n_steps = int(step.max()) + 1
    end_train = round(0.70 * n_steps)
    end_val = end_train + round(0.15 * n_steps)
    train = step < end_train
    val = (step >= end_train) & (step < end_val)
    test = step >= end_val
    return x[train], y[train], x[val], y[val], x[test], y[test]


def main():
    torch.manual_seed(SEED)
    x_train, y_train, x_val, y_val, x_test, y_test = load_data()
    print(f'samples: train {len(x_train)}, validation {len(x_val)}, test {len(x_test)}')

    model = MLP()
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    batches = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_train, y_train), batch_size=BATCH_SIZE,
        shuffle=True, generator=torch.Generator().manual_seed(SEED))

    train_curve, val_curve = [], []
    best_val, best_epoch = float('inf'), 0
    start = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        for xb, yb in batches:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            train_curve.append(loss_fn(model(x_train), y_train).item())
            val_curve.append(loss_fn(model(x_val), y_val).item())

        if val_curve[-1] < best_val:
            best_val, best_epoch = val_curve[-1], epoch
            torch.save(model.state_dict(), 'multilayer_perceptron_model/mlp.pt')
        if epoch - best_epoch >= PATIENCE:
            break
    print(f'stopped at epoch {epoch}, best epoch {best_epoch}, {time.time() - start:.0f} s')
    model.load_state_dict(torch.load('multilayer_perceptron_model/mlp.pt'))

    with torch.no_grad():
        error = (model(x_test) - y_test).numpy()
    y = y_test.numpy()
    rmse = np.sqrt(np.mean(error ** 2))
    mae = np.mean(np.abs(error))
    r2 = 1 - np.sum(error ** 2) / np.sum((y - y.mean()) ** 2)
    print(f'test: RMSE {rmse:.4f} rad/s, MAE {mae:.4f} rad/s, '
          f'max {np.max(np.abs(error)):.3f} rad/s, R² {r2:.4f}')

    linear = [model.net[0], model.net[2], model.net[4]]
    np.savez('multilayer_perceptron_model/mlp.npz', e_scale=math.pi, de_scale=W_MAX, w_max=W_MAX,
             **{f'W{i}': layer.weight.detach().numpy() for i, layer in enumerate(linear, 1)},
             **{f'b{i}': layer.bias.detach().numpy() for i, layer in enumerate(linear, 1)})

    np.savez('multilayer_perceptron_model/training_curves.npz', train=train_curve, val=val_curve, best=best_epoch)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 4))
    plt.semilogy(range(1, epoch + 1), train_curve, label='training')
    plt.semilogy(range(1, epoch + 1), val_curve, label='validation')
    plt.axvline(best_epoch, color='k', ls='--', lw=1, label=f'best epoch ({best_epoch})')
    plt.xlabel('epoch')
    plt.ylabel('MSE [(rad/s)²]')
    plt.title('MLP training')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('multilayer_perceptron_model/training_loss.png', dpi=120)


if __name__ == '__main__':
    main()
