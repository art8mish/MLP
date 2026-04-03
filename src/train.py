from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from tqdm import tqdm


from layers import Linear, MSELoss
from mlp import MLP
from plots import save_training_plots

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def target_func(x: np.ndarray) -> np.ndarray:
    """f(x) = (x0^2, 3*x1, 5*x3 - x2, 3)."""
    x = x.astype(np.float64, copy=False)
    return np.array(
        [
            x[0] ** 2,
            3.0 * x[1],
            5.0 * x[3] - x[2],
            3.0,
        ],
        dtype=np.float64,
    )


def make_dataset(
    n_samples: int,
    func: Callable[[np.ndarray], np.ndarray],
    rng: np.random.Generator,
    sigma: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    X = rng.normal(0.0, sigma, size=(n_samples, 4)).astype(np.float64)
    Y = np.array([func(X[i]) for i in range(n_samples)])
    return X, Y


def batches(indices: np.ndarray, batch_size: int) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for start in range(0, len(indices), batch_size):
        out.append(indices[start : start + batch_size])
    return out


def calc_avg_loss(mlp: MLP, X: np.ndarray, Y: np.ndarray) -> float:
    total = 0.0
    for i in range(X.shape[0]):
        pred = mlp.forward(X[i])
        total += mlp.loss.forward(pred, Y[i])
    return total / X.shape[0]


def train(
    mlp: MLP,
    X: np.ndarray,
    Y: np.ndarray,
    *,
    num_epochs: int,
    batch_size: int,
    lr: float,
    l2_lambda: float,
    max_grad_norm: float,
    seed: int = 42,
) -> list[float]:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    epoch_losses: list[float] = []

    for _ in tqdm(range(num_epochs), desc="Epochs", unit="epoch"):
        indices = np.arange(n)
        rng.shuffle(indices)
        batch_indices = batches(indices, batch_size)
        epoch_sum = 0.0

        for b_idx in batch_indices:
            mlp.zero_grad()
            b_size = len(b_idx)

            for i in b_idx:
                x = X[i]
                y_true = Y[i]
                pred = mlp.forward(x)
                epoch_sum += mlp.loss.forward(pred, y_true)
                dout = mlp.loss.backward()
                mlp.backward(dout)

            mlp.scale_gradients(1.0 / b_size)
            mlp.add_l2_gradients(l2_lambda)
            mlp.clip_gradients(max_grad_norm)
            mlp.step(lr)

        epoch_losses.append(epoch_sum / n)

    return epoch_losses


def check_linear_mse_gradient() -> None:
    rng = np.random.default_rng(0)
    lin = Linear(4, 3, rng=rng)
    loss_fn = MSELoss()
    x = rng.normal(size=4)
    target = rng.normal(size=3)
    pred = lin.forward(x)
    loss_fn.forward(pred, target)
    lin.zero_grad()
    dout = loss_fn.backward()
    lin.backward(dout)

    eps = 1e-5
    for i in range(lin.W.shape[0]):
        for j in range(lin.W.shape[1]):
            lin.W[i, j] += eps
            lp = loss_fn.forward(lin.forward(x), target)
            lin.W[i, j] -= 2 * eps
            lm = loss_fn.forward(lin.forward(x), target)
            lin.W[i, j] += eps
            num = (lp - lm) / (2 * eps)
            assert np.isclose(lin.dW[i, j], num, rtol=1e-3, atol=1e-4), (i, j, lin.dW[i, j], num)
    print("check_linear_mse_gradient: OK")


def main() -> None:
    check_linear_mse_gradient()

    rng = np.random.default_rng(42)
    n_train = 5000
    n_test = 500
    X_train, Y_train = make_dataset(n_train, target_func, rng, sigma=1.0)
    X_test, Y_test = make_dataset(n_test, target_func, np.random.default_rng(123), sigma=1.0)

    hidden = 64
    mlp = MLP([4, hidden, hidden, 4], rng=rng)

    num_epochs = 80
    batch_size = 32
    lr = 0.05
    l2_lambda = 1e-4
    max_grad_norm = 1.0

    losses = train(
        mlp,
        X_train,
        Y_train,
        num_epochs=num_epochs,
        batch_size=batch_size,
        lr=lr,
        l2_lambda=l2_lambda,
        max_grad_norm=max_grad_norm,
        seed=7,
    )
    path1, path2 = save_training_plots(losses, RESULTS_DIR)
    print(f"Plots are saved: {path1}, {path2}")

if __name__ == "__main__":
    main()
