from pathlib import Path
from typing import Callable

import numpy as np

from tqdm import tqdm

from loss import MSELoss
from layers import Linear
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



def calc_avg_loss(mlp: MLP, X: np.ndarray, Y: np.ndarray) -> float:
    total = 0.0
    for i in range(X.shape[0]):
        pred = mlp.forward(X[i])
        total += mlp.loss.forward(pred, Y[i])
    return total / X.shape[0]


def batches(indices: np.ndarray, batch_size: int) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for start in range(0, len(indices), batch_size):
        out.append(indices[start : start + batch_size])
    return out


def split_train_test(
    indices: np.ndarray,
    train_split: float
) -> tuple[np.ndarray, np.ndarray]:
    assert train_split >= 0 and train_split <= 1
    split_idx = int(train_split * len(indices))
    return indices[:split_idx], indices[split_idx:]
    
    
def train_test(
    mlp: MLP,
    X: np.ndarray,
    Y: np.ndarray,
    *,
    num_epochs: int,
    batch_size: int,
    lr: float,
    l2_lambda: float,
    max_grad_norm: float,
    train_split: float = 0.8
) -> list[float]:
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    train_idx, test_idx = split_train_test(indices, train_split=train_split)
    X_test, Y_test = X[test_idx], Y[test_idx]
    
    n = len(train_idx)
    epoch_losses: list[dict[str, float]] = []
    
    for _ in tqdm(range(num_epochs), desc="Epochs", unit="epoch"):
        batch_indices = batches(train_idx, batch_size)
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

        epoch_losses.append({
            "train": epoch_sum / n,
            "test": calc_avg_loss(mlp, X_test, Y_test)
        })

    return epoch_losses


def main() -> None:
    seed = 42
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    X_train, Y_train = make_dataset(5000, target_func, rng, sigma=1.0)

    hidden = 64
    mlp = MLP([4, hidden, hidden, 4], rng=rng)

    num_epochs = 80
    batch_size = 20
    lr = 0.05
    l2_lambda = 1e-4
    max_grad_norm = 1.0

    losses = train_test(
        mlp,
        X_train,
        Y_train,
        num_epochs=num_epochs,
        batch_size=batch_size,
        lr=lr,
        l2_lambda=l2_lambda,
        max_grad_norm=max_grad_norm
    )
    
    print(f"Test MSE: {losses[-1]["test"]:.6f}")
    path1, path2 = save_training_plots(losses, RESULTS_DIR)
    
    print(f"Plots are saved: {path1}, {path2}")

if __name__ == "__main__":
    main()
