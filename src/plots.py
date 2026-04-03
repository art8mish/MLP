from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_training_plots(
    epoch_losses: list[float],
    out_dir: Path
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(epoch_losses)
    epochs = np.arange(1, n + 1)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, epoch_losses)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Average MSE per epoch")
    ax.set_title("Convergence")
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    path1 = out_dir / "loss.png"
    fig.savefig(path1, dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.semilogy(epochs, np.maximum(epoch_losses, 1e-16))
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (log)")
    ax.set_title("Convergence, log scale")
    ax.grid(True, alpha=0.35, which="both")
    fig.tight_layout()
    path2 = out_dir / "loss_log.png"
    fig.savefig(path2, dpi=130)
    plt.close(fig)

    return path1, path2
