import numpy as np


class Linear:
    """y = W @ x + b, W: (out_dim, in_dim), x: (in_dim,)"""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        W: np.ndarray | None = None,
        b: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ):
        if W is None:
            rng = rng or np.random.default_rng()
            scale = np.sqrt(2.0 / in_dim)
            self.W = rng.normal(0.0, scale, size=(out_dim, in_dim)).astype(np.float64)
            self.b = np.zeros(out_dim, dtype=np.float64)
        else:
            assert W.shape == (out_dim, in_dim)
            self.W = W.astype(np.float64, copy=False)
            assert b is not None and b.shape == (out_dim,)
            self.b = b.astype(np.float64, copy=False)

        self.x: np.ndarray | None = None
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def zero_grad(self) -> None:
        self.dW.fill(0.0)
        self.db.fill(0.0)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x.astype(np.float64, copy=False)
        return self.W @ self.x + self.b

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self.x is not None
        self.dW += np.outer(dout, self.x)
        self.db += dout
        return self.W.T @ dout


class ReLU:
    def __init__(self) -> None:
        self.x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x.astype(np.float64, copy=False)
        return np.maximum(0.0, self.x)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        assert self.x is not None
        return dout * (self.x > 0.0)


class MSELoss:
    def __init__(self) -> None:
        self.pred: np.ndarray | None = None
        self.target: np.ndarray | None = None

    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        self.pred = pred.astype(np.float64, copy=False)
        self.target = target.astype(np.float64, copy=False)
        return float(np.mean((self.pred - self.target) ** 2))

    def backward(self) -> np.ndarray:
        assert self.pred is not None and self.target is not None
        n = self.pred.size
        return (2.0 / n) * (self.pred - self.target)
