import numpy as np
from abc import ABC, abstractmethod

class Loss(ABC):
    @abstractmethod
    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        pass
    
    @abstractmethod
    def backward(self) -> np.ndarray:
        pass


class MSELoss(Loss):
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
