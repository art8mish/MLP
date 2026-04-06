
import numpy as np

from loss import MSELoss
from layers import Linear, ReLU


class MLP:
    def __init__(self, layer_sizes: list[int], rng: np.random.Generator | None = None):
        self._rng = rng or np.random.default_rng()
        self._layers: list[Linear | ReLU] = self._init_layers(layer_sizes)
        self._loss = MSELoss()
        self._lin_layers: list[Linear] = [layer for layer in self._layers if isinstance(layer, Linear)]

    @property
    def loss(self) -> MSELoss:
        return self._loss

    def _init_layers(self, layer_sizes: list[int]) -> list[Linear | ReLU]:
        layers: list[Linear | ReLU] = []
        layers_num = len(layer_sizes) - 1
        for i in range(layers_num):
            out_dim = layer_sizes[i + 1]
            in_dim = layer_sizes[i]
            scale = np.sqrt(2.0 / in_dim)
            start_W = self._rng.normal(0.0, scale, size=(out_dim, in_dim)).astype(np.float64)
            start_b = np.zeros(out_dim, dtype=np.float64)
            layers.append(Linear(in_dim, out_dim, W=start_W, b=start_b))
            if i < layers_num - 1:
                layers.append(ReLU())
        return layers

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = x.astype(np.float64, copy=False)
        for layer in self._layers:
            out = layer.forward(out)
        return out

    def backward(self, dout: np.ndarray) -> None:
        g = dout
        for layer in reversed(self._layers):
            g = layer.backward(g)
            
    def predict(self, x: np.ndarray) -> np.ndarray:
        out = x.astype(np.float64, copy=False)
        for layer in self._layers:
            out = layer.forward(out)
        return out

    def zero_grad(self) -> None:
        for lin in self._lin_layers:
            lin.zero_grad()

    def step(self, lr: float) -> None:
        for lin in self._lin_layers:
            lin.W -= lr * lin.dW
            lin.b -= lr * lin.db

    def add_l2_gradients(self, l2_lambda: float) -> None:
        for lin in self._lin_layers:
            lin.dW += l2_lambda * lin.W

    @staticmethod
    def grad_norm(linear_layers: list[Linear]) -> float:
        s = 0.0
        for lin in linear_layers:
            s += float(np.sum(lin.dW**2) + np.sum(lin.db**2))
        return float(np.sqrt(s))

    def scale_gradients(self, scale: float) -> None:
        for lin in self._lin_layers:
            lin.dW *= scale
            lin.db *= scale

    def clip_gradients(self, max_norm: float) -> None:
        if max_norm <= 0:
            return

        total = MLP.grad_norm(self._lin_layers)
        if total == 0.0 or total <= max_norm:
            return

        coef = max_norm / total
        self.scale_gradients(coef)
        
        
    
