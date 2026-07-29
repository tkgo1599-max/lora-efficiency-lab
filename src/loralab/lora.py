"""LoRA adapter for a Dense layer, from the paper (Hu et al., 2021).

The frozen weight W stays fixed; the trainable update is the low-rank
product B @ A scaled by alpha / r:

    y = x @ (W + (alpha/r) * A @ B) + b
    with A: (d_in, r) init N(0, 0.02), B: (r, d_out) init zeros,

so the adapted model starts exactly equal to the frozen model (B = 0).
Only A and B receive gradients; W and b are frozen.
"""

from __future__ import annotations

import numpy as np

from loralab.nn import Dense


class LoraDense:
    def __init__(self, base: Dense, r: int, alpha: float, rng: np.random.Generator) -> None:
        if r < 1:
            raise ValueError("rank must be >= 1")
        self.base = base
        self.base.trainable = False
        self.name = base.name + ".lora"
        self.r = r
        self.scale = alpha / r
        d_in, d_out = base.w.shape
        self.a = rng.normal(0, 0.02, (d_in, r))
        self.b = np.zeros((r, d_out))

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        self._xa = x @ self.a
        return x @ self.base.w + self.base.b + self.scale * (self._xa @ self.b)

    def backward(self, grad: np.ndarray) -> np.ndarray:
        self.gb_lora = self.scale * (self._xa.T @ grad)
        self.ga = self.scale * (self._x.T @ (grad @ self.b.T))
        return grad @ (self.base.w + self.scale * self.a @ self.b).T

    def params(self) -> dict[str, np.ndarray]:
        return {f"{self.name}.a": self.a, f"{self.name}.b": self.b}

    def grads(self) -> dict[str, np.ndarray]:
        return {f"{self.name}.a": self.ga, f"{self.name}.b": self.gb_lora}

    def merged_weight(self) -> np.ndarray:
        """W + scale * A@B: what you would export for zero-overhead serving."""
        return self.base.w + self.scale * self.a @ self.b
