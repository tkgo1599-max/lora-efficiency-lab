"""Minimal neural network components in NumPy, written from the math.

Everything exposes forward(x) and backward(grad) with explicit parameter
and gradient dictionaries, so optimizers and adapters (LoRA) can reason
about exactly which arrays train. Correctness is enforced by
finite-difference gradient checks in the test suite.
"""

from __future__ import annotations

import numpy as np


class Dense:
    """y = x @ W + b"""

    def __init__(self, d_in: int, d_out: int, rng: np.random.Generator, name: str) -> None:
        self.name = name
        limit = np.sqrt(6 / (d_in + d_out))
        self.w = rng.uniform(-limit, limit, (d_in, d_out))
        self.b = np.zeros(d_out)
        self.trainable = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ self.w + self.b

    def backward(self, grad: np.ndarray) -> np.ndarray:
        if self.trainable:
            self.gw = self._x.T @ grad
            self.gb = grad.sum(axis=0)
        return grad @ self.w.T

    def params(self) -> dict[str, np.ndarray]:
        return {f"{self.name}.w": self.w, f"{self.name}.b": self.b} if self.trainable else {}

    def grads(self) -> dict[str, np.ndarray]:
        return {f"{self.name}.w": self.gw, f"{self.name}.b": self.gb} if self.trainable else {}


class Relu:
    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return x * self._mask

    def backward(self, grad: np.ndarray) -> np.ndarray:
        return grad * self._mask

    def params(self):
        return {}

    def grads(self):
        return {}


class Embedding:
    """Mean-pooled bag of embeddings: (batch, seq of token ids) -> (batch, d)."""

    def __init__(self, vocab: int, d: int, rng: np.random.Generator, name: str = "emb") -> None:
        self.name = name
        self.w = rng.normal(0, 0.05, (vocab, d))
        self.trainable = True

    def forward(self, tokens: np.ndarray) -> np.ndarray:
        self._tokens = tokens
        return self.w[tokens].mean(axis=1)

    def backward(self, grad: np.ndarray) -> None:
        if not self.trainable:
            return
        self.gw = np.zeros_like(self.w)
        seq_len = self._tokens.shape[1]
        per_token = grad / seq_len
        for row, tokens in enumerate(self._tokens):
            np.add.at(self.gw, tokens, per_token[row])

    def params(self):
        return {f"{self.name}.w": self.w} if self.trainable else {}

    def grads(self):
        return {f"{self.name}.w": self.gw} if self.trainable else {}


def softmax_cross_entropy(logits: np.ndarray, labels: np.ndarray) -> tuple[float, np.ndarray]:
    """Returns (mean loss, grad wrt logits)."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), labels] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), labels] -= 1
    return float(loss), grad / n


class Adam:
    """Adam with per-parameter state; state memory is what LoRA saves."""

    def __init__(self, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999,
                 eps: float = 1e-8) -> None:
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m: dict[str, np.ndarray] = {}
        self.v: dict[str, np.ndarray] = {}
        self.t = 0

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        for key, p in params.items():
            g = grads[key]
            if key not in self.m:
                self.m[key] = np.zeros_like(p)
                self.v[key] = np.zeros_like(p)
            self.m[key] = self.b1 * self.m[key] + (1 - self.b1) * g
            self.v[key] = self.b2 * self.v[key] + (1 - self.b2) * g * g
            mhat = self.m[key] / (1 - self.b1 ** self.t)
            vhat = self.v[key] / (1 - self.b2 ** self.t)
            p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)

    def state_bytes(self) -> int:
        return sum(a.nbytes for a in self.m.values()) + sum(a.nbytes for a in self.v.values())
