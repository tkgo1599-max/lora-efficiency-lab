"""Text classifier: embedding mean-pool, one hidden layer, softmax head."""

from __future__ import annotations

import copy

import numpy as np

from loralab.lora import LoraDense
from loralab.nn import Adam, Dense, Embedding, Relu, softmax_cross_entropy


class TextClassifier:
    def __init__(self, vocab: int, d_emb: int, d_hidden: int, n_classes: int,
                 seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.emb = Embedding(vocab, d_emb, rng)
        self.dense = Dense(d_emb, d_hidden, rng, "dense")
        self.relu = Relu()
        self.head = Dense(d_hidden, n_classes, rng, "head")
        self.layers = [self.emb, self.dense, self.relu, self.head]

    def forward(self, tokens: np.ndarray) -> np.ndarray:
        h = tokens
        for layer in self.layers:
            h = layer.forward(h)
        return h

    def backward(self, grad: np.ndarray) -> None:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def params(self) -> dict[str, np.ndarray]:
        out = {}
        for layer in self.layers:
            out.update(layer.params())
        return out

    def grads(self) -> dict[str, np.ndarray]:
        out = {}
        for layer in self.layers:
            out.update(layer.grads())
        return out

    def clone(self) -> "TextClassifier":
        return copy.deepcopy(self)

    def apply_lora(self, r: int, alpha: float, seed: int = 13) -> None:
        """Freeze the body; adapt dense via LoRA; keep the head trainable."""
        rng = np.random.default_rng(seed)
        self.emb.trainable = False
        lora = LoraDense(self.dense, r=r, alpha=alpha, rng=rng)
        self.layers[1] = lora
        self.dense = lora

    def new_head(self, n_classes: int, seed: int = 17) -> None:
        """Replace the classification head (standard for a new task)."""
        rng = np.random.default_rng(seed)
        d_hidden = self.head.w.shape[0]
        self.head = Dense(d_hidden, n_classes, rng, "head")
        self.layers[3] = self.head

    def freeze_body(self) -> None:
        """Head-only regime: freeze embedding and dense."""
        self.emb.trainable = False
        self.dense.trainable = False

    def accuracy(self, tokens: np.ndarray, labels: np.ndarray) -> float:
        preds = self.forward(tokens).argmax(axis=1)
        return float((preds == labels).mean())


def train(model: TextClassifier, tokens, labels, epochs: int, lr: float,
          batch_size: int = 32, seed: int = 5):
    """Returns (per-epoch seconds, optimizer, final loss)."""
    import time

    rng = np.random.default_rng(seed)
    optimizer = Adam(lr=lr)
    n = len(labels)
    epoch_times = []
    loss = 0.0
    for _ in range(epochs):
        t0 = time.perf_counter()
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            logits = model.forward(tokens[idx])
            loss, grad = softmax_cross_entropy(logits, labels[idx])
            model.backward(grad)
            optimizer.step(model.params(), model.grads())
        epoch_times.append(time.perf_counter() - t0)
    return epoch_times, optimizer, loss
