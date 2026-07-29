"""Synthetic text-classification tasks with a domain shift between them.

Task A (pretraining): 4 topics, each drawing most tokens from its own
vocabulary block. Task B (adaptation): 4 new topics over different
blocks with heavier common-token noise and far less data. Synthetic by
construction and stated as such; the point is the adaptation-efficiency
comparison, which needs a controlled shift.
"""

from __future__ import annotations

import numpy as np

VOCAB = 2000
SEQ_LEN = 24
N_CLASSES = 4
_COMMON = np.arange(1600, 2000)  # shared filler tokens


def _make_split(rng, n, block_offset, noise: float):
    tokens = np.empty((n, SEQ_LEN), dtype=np.int64)
    labels = rng.integers(0, N_CLASSES, size=n)
    for i, label in enumerate(labels):
        block = np.arange(block_offset + label * 200, block_offset + (label + 1) * 200)
        n_noise = int(SEQ_LEN * noise)
        topic_tokens = rng.choice(block, SEQ_LEN - n_noise)
        noise_tokens = rng.choice(_COMMON, n_noise)
        seq = np.concatenate([topic_tokens, noise_tokens])
        rng.shuffle(seq)
        tokens[i] = seq
    return tokens, labels


def task_a(rng: np.random.Generator, n_train=2000, n_test=500):
    return (_make_split(rng, n_train, 0, noise=0.25),
            _make_split(rng, n_test, 0, noise=0.25))


def task_b(rng: np.random.Generator, n_train=400, n_test=1000):
    return (_make_split(rng, n_train, 800, noise=0.5),
            _make_split(rng, n_test, 800, noise=0.5))


def task_b_xor(rng: np.random.Generator, n_train=400, n_test=1000):
    """Shared-vocabulary adaptation task: binary XOR of block presence.

    Sequences draw from common tokens; block X (tokens 200-400) and
    block Y (400-600) are independently present with p=0.5, and the
    label is presence(X) XOR presence(Y). Both blocks were part of
    task A's vocabulary, so pretrained embeddings carry signal, but
    XOR over mean-pooled presence is not linearly separable: a frozen
    body with a new head cannot solve it, adaptation of the hidden
    layer can. Two classes.
    """

    def split(n):
        tokens = np.empty((n, SEQ_LEN), dtype=np.int64)
        labels = np.empty(n, dtype=np.int64)
        block_x = np.arange(200, 400)
        block_y = np.arange(400, 600)
        for i in range(n):
            has_x = rng.random() < 0.5
            has_y = rng.random() < 0.5
            labels[i] = int(has_x) ^ int(has_y)
            parts = [rng.choice(_COMMON, SEQ_LEN - 8 * (has_x + has_y))]
            if has_x:
                parts.append(rng.choice(block_x, 8))
            if has_y:
                parts.append(rng.choice(block_y, 8))
            seq = np.concatenate(parts)
            rng.shuffle(seq)
            tokens[i] = seq
        return tokens, labels

    return split(n_train), split(n_test)
