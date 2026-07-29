"""Finite-difference gradient checks: the spec for every backward pass.

For each parameter theta, compare analytic dL/dtheta against
(L(theta+eps) - L(theta-eps)) / (2 eps) on a handful of coordinates.
Backprop bugs do not announce themselves in loss curves; they announce
themselves here.
"""

import numpy as np
import pytest

from loralab.lora import LoraDense
from loralab.nn import Dense, Embedding, Relu, softmax_cross_entropy

RNG = np.random.default_rng(11)
EPS = 1e-5


def numeric_grad(param, index, loss_fn):
    original = param[index]
    param[index] = original + EPS
    up = loss_fn()
    param[index] = original - EPS
    down = loss_fn()
    param[index] = original
    return (up - down) / (2 * EPS)


def check_layer(layer, x, param_getter):
    labels = np.array([0, 2, 1])
    head = Dense(layer_out_dim(layer, x), 3, RNG, "head")

    def loss_fn():
        h = layer.forward(x)
        logits = head.forward(h)
        loss, _ = softmax_cross_entropy(logits, labels)
        return loss

    # analytic pass
    h = layer.forward(x)
    logits = head.forward(h)
    _, grad = softmax_cross_entropy(logits, labels)
    layer.backward(head.backward(grad))

    for name, param in param_getter().items():
        grads = dict(layer.grads(), **head.grads())
        analytic = grads[name]
        if param.ndim == 1:
            indices = [(0,), (param.shape[0] - 1,)]
        else:
            indices = [(0, 0), (param.shape[0] - 1, param.shape[1] - 1)]
        for index in indices:
            num = numeric_grad(param, index, loss_fn)
            assert analytic[index] == pytest.approx(num, rel=1e-4, abs=1e-7), name


def layer_out_dim(layer, x):
    return layer.forward(x).shape[1]


def test_dense_gradients():
    layer = Dense(6, 5, RNG, "d1")
    x = RNG.normal(size=(3, 6))
    check_layer(layer, x, layer.params)


def test_lora_gradients():
    base = Dense(6, 5, RNG, "d1")
    layer = LoraDense(base, r=2, alpha=4.0, rng=RNG)
    layer.b += RNG.normal(0, 0.1, layer.b.shape)  # nonzero B so grads flow to A
    x = RNG.normal(size=(3, 6))
    check_layer(layer, x, layer.params)


def test_embedding_gradients():
    emb = Embedding(vocab=12, d=5, rng=RNG)
    tokens = RNG.integers(0, 12, size=(3, 4))
    labels = np.array([0, 1, 2])
    head = Dense(5, 3, RNG, "head")

    def loss_fn():
        return softmax_cross_entropy(head.forward(emb.forward(tokens)), labels)[0]

    _, grad = softmax_cross_entropy(head.forward(emb.forward(tokens)), labels)
    emb.backward(head.backward(grad))
    analytic = emb.grads()["emb.w"]
    token = int(tokens[0, 0])
    num = numeric_grad(emb.w, (token, 1), loss_fn)
    assert analytic[token, 1] == pytest.approx(num, rel=1e-4, abs=1e-7)


def test_relu_gradient():
    relu = Relu()
    x = np.array([[-1.0, 2.0], [3.0, -4.0]])
    relu.forward(x)
    grad = relu.backward(np.ones_like(x))
    np.testing.assert_array_equal(grad, [[0, 1], [1, 0]])


def test_lora_starts_identical_to_base():
    base = Dense(6, 5, RNG, "d1")
    lora = LoraDense(base, r=2, alpha=4.0, rng=RNG)
    x = RNG.normal(size=(3, 6))
    np.testing.assert_allclose(lora.forward(x), x @ base.w + base.b, rtol=1e-12)


def test_merged_weight_matches_forward():
    base = Dense(6, 5, RNG, "d1")
    lora = LoraDense(base, r=2, alpha=4.0, rng=RNG)
    lora.b += RNG.normal(0, 0.1, lora.b.shape)
    x = RNG.normal(size=(3, 6))
    np.testing.assert_allclose(
        lora.forward(x), x @ lora.merged_weight() + base.b, rtol=1e-10
    )
