import numpy as np

from loralab.data import task_a, task_b_xor
from loralab.model import TextClassifier, train


def small_model():
    return TextClassifier(vocab=2000, d_emb=32, d_hidden=32, n_classes=4, seed=2)


def test_training_reduces_loss_and_learns():
    rng = np.random.default_rng(3)
    (tokens, labels), (te_tokens, te_labels) = task_a(rng, n_train=400, n_test=200)
    model = small_model()
    before = model.accuracy(te_tokens, te_labels)
    train(model, tokens, labels, epochs=4, lr=2e-3)
    after = model.accuracy(te_tokens, te_labels)
    assert after > before + 0.3


def test_lora_freezes_body_params():
    model = small_model()
    model.apply_lora(r=4, alpha=8.0)
    names = set(model.params())
    assert "emb.w" not in names
    assert "dense.w" not in names
    assert any(".lora.a" in n for n in names)
    assert "head.w" in names


def test_head_only_trains_head_only():
    model = small_model()
    model.freeze_body()
    assert set(model.params()) == {"head.w", "head.b"}


def test_new_head_changes_output_dim():
    model = small_model()
    model.new_head(2)
    tokens = np.random.default_rng(1).integers(0, 2000, size=(3, 24))
    assert model.forward(tokens).shape == (3, 2)


def test_clone_is_independent():
    model = small_model()
    clone = model.clone()
    clone.dense.w[0, 0] += 99.0
    assert model.dense.w[0, 0] != clone.dense.w[0, 0]


def test_xor_task_is_not_linearly_separable_for_frozen_body():
    """The design property the shared-vocab experiment relies on."""
    rng = np.random.default_rng(4)
    (tokens, labels), (te_tokens, te_labels) = task_b_xor(rng, n_train=300, n_test=300)
    model = small_model()
    (a_tokens, a_labels), _ = task_a(rng, n_train=800, n_test=10)
    train(model, a_tokens, a_labels, epochs=3, lr=2e-3)
    model.new_head(2)
    model.freeze_body()
    train(model, tokens, labels, epochs=8, lr=2e-3)
    head_only = model.accuracy(te_tokens, te_labels)
    assert head_only < 0.9  # a linear head cannot solve xor of pooled presence


def test_experiment_cli_end_to_end(tmp_path):
    import json

    from loralab.experiment import main

    out = tmp_path / "exp.json"
    assert main(["--epochs", "2", "--ranks", "2", "-o", str(out)]) == 0
    data = json.loads(out.read_text())
    assert set(data["experiments"]) == {"shared-vocab-xor", "disjoint-vocab"}
    for rows in data["experiments"].values():
        regimes = [r["regime"] for r in rows]
        assert regimes == ["full", "lora-r2", "head-only"]
        full, lora, _ = rows
        assert lora["trainable_params"] < 0.05 * full["trainable_params"]
        assert lora["adam_state_bytes"] < 0.05 * full["adam_state_bytes"]
