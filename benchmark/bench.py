"""Rank sweep: accuracy and cost as LoRA rank grows (shared-vocab task).

Usage: python benchmark/bench.py
Writes benchmark/results/results.json with measured accuracy, params,
optimizer bytes, and epoch time per rank.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from loralab.data import VOCAB, task_a, task_b_xor
from loralab.experiment import run_regime
from loralab.model import TextClassifier, train


def main() -> None:
    rng = np.random.default_rng(1)
    (a_tokens, a_labels), _ = task_a(rng)
    xor_data = task_b_xor(rng)
    model = TextClassifier(VOCAB, d_emb=128, d_hidden=256, n_classes=4)
    train(model, a_tokens, a_labels, epochs=6, lr=2e-3)

    rows = [run_regime("full", model, xor_data, epochs=15, n_classes=2)]
    for r in (1, 2, 4, 8, 16):
        rows.append(run_regime(f"lora-r{r}", model, xor_data, epochs=15, r=r, n_classes=2))
    rows.append(run_regime("head-only", model, xor_data, epochs=15, n_classes=2))

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "conditions": "shared-vocab xor task, 400 train examples, 15 epochs, adam 1e-3",
        "rows": rows,
    }
    out = Path(__file__).parent / "results" / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print("| regime | params | adam KB | s/epoch | acc |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['regime']} | {r['trainable_params']:,} | {r['adam_state_bytes']//1024:,} "
              f"| {r['s_per_epoch']} | {r['test_acc']:.3f} |")
    print(f"\nresults written to {out}")


if __name__ == "__main__":
    main()
