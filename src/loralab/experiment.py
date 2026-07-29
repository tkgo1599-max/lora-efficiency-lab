"""The experiment: pretrain once, adapt three ways, measure everything.

Regimes on the shifted task with only 400 training examples:
  full      every parameter trains
  lora-rN   body frozen, LoRA rank N on the dense layer, head trains
  head-only embedding and dense frozen, head trains

Reported per regime: trainable parameters, Adam state bytes, seconds
per epoch, and test accuracy on 1,000 held-out examples. All numbers
are measured in the run that writes them.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

from loralab.data import N_CLASSES, VOCAB, task_a, task_b, task_b_xor
from loralab.logutil import get_logger
from loralab.model import TextClassifier, train

log = get_logger("loralab.experiment")


def count_params(params: dict) -> int:
    return int(sum(p.size for p in params.values()))


def run_regime(name: str, pretrained: TextClassifier, task_b_data, epochs: int,
               r: int | None = None, n_classes: int | None = None) -> dict:
    (tokens_tr, labels_tr), (tokens_te, labels_te) = task_b_data
    model = pretrained.clone()
    if n_classes is not None:
        model.new_head(n_classes)
    if name.startswith("lora"):
        model.apply_lora(r=r, alpha=2.0 * r)
    elif name == "head-only":
        model.freeze_body()
    zero_shot = model.accuracy(tokens_te, labels_te)
    epoch_times, optimizer, _ = train(model, tokens_tr, labels_tr, epochs=epochs, lr=1e-3)
    acc = model.accuracy(tokens_te, labels_te)
    row = {
        "regime": name,
        "trainable_params": count_params(model.params()),
        "adam_state_bytes": optimizer.state_bytes(),
        "s_per_epoch": round(statistics.fmean(epoch_times), 4),
        "zero_shot_acc": round(zero_shot, 4),
        "test_acc": round(acc, 4),
    }
    log.info("regime done", extra={"ctx_" + k: v for k, v in row.items()})
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--ranks", nargs="+", type=int, default=[8])
    parser.add_argument("-o", "--output", default="results/experiment.json")
    args = parser.parse_args(argv)

    rng = np.random.default_rng(1)
    (a_tokens, a_labels), (a_te_tokens, a_te_labels) = task_a(rng)
    b_data = task_b(rng)

    model = TextClassifier(VOCAB, d_emb=128, d_hidden=256, n_classes=N_CLASSES)
    train(model, a_tokens, a_labels, epochs=6, lr=2e-3)
    pretrain_acc = model.accuracy(a_te_tokens, a_te_labels)
    print(f"pretrained on task A: accuracy {pretrain_acc:.3f}\n")

    experiments = {}
    for label, data, n_classes in (
        ("shared-vocab-xor", task_b_xor(rng), 2),
        ("disjoint-vocab", b_data, None),
    ):
        rows = [run_regime("full", model, data, args.epochs, n_classes=n_classes)]
        for r in args.ranks:
            rows.append(run_regime(f"lora-r{r}", model, data, args.epochs, r=r,
                                   n_classes=n_classes))
        rows.append(run_regime("head-only", model, data, args.epochs, n_classes=n_classes))
        experiments[label] = rows

        full = rows[0]
        print(f"\n### adaptation task: {label}")
        print("| regime | trainable params | vs full | adam state | s/epoch | test acc |")
        print("|---|---|---|---|---|---|")
        for row in rows:
            pct = 100 * row["trainable_params"] / full["trainable_params"]
            print(f"| {row['regime']} | {row['trainable_params']:,} | {pct:.1f}% "
                  f"| {row['adam_state_bytes']//1024:,} KB | {row['s_per_epoch']} "
                  f"| {row['test_acc']:.3f} |")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"pretrain_acc": pretrain_acc, "experiments": experiments}, indent=2) + "\n")
    print(f"\nresults written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
