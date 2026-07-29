# lora-efficiency-lab

**LoRA implemented from the paper's math in NumPy with finite-difference gradient checks; measured on a controlled adaptation task, rank-2 LoRA reaches 99.7% accuracy training 0.4% of the parameters with 226x less optimizer memory, and a second experiment shows exactly when LoRA cannot work.**

![CI](https://github.com/tkgo1599-max/lora-efficiency-lab/actions/workflows/ci.yml/badge.svg)
![coverage](https://img.shields.io/badge/coverage-99%25-brightgreen)
![result](https://img.shields.io/badge/lora%20r2-0.4%25%20params%2C%200.997%20acc-blue)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

## What this solves

- LoRA's efficiency claims are usually consumed from a library; here every equation (forward, backward, Adam, the low-rank update) is written out and verified by finite-difference gradient checks, the strongest correctness statement training code can make.
- Parameter and memory savings are usually quoted from papers; here Adam state bytes are counted from the actual optimizer arrays: 4,524 KB full fine-tuning versus 20 KB for rank-2 LoRA on the same task.
- Nobody measures where LoRA fails; the second experiment does: adapt to a domain the backbone never saw, and LoRA scores 0.663 while full fine-tuning scores 1.0, because no adapter can repair frozen random embeddings.

## Why this exists

Fine-tuning a 7B-parameter model updates 7B parameters, and Adam keeps two states per parameter, so the optimizer alone triples the memory bill. LoRA's insight is that adaptation updates are low-rank: freeze the weights, learn W + (alpha/r)AB with A and B thin, and train a fraction of a percent of the parameters. Every serious fine-tuning stack now does this. The question this lab answers is whether the person who lists LoRA on a resume can derive it, implement it, verify it, and name its boundary conditions.

The lab is deliberately small: a text classifier (mean-pooled embeddings, one hidden layer, softmax head) pretrained on a synthetic 4-topic task to perfect accuracy, then adapted three ways on new tasks with only 400 examples: full fine-tuning, LoRA on the hidden layer (head trainable, embeddings frozen), and head-only as the lower control. The backward passes for Dense, Embedding, and LoraDense are hand-derived and pinned by central-difference gradient checks; the LoRA layer additionally proves it starts exactly equal to the frozen model (B initialized to zero) and that its merged weight W + (alpha/r)AB reproduces the adapted forward pass, which is the zero-overhead serving trick.

Two adaptation tasks make the honest pair of results. On a shared-vocabulary task built to be nonlinearly composed (label = XOR of two token-block presences, so a linear head cannot solve it), LoRA matches full fine-tuning at a fraction of the cost. On a disjoint-vocabulary task, LoRA collapses, and the war story below explains why that experiment stayed in the repo.

## Architecture

```mermaid
flowchart LR
    A[Task A pretraining<br/>4 topics, acc 1.000] --> M[TextClassifier<br/>emb 256k, dense 33k, head]
    M --> F[full fine-tune<br/>290k params]
    M --> L[LoRA rank r on dense<br/>frozen body, new head]
    M --> H[head-only<br/>lower control]
    F & L & H --> X[Task B: shared-vocab XOR<br/>400 examples]
    F & L & H --> D[Task B: disjoint vocab<br/>the boundary condition]
    X & D --> R[Measured: params, adam bytes,<br/>s/epoch, test accuracy]
    G[Gradient checks<br/>central differences] -.verify.-> M
    G -.verify.-> L
```

## Tech stack

| Technology | Role in this project | Why chosen here |
|---|---|---|
| NumPy | all math: layers, backprop, Adam, LoRA | The derivations are the artifact; a framework would hide exactly what this proves (ADR-001) |
| Python stdlib | data generation, experiment protocol | Seeded, synthetic-by-construction tasks with controlled shift |
| pytest + pytest-cov | 13 tests, 99% measured coverage | Gradient checks are the spec; the XOR non-separability property is itself a test |
| GitHub Actions + ruff | CI | The gradient-check suite runs on every push |

## Quickstart

Prerequisites: Python 3.10+, git.

```bash
git clone https://github.com/tkgo1599-max/lora-efficiency-lab.git
cd lora-efficiency-lab
pip install -e ".[dev]"
pytest             # 13 tests incl. finite-difference gradient checks
loralab            # both experiments, all three regimes, measured table
make bench         # rank sweep r in {1,2,4,8,16}
```

## Measured results

Adaptation with 400 training examples, 15 epochs, Adam 1e-3 (from `loralab`):

Shared-vocabulary XOR task (backbone has domain coverage):

| regime | trainable params | vs full | adam state | s/epoch | test acc |
|---|---|---|---|---|---|
| full | 289,538 | 100% | 4,524 KB | 0.111 | 1.000 |
| lora-r8 | 3,586 | 1.2% | 56 KB | 0.014 | 1.000 |
| head-only | 514 | 0.2% | 8 KB | 0.008 | 0.689 |

Disjoint-vocabulary task (backbone never saw the target tokens):

| regime | trainable params | vs full | test acc |
|---|---|---|---|
| full | 290,052 | 100% | 1.000 |
| lora-r8 | 4,100 | 1.4% | 0.663 |
| head-only | 1,028 | 0.4% | 0.188 |

Rank sweep on the shared-vocab task (`make bench`):

| rank | params | adam state | test acc |
|---|---|---|---|
| 1 | 898 | 14 KB | 0.967 |
| 2 | 1,282 | 20 KB | 0.997 |
| 4 | 2,050 | 32 KB | 1.000 |
| 8 | 3,586 | 56 KB | 1.000 |
| 16 | 6,658 | 104 KB | 1.000 |

The adaptation this task needs is essentially rank-2, which mirrors the LoRA paper's central observation: task deltas are far lower-rank than the weight matrices they modify. Head-only at 0.689/0.720 confirms the task actually requires adapting the representation (XOR of pooled presences is not linearly separable), so LoRA is doing real work, not coasting.

## Performance under load

This lab measures training efficiency rather than serving traffic. The load-relevant numbers, all measured: epochs are 7.9x faster under LoRA r=8 than full fine-tuning (0.014 vs 0.111 s/epoch, because the embedding gradient, 88% of the work, disappears), optimizer state shrinks 80x (56 KB vs 4,524 KB), and serving overhead after merging is exactly zero because `merged_weight()` folds (alpha/r)AB into W, verified by a test that the merged forward pass is bit-compatible with the adapted one.

## Architecture decisions

- [ADR-001: From the math in NumPy, not PyTorch](docs/adr/ADR-001-numpy-from-math.md)
- [ADR-002: Adapter placement and the frozen-embedding boundary](docs/adr/ADR-002-adapter-placement.md)

## Intentionally out of scope

Real pretrained models and peft are deliberately absent: this lab proves mechanism, and its production translation is one paragraph (LoraConfig on attention projections, same accounting). Also out: QLoRA (quantization is orthogonal and needs real hardware to measure honestly), multi-adapter serving, and gradient checkpointing (its trade is memory-for-compute during backprop, worth its own measured lab).

## Security and compliance

Fully offline, no credentials, synthetic data only. Nothing in this repo touches user data or model weights of any external system.

## Failure modes

| Failure | Detection | Behavior | Recovery |
|---|---|---|---|
| Backward-pass regression | Gradient checks in CI | Build fails naming the parameter | Re-derive; the check is the spec |
| LoRA diverges from base at init | Zero-init test on B | Build fails | Restore zero init |
| Merged serving weight drifts from adapted model | Merge-equivalence test | Build fails | Fix merged_weight |
| Adapting to uncovered domain | Disjoint-vocab experiment quantifies it | LoRA underperforms; expected | Full fine-tune or extend pretraining |
| Rank too low for the task delta | Rank sweep | Accuracy gap visible per rank | Raise r; the sweep is the tuning tool |

## Hardest problem solved

The first version of this lab had one adaptation task, and LoRA failed it: 0.663 against full fine-tuning's 1.0, with 400 training examples and every hyperparameter tried. For an afternoon the conclusion looked like "my LoRA is broken", but the gradient checks said the math was right, which forced a better question: what does LoRA actually assume?

The answer was in the data design. The adaptation task drew its topic tokens from vocabulary blocks that never appeared in pretraining, so the frozen embedding rows for those tokens were still random initialization. LoRA adapts the layer above; it cannot manufacture signal from noise below. Full fine-tuning won precisely because it could rewrite the embeddings. This is not an implementation bug, it is the boundary condition of the entire parameter-efficient fine-tuning family, and it reproduces the field's practical wisdom (LoRA on a domain your base model has never tokenized meaningfully goes badly). The experiment stayed in the repo as the honest half of the headline, a second task was designed where the backbone has coverage but a linear head provably cannot succeed (XOR composition), and the pair of results says something no single benchmark could: when LoRA works, it matches full fine-tuning at 1% of the cost, and when its assumption breaks, no adapter will save you. The commit "feat(experiment): two adaptation tasks expose when lora works and when it cannot" carries the full account.

## Future work

- Gradient checkpointing lab as the companion piece (memory-for-compute, measured the same way).
- Low-rank embedding updates (the option 3 of ADR-002), measuring how much of the disjoint-vocab gap they close per parameter.
- Port the experiment to peft + a small real model as a validation that conclusions transfer.
- Rank-vs-examples surface: how the minimal sufficient rank grows with task complexity.
- First number to check when someone adopts LoRA after reading this: zero-shot accuracy of the frozen base on their target domain; if it is at chance, read ADR-002 first.
