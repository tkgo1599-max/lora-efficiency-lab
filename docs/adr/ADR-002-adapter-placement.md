# ADR-002: LoRA on the hidden dense layer with a trainable head, frozen embeddings

## Context

LoRA must go somewhere. In transformer practice it goes on attention
projection matrices; this model's analog is the hidden dense layer.
The embeddings question is the interesting one: freezing them is what
makes LoRA cheap here (the embedding table is 88% of parameters), and
it is also exactly what fails when the target domain has no
pretraining coverage.

## Options considered

1. LoRA on the dense layer only, embeddings frozen, new trainable head.
2. LoRA on dense plus a trainable embedding table.
3. LoRA on dense plus LoRA-style low-rank update on the embedding table.

## Decision

Option 1, because it is the faithful analog of standard practice and
because its failure mode is worth measuring rather than hiding. The
disjoint-vocabulary experiment shows the cost precisely: with target
tokens the backbone never saw, LoRA reaches 0.663 while full
fine-tuning reaches 1.0, because no dense-layer adapter can repair
random embeddings. With coverage (shared-vocab task), the same
placement matches full fine-tuning at 1.2% of trainable parameters.
Option 2 quietly turns LoRA back into near-full fine-tuning (the
embedding table dominates the parameter count); option 3 is a real
technique but would blur the boundary-condition lesson this lab is
built to show.

## Consequences

- Both experiments ship, and the README leads with the honest pair of
  results: when the backbone covers the domain, LoRA matches full
  fine-tuning; when it does not, nothing bolted to a frozen body can
  save you.
- The head always trains (514 to 1,028 parameters); this matches
  practice and the accounting includes it.
