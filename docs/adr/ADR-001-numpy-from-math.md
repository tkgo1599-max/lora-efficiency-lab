# ADR-001: Implement LoRA and backprop from the math in NumPy, not PyTorch

## Context

The lab's purpose is demonstrating that LoRA's efficiency claims are
understood mechanically, not just consumed from a library. PyTorch
with peft would give the result in 30 lines and prove nothing about
understanding; it also could not be installed in the build
environment, which forced the honest question of what the exercise is
actually for.

## Options considered

1. PyTorch + peft (the production stack).
2. PyTorch with hand-written LoRA modules.
3. NumPy with every forward and backward written from the equations,
   verified by finite-difference gradient checks.

## Decision

Option 3. The artifact that matters in an interview is the derivation:
LoraDense.backward computes dL/dA = scale * x^T (dL/dy B^T) and
dL/dB = scale * (xA)^T dL/dy, and the gradient-check suite compares
every analytic gradient against central differences, which is the
strongest correctness statement a training implementation can make.
The from-scratch constraint also keeps the parameter accounting exact:
Adam state bytes are counted from the actual optimizer arrays, so the
80x optimizer-memory reduction is arithmetic on real allocations, not
a paper citation.

## Consequences

- Nothing here scales to real models; the numbers demonstrate the
  mechanism, and the README says so plainly.
- The production translation is stated: peft LoraConfig on attention
  projections, same accounting, same boundary conditions.
