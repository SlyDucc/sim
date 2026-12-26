---
type: Reference
title: "Determinism and parity"
description: "Defines the JAX reference, random draws, and matching criteria for native passes."
status: active
tags:
  - jax
  - determinism
  - reference
generated:
  by: human+agent
  at: "2026-12-26T03:14:15-05:00"
stale_after: "2027-06-26"
---

# Determinism and parity

A port has parity when it reproduces the reference results for the same inputs.
Determinism means repeated runs of one implementation give the same result.
A deterministic kernel can still disagree with JAX.

## Reference inputs

Use the [agent replay suite](https://github.com/SlyDucc/bruh/tree/main/tests/sim) for comparisons with JAX.
Sim tests use fixture values and need no external checkout.

Record the physics commit, material catalog, JAX and `jaxlib` versions, backend, and precision flags.
Keep the initial cell fields, agent state, world identities, tick, pass order, and rates identical.
Include shapes, axis order, and data types. Record the random generator, key derivation, and draw order.

A seed alone cannot describe the draws.
[JAX can produce different samples](https://docs.jax.dev/en/latest/random-numbers.html#lack-of-sequential-equivalence)
when code replaces one array draw with several smaller draws.
Preserve the mapping from world, tick, pass, and logical cell to each draw.
A block index or the position of a world after compaction can change between runs.

## Reaction reference

The [scheduler][physics] folds `tick * 16 + pass_index` into the input key.
The reaction pass takes the first of two split keys.
It draws every pair and slot together.
For an even grid, the shape is `(X // 2, Y // 2, Z // 2, 4, slots)`.

This example uses the CPU backend with JAX and `jaxlib` 0.12.1, and a 4 by 4 by 4 grid.
It uses the default catalog with two slots, seed 42, tick 8, and pass index 2.

The [draw test](../../tests/simulation/random_test.cpp) checks the key words, integer samples, and floating-point draws.
The first split key has the words `893696643` and `2867603657`.
The reference checksum for the 64 samples is
`14bceb70d3b65a180df5b06fdfeb231955a130e86b39a8dae783a597bdf359a7`.

The checksum covers the little-endian float32 values in row-major order.
Use those values as inputs to both passes first. Then compare the native generator with the reference draws.
This separates errors in random number generation from errors in reaction selection.

## Matching criteria

| Result | Comparison |
| :--- | :--- |
| IDs, counters, masks, and actions | Exact match, including tie decisions |
| Random draws and bitwise replay fields | Same shape, type, and bytes |
| Other floating-point fields | Start with exact equality. Document any tolerance per field and test. |

For finite values, a tolerance test uses `abs(actual - expected) <= atol + rtol * abs(expected)`.
Explain both bounds and units. Reject unexpected infinities and NaNs before the comparison.
Test both sides of each decision threshold and the threshold itself.
A small temperature difference cannot excuse a different ignition result.

Keep fast math off for reference builds. Record compiler flags, precision, reduction order, and use of fused operations.
See [NVIDIA on numerical accuracy][accuracy] for the effects of arithmetic order and rounding.

## Replay coverage

Check each pass, a complete tick, then a sequence that crosses the rate cycle.
For agent runs, replay the same commands and compare the world and body fields after each step.
Include boundaries, partial blocks, conflicting writes, multiple worlds, and different block sizes.
After a batch reorder, match worlds by their original identities.

Report the first mismatch with the revision, seed, world, tick, pass, field, index, and both values.
Keep large traces under `experiments/results/`. Keep a small reproducer with the test.

## Agent precision

Check the [agent interface](agent-interface.md) on the same device as the reference.
Record motion, interaction, and signal arrays before each call.
If commands differ, compare how the client reads the previous frame and chooses its commands.

The reference can change the rounding order for sound channels or body temperature.
Compare floating-point fields before testing commands near a threshold.
Keep the group size, compiler options, and hardware in the report.
An exact match for one workload does not establish a match for every controller or batch size.

[physics]: ../../src/simulation/advance.h
[accuracy]: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#numerical-accuracy-and-precision
