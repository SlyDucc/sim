---
type: Reference
title: "Determinism and parity"
description: "Defines the physical checks, native replay criteria, and random draws for each world."
status: active
tags:
  - physics
  - determinism
  - reference
generated:
  by: human+agent
  at: "2026-12-31T02:41:00Z"
stale_after: "2027-06-30"
---

# Determinism and parity

The [physical rules](material-physics.md) and [state and action contract](agent-interface.md) define correct behavior.
Test both implementations against those rules. Two implementations can agree on the same bug.

## What to check

- Give closed and open paths the same inputs. Check where material can move and which fields travel with it.
- Check that a closed movement pass preserves the complete set of parcels in each world.
- Replay the same commands twice. On one device with the same build and precision, compare every frame byte for byte.
- Run each world alone, in a batch, and after a batch reorder. Keep its key, configuration, and clocks fixed.
- Compare the C++ and CUDA results on identical inputs. Check decisions even when floating-point values differ.

When a test exposes a bug, keep a small case that fails with the old rule and passes with the correction.
For example, the [movement tests](../../tests/worlds/replay.h) check both sides of a solid corner.
The [fluid test](../../tests/worlds/replay.h) checks that other worlds cannot change the pressure.

Historical JAX runs help locate changes to a port. They can contain errors.
Use the [agent tests](https://github.com/SlyDucc/bruh/tree/main/tests/sim) to check the application separately.
Sim needs no external checkout or JAX runtime.

## Replay inputs

Record the Sim revision, material catalog, backend, and precision flags.
Keep the initial cell fields, agent state, world identities, tick, pass order, and rates identical.
Record [`season_ticks`](material-physics.md#seasonal-daylight) with the schedule. Its default is zero.
Include shapes, axis order, and data types. Record the random generator, key derivation, and draw order.

A seed alone cannot describe the draws.
[JAX can produce different samples](https://docs.jax.dev/en/latest/random-numbers.html#lack-of-sequential-equivalence)
when code replaces one array draw with several smaller draws.
Preserve the mapping from world, tick, pass, and logical cell to each draw.
A block index or the position of a world after compaction can change between runs.

## CPU rounding

By default, [`Chemistry::multiply_add`](../../src/worlds/state.h) rounds the product to `float32` before the sum.
CUDA always uses this order. The setting affects heat transfer, charge, moisture, sound, fluid flow, and signal costs.
See [ADR 0007](../adr/0007-default-cpu-rounding.md) for a charge tie that changes the material.

Record `Chemistry::contract` with each CPU run. The default is `false`.
For a CPU replay that used fused arithmetic, set `env.chem.contract = true` before `reset` and `step`.
For physics alone, set `batch.chem.contract = true` before `run_ticks`.
Each call to `Worlds::batch()` returns a new view.
`Worlds::advance()` always uses the default catalog.

The fused option changes only calls to `multiply_add`.
[Body temperature and damage](#agent-precision) use separate rounding.
Keep the original build to reproduce runs that used earlier rules.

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
Use those values as inputs to both passes first. Then check the generator against the recorded draws.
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

Check the [agent interface](agent-interface.md) on the same device for each replay.
Record motion, interaction, and signal arrays before each call.
For [continuous movement](agent-interface.md#continuous-movement), also record the pose, effort, and `legacy_cells` setting.
Compare pose offsets as well as cell coordinates. Two agents in adjacent cells can touch.
If commands differ, compare how the client reads the previous frame and chooses its commands.

For [body heat exchange](agent-interface.md#body-heat-exchange), record the configuration and both weather arrays.
If you supply `HeatExchange::solar`, record it with the weather. Compare the stored cell light and the absorbed gain.

If you supply voluntary heating commands, record `HeatExchange::effort` separately from the digging command.
Compare the energy spent on voluntary heating as well as the heat budget.
Keep the heat that the bodies deposit in the cells. The rounding draw uses the local cell index and next world key.

Leave `ThermalConfig::simultaneous` false to replay transfers in body slot order.
When it is true, Sim rounds the sum of the transfers once per cell.
For three or more bodies, Sim groups the contacts by cell and orders them by core temperature, energy, and effort.

For the original model, round `0.85 * body_temp` and `0.15 * cell_temp` to `float32` before adding them.
Round the product of the temperature excess and the damage rate before adding contact damage.
Both rules apply even when the CPU uses fused operations for chemistry.
See [ADR 0005](../adr/0005-body-temperature-rounding.md) for the effect on older replays.

Different builds can change the rounding order for sound channels.
Compare floating-point fields before testing commands near a threshold.
Keep the group size, compiler options, and hardware in the report.
An exact match for one workload does not establish a match for every controller or batch size.

[physics]: ../../src/simulation/advance.h
[accuracy]: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#numerical-accuracy-and-precision
