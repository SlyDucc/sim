---
type: Reference
title: "Performance and benchmarking"
description: "Defines timing boundaries and reporting for simulation performance comparisons."
status: active
tags:
  - cuda
  - performance
  - reference
generated:
  by: human+agent
  at: "2026-12-26T13:02:00-05:00"
stale_after: "2027-06-25"
---

# Performance and benchmarking

Use time per complete generation to judge training speed. Use pass and tick timings to locate the cost.
The [agent benchmarks](https://github.com/SlyDucc/bruh/tree/main/experiments/benchmarks) supply worlds and agents.
Check the [physical rules and replay](determinism-and-parity.md) before timing each batch.

## Measurement boundaries

| Scope | Clock | Work inside the interval |
| :--- | :--- | :--- |
| Kernel or pass | CUDA events | The work between the start and stop events |
| Scheduled tick | CUDA events | All scheduled passes and their dependencies |
| Rollout | Host monotonic clock | World steps, transfers, host decisions, and the final wait |
| Generation | Host monotonic clock | Evaluation, fitness, selection, mutation, and the final wait |

Record [CUDA events][events] on the work stream. Wait for the stop event before reading elapsed time.
For multiple streams, order the work after the start event and join all participating streams before the stop event.
For JAX timings, call [`jax.block_until_ready`][jax] on the result before stopping the clock.

Measure startup, compilation, and allocation separately from steady execution.
State whether the measurement includes checkpoint writes, validation, or world creation.
Report wall time for the full run separately. Individual pass medians do not add up to a tick time.

## Paired comparisons

1. Check both revisions against the intended rules. Save the inputs for both revisions.
2. Use the same device, build flags, precision, and workload. Record any intentional difference.
3. Stop competing workloads, including CPU tests. Check for power limits, clock changes, and thermal throttling.
4. Warm up both paths. Restore the same starting state for each sample.
5. Alternate which revision runs first. Wait for each sample to finish before starting the next.
6. Keep the raw samples, including slow runs. Record interruptions and repeat the full comparison after interference.

Use the same number of worlds, agents, seeds, and steps. Record actual steps when worlds can finish early.
Check the same stopping conditions and fitness results before comparing generation times.
A physics correction can change the work that a controller does.
If the trajectories differ, report separate timings and identify the first difference.
Use inputs that exercise the same behavior for a direct speed comparison.

## Result record

Store machine-readable results under `experiments/results/`. Include the following fields in each report.

| Group | Values |
| :--- | :--- |
| Software | Baseline and candidate commits, driver, toolkit, compiler, flags, JAX version if applicable |
| Hardware | GPU model, clock and power settings, temperature range, and concurrent work |
| Workload | Grid, worlds, agents, seeds, tick rates, step count, batch size, and stopping conditions |
| Samples | Scope, units, run order, warmup count, raw times, sample count, median, and interquartile range |
| Resources | Peak device memory, allocation count, and transfer volume over the same interval |
| Correctness | Physical checks, replay results, test configuration, and any failures |

For elapsed times, speedup is `baseline_median / candidate_median`.
A positive value of `100 * (candidate_median / baseline_median - 1)` means a slowdown in percent.
State the quartile method when sample counts are small.
If the spread obscures the difference, report the comparison as inconclusive.
Keep failed checks visible alongside repeat runs. Cite the source of any threshold before applying it.

See [NVIDIA on clock control][clocks] and [Google Benchmark on timing variance][variance].

[events]: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#using-cuda-gpu-timers
[jax]: https://docs.jax.dev/en/latest/benchmarking.html
[clocks]: https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#clock-control
[variance]: https://github.com/google/benchmark/blob/main/docs/reducing_variance.md
