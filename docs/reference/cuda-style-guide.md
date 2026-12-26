---
type: Reference
title: "C++ and CUDA style guide"
description: "Defines native naming, file layout, and kernel scheduling conventions."
status: active
tags:
  - cpp
  - cuda
  - performance
  - reference
generated:
  by: human+agent
  at: "2026-12-26T13:02:00-05:00"
stale_after: "2027-06-26"
---

# C++ and CUDA style guide

Use these conventions for the native simulator. The [GPU replay](../../tests/worlds/worlds_test.cu) shows
partial blocks and comparisons with the CPU results.

## Files and names

[ADR 0002](../adr/0002-source-layout-and-code-style.md) sets C++20 and adapts the
[Google C++ style guide](https://google.github.io/styleguide/cppguide.html) for Sim.

| Convention | Google default | Sim |
| :--- | :--- | :--- |
| Line length | 80 columns | 120 columns |
| Function names | `PascalCase` | `snake_case` for functions and kernels |
| Header protection | Include guards | `#pragma once` |

Use `snake_case` for variables and `PascalCase` for types.
The formatter reads `.clang-format`. The host linter reads `.clang-tidy`.

| Path | Contents |
| :--- | :--- |
| `src/` | Shared headers, C++ code, and CUDA kernels for each feature |
| `tests/` | C++ tests and GPU comparisons for the same features |
| `experiments/results/` | Local benchmark output and traces outside Git |

[ADR 0002](../adr/0002-source-layout-and-code-style.md) keeps C++ and CUDA files for the same feature together.
Put shared rules in a header. Keep GPU launch details in a `.cu` or `.cuh` file beside that header.
For example, [`simulation.cpp`](../../src/simulation/simulation.cpp)
and [`simulation.cu`](../../src/simulation/simulation.cu)
both call the scheduler in [`advance.h`](../../src/simulation/advance.h).

Keep launch configuration in a host function beside its kernel. Keep private helpers in an unnamed namespace.
Use a shared header only when multiple files need the same declaration.
Format C++ and CUDA files with `clang-format`. Run `clang-tidy` on host code with the CPU compile database.

## Kernels and scheduling

- Name each kernel for its operation. Describe which cell, agent, or world each thread owns.
- Guard partial blocks. At a block barrier, keep all participating threads on the same synchronization path.
- Give each output one writer where possible. Define a tie rule for competing moves or actions.
- Keep reads and writes separate when a pass needs the previous state of neighboring cells.
- Pass the stream to the launch function. Use events for dependencies between streams.
- Keep the seed, world identity, tick, and pass order stable when you change the launch geometry.

## Related checks

- [Determinism and parity](determinism-and-parity.md) covers physical checks, replay, and floating-point comparisons.
- [CUDA memory and safety](cuda-memory-and-safety.md) covers buffer lifetime, errors, and GPU checks.
- [Performance and benchmarking](performance-and-benchmarking.md) covers timing boundaries and result reports.
