---
type: ADR
title: "0002: source layout and code style"
description: "Groups C++ and CUDA by feature and adapts Google style to a 120-column limit."
status: accepted
tags:
  - architecture
  - layout
  - style
generated:
  by: human+agent
  at: "2026-12-26T00:47:52-05:00"
sources:
  - id: google-cpp-style
    title: "Google C++ Style Guide"
    resource: https://google.github.io/styleguide/cppguide.html
stale_after: "2027-06-25"
---

# ADR 0002: source layout and code style

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

A physics change can affect both CPU and GPU execution.
Separate language directories make it easy to miss one implementation.

## Decision

Group C++ and CUDA files by feature under `src/`. Use the same directories under `tests/`.
Keep shared rules in headers. Put device launches and memory management beside the CPU code for that feature.

[simulation.cpp](../../src/simulation/simulation.cpp) and [simulation.cu](../../src/simulation/simulation.cu)
call the same [scheduler](../../src/simulation/advance.h).

Keep the build and setup scripts in `scripts/`. Use `experiments/` for benchmarks and one-off programs.
Keep results outside Git. Use `docs/` for the [documentation bundle](0001-documentation-and-ste-linting.md).

Use C++20 and C17 without GNU extensions. Use CMake and separate build directories for the two toolchains.
Follow the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) with these project conventions.

- Use a 120-column limit, `#pragma once` for headers, and `snake_case` for functions and variables.
- Use `PascalCase` for types.
- Check formatting with `clang-format` and host code with `clang-tidy`.
- Record large formatting changes in a separate commit and list it in `.git-blame-ignore-revs`.

## Alternatives considered

Separate language directories split related files.
A single CUDA build would need the CUDA toolkit on CPU machines.

## Consequences

### Positive

Contributors can update a shared rule in one place. CPU users only need the host toolchain.

### Negative and risks

The compiler flags and the tests differ. Contributors need both toolchains to check changes on both devices.
