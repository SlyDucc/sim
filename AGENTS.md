# Agent notes

Sim is a C++20 and CUDA project for evolving agents in a 3D material world.
Check the [physical rules and replay criteria](docs/reference/determinism-and-parity.md) and the agent interface.
Follow the [order of checks](docs/reference/physics-verification.md#order-of-checks) for physics optimizations.
Use old JAX results only to investigate differences. Keep a test for each bug that you fix.
Read `README.md` and `docs/adr/` for the design.

## Layout

| Path | Contents |
| :--- | :--- |
| `src/` | C++ and CUDA files together in one directory per feature |
| `tests/` | Native checks in the same feature directories as the source |
| `proofs/` | Lean models and [instructions for changes to physics rules](proofs/SKILL.md) |
| `scripts/` | Build, setup, and check scripts |
| `experiments/` | One-off scripts, benchmarks, and results. Do not import from here. |
| `docs/` | `OKF` documentation bundle: ADRs, tutorials, how-to guides, reference, and explanation |

## Pull requests

Use a GitHub pull request for every change to `main`, including documentation and configuration.

1. Create a branch from the latest `main`. Commit and push only to that branch.
2. Open a pull request against `main` on GitHub.
3. Wait for the checks to pass, then merge the pull request on GitHub.

## Documentation

- Follow `docs/reference/ste-style-guide.md` and `docs/reference/okf-bundle-spec.md`.
- Start new documents from `docs/templates/`, and record decisions as ADRs in `docs/adr/`.
- Add a dated entry to `docs/log.md` for each documentation change.
- Run `vale README.md AGENTS.md docs`. Fix every error and warning.

## Code style

- 120-column limit in all languages (`docs/adr/0002-source-layout-and-code-style.md`).
- Match the surrounding code. Keep changes small and focused.

## Language sections

Keep the public headers limited to state, array views, configuration, and simulation calls.
Use the [same interface](docs/reference/agent-interface.md) for each brain.
The [agent application](https://github.com/SlyDucc/bruh) owns its language bindings and reference comparisons.

### C++

- Group `src/` and `tests/` by feature. See [ADR 0002](docs/adr/0002-source-layout-and-code-style.md).
- Build and test: `scripts/build_cpp.sh` (output in `build/cpp/`).
- Use C++20 without GNU extensions. Use `-Wall -Wextra -Wpedantic`.
- Style: Sim adapts Google C++ style. Use 120 columns, `clang-format` and `clang-tidy -p build/cpp`.
  Headers use `#pragma once`. Functions and variables use `snake_case`; types use `PascalCase`.

### CUDA

- Read [C++ and CUDA style](docs/reference/cuda-style-guide.md) before writing kernels.
- Keep `.cu` and `.cuh` files beside the C++ files for the same feature. Share the physics rules in headers.
- Keep the CPU build independent of CUDA.
- Run `scripts/build_cuda.sh` on an NVIDIA GPU. Build output goes to `build/cuda/`.
- Check the same physical cases on the CPU and GPU before timing a change.
- Test that each world gives the same result alone and in a batch on the same device.
- Run the [memory and safety checks](docs/reference/cuda-memory-and-safety.md) after kernel changes.
- Use [paired benchmarks](docs/reference/performance-and-benchmarking.md). Record the device, workload, and samples.
- Keep builds, checkpoints, raw traces, and benchmark results out of Git. See `.gitignore`.
- See [CUDA setup](README.md#cuda) for the local toolkit and CTest commands.
