# Knowledge bundle log

This file records chronological updates to the `docs/` Open Knowledge Format (`OKF` v0.2) bundle.

## 2026-12-25

- Created the repository from the general project template.
- Added the `MADR` template and decisions on documentation and code style.
- Set up Vale with ASD-STE100, Google style rules, and the `Project` vocabulary.
- Added the [C++ and CUDA style guide](reference/cuda-style-guide.md) and GPU checks.
- Documented the separate CPU and GPU builds in the [architecture overview](explanation/architecture-overview.md).
- Added [determinism and parity](reference/determinism-and-parity.md) with a reaction draw checksum.
- Added [CUDA memory and safety](reference/cuda-memory-and-safety.md) and four sanitizer tests.
- Added [performance and benchmarking](reference/performance-and-benchmarking.md) for paired comparisons.
- Documented [local CUDA setup and GPU checks](../README.md#cuda).
- Added [ADR 0003](adr/0003-native-material-physics.md) and its [index entry](adr/index.md) for native physics.
- Documented the engine targets and data flow in the [architecture overview](explanation/architecture-overview.md).
- Added the [material interface](reference/material-physics.md) to the [reference index](reference/index.md).
- Updated [GPU checks](reference/cuda-memory-and-safety.md) to include complete physics ticks.
- Linked the [benchmark](reference/performance-and-benchmarking.md) to its runner.
- Added shared pass scheduling and field layouts to the [architecture overview](explanation/architecture-overview.md).

## 2026-12-26

- Documented the native CMake targets, package tests, and C++ client in the [README](../README.md).
- Updated the [agent notes](../AGENTS.md) and [tutorial](tutorials/getting-started.md) for the standalone builds.
- Grouped features in [ADR 0002](adr/0002-source-layout-and-code-style.md) and updated the [index](adr/index.md).
- Recorded the native boundary in [ADR 0003](adr/0003-native-material-physics.md).
- Updated the [architecture](explanation/architecture-overview.md) and [field guide](reference/material-physics.md).
- Linked [replays](reference/determinism-and-parity.md) and [benchmarks](reference/performance-and-benchmarking.md).
- Updated the [CUDA guide](reference/cuda-style-guide.md) and [safety checks](reference/cuda-memory-and-safety.md).
- Added the [agent interface](reference/agent-interface.md) to the [reference index](reference/index.md).
- Updated the [README](../README.md), [agent notes](../AGENTS.md), and [decision](adr/0003-native-material-physics.md).
- Described [data flow](explanation/architecture-overview.md) and [physics calls](reference/material-physics.md).
- Recorded [precision](reference/determinism-and-parity.md) and [device checks](reference/cuda-memory-and-safety.md).
- Documented the [agent verification scope](reference/agent-interface.md#verification-scope).
- Specified how a [push](reference/agent-interface.md#actions) moves both parcels and clears dig progress.
- Added [transport checks](reference/agent-interface.md#verification-scope) for complete parcels in each world.
- Listed the Z3 checks in the [automated tests](../README.md#verification).
- Added [reset and command checks](reference/physics-verification.md#proof-coverage) and their negative controls.
- Updated [ADR 0003](adr/0003-native-material-physics.md) and the [architecture](explanation/architecture-overview.md).
- Specified commands and frames in the [agent interface](reference/agent-interface.md) and [index](reference/index.md).
- Revised the [C++ example](../README.md#run-a-world) and [replay checks](reference/determinism-and-parity.md).
- Updated the [README](../README.md) and [agent notes](../AGENTS.md) to check the physical rules on both devices.
- Described [diagonal paths and pressure](reference/material-physics.md) and [replay](reference/determinism-and-parity.md).
- Specified how [parcel reservations](reference/material-physics.md#movement) affect fluid motion and pressure.
- Linked [agent checks](reference/agent-interface.md) and [CUDA checks](reference/cuda-style-guide.md) to those criteria.
- Clarified how to [compare timings after a physics change](reference/performance-and-benchmarking.md).
- Documented [pull requests](../AGENTS.md#pull-requests) in the agent notes and [README](../README.md#contributing).
- Recorded the verification decision in [ADR 0004](adr/0004-physics-verification.md) and the [ADR index](adr/index.md).
- Linked [physics verification](reference/physics-verification.md) from the [reference index](reference/index.md).
- Updated the [README](../README.md), [agent notes](../AGENTS.md), and [agent checks](reference/agent-interface.md).
- Added [proof coverage](reference/physics-verification.md#proof-coverage) and [commands](../README.md#verification).
- Linked the [maintenance instructions](../proofs/SKILL.md) from the [agent notes](../AGENTS.md).
- Added the [native fluid benchmark](reference/performance-and-benchmarking.md#native-fluid-benchmark).
- Added counterflow to the [pressure measurements](reference/performance-and-benchmarking.md#pressure-accuracy).
- Documented [fluid cycle ownership and parcel rotation](reference/physics-verification.md#fluid-cycles).
- Added [movement checks](reference/physics-verification.md#movement) for block addresses and competing swaps.
- Defined [pressure relaxation checks](reference/physics-verification.md#pressure-relaxation) and their limits.
- Recorded the [bfloat16 rounding limits](reference/physics-verification.md#storage-precision) and device checks.
- Documented the [pressure comparison](reference/performance-and-benchmarking.md#pressure-accuracy).
- Explained how [agent commands](reference/agent-interface.md#step) affect gas pressure and motion.
- Recorded [ADR 0005](adr/0005-body-temperature-rounding.md) and the
  [body rounding rules](reference/determinism-and-parity.md#agent-precision).

## 2026-12-27

- Recorded [ADR 0006](adr/0006-cuda-thermal-verification.md) and the
  [CUDA body update proof](reference/physics-verification.md#cuda-body-update).
  Added the verification commands to the [README](../README.md#verification).
- Recorded [ADR 0007](adr/0007-default-cpu-rounding.md) and the [ADR index entry](adr/index.md).
  Documented [CPU replay settings](reference/determinism-and-parity.md#cpu-rounding) and their
  [effect on charge](reference/material-physics.md#numerical-checks).
- Added the [CUDA charge checks](reference/physics-verification.md#cuda-charge-diffusion) and integer error bound.
  Updated the [verification commands](../README.md#verification).
- Documented the [CUDA kernel entry checks](reference/physics-verification.md#cuda-kernel-entries)
  and their [verification commands](../README.md#verification).
- Added [C++ terrain examples](../README.md#generate-terrain) and a
  [world generation reference](reference/material-physics.md#world-generation) for presets, callbacks, and GPU uploads.

## 2026-12-29

- Documented [fruit decay and seed growth](reference/material-physics.md#fruit-and-seeds) in the default catalog.
- Added the [groves, valleys, and washes presets](reference/material-physics.md#groves-valleys-and-washes) and
  [random starting positions](reference/material-physics.md#custom-terrain-and-starting-positions).
- Explained how the sampling order keeps the same ground columns when plant heights change.
- Described where plants start near pools without soil in `washes`.
- Added [seasonal daylight](reference/material-physics.md#seasonal-daylight) and its effect on growth and age.
  Documented the [agent setting](reference/agent-interface.md#step) and
  [replay input](reference/determinism-and-parity.md#replay-inputs).

## 2026-12-30

- Described [continuous movement](reference/agent-interface.md#continuous-movement), pose arrays, and dig effort.
- Updated the [CUDA launch checks](reference/physics-verification.md#cuda-kernel-entries) for the two movement paths
  and the pose update.

## 2026-12-31

- Described [capsule contacts](reference/agent-interface.md#continuous-movement), reach, and clearance.
- Added the movement setting to the [replay inputs](reference/determinism-and-parity.md#agent-precision).
- Described [body heat exchange](reference/agent-interface.md#body-heat-exchange) and the outdoor weather arrays.
- Updated the [proof coverage](reference/physics-verification.md#proof-coverage) for heat and the two new CUDA passes.
- Described [wind around barriers](reference/agent-interface.md#body-heat-exchange) and the bounds on wind protection.
- Added [air exchange through open sides](reference/agent-interface.md#body-heat-exchange) and its bounds.
- Added the [wind plain](reference/material-physics.md#wind-plain) and its initial height and spacing checks.
- Described [fuel use in cold air](reference/agent-interface.md#body-heat-exchange) and its verification.
- Added [voluntary heating](reference/agent-interface.md#body-heat-exchange), its fuel limits and replay inputs.
- Described [simultaneous heat exchange](reference/agent-interface.md#body-heat-exchange) in a shared cell.
- Added [solar heating](reference/agent-interface.md#body-heat-exchange) and its replay and heat balance checks.
- Described [water under a plain](reference/material-physics.md#water-under-a-plain) and the clay layer.
