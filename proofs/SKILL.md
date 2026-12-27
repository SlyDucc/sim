---
name: physics-contracts
description: Check placement, actions, body temperature, charge, movement, fluid cycles, pressure sweeps, and bfloat16.
---

# Physics contracts

Compare the proposed changes with the [coverage and assumptions](../docs/reference/physics-verification.md).
The last source review used `f3950c88f603c68c928db3db9048cabe94538784`.

| Source under `src/` | Functions | Checks |
| :--- | :--- | :--- |
| `simulation/execution.cuh` | `CudaFor::each`, `apply_pass` | `Launch.lean`, `LaunchPTX.lean`, `launch_ptx.lean` |
| `worlds/device_worlds.cu`, `simulation/simulation.cu` | Clock and pipes | `launch_ptx.lean` |
| `movement/movement.cu`, `fluids/relaxation.cuh` | Block and column owners, activity | `launch_ptx.lean` |
| `agents/actions.h` | `clip`, `control`, `interaction`, `Command`, `step`, `vocal` | `actions_proof.cpp` |
| `agents/environment.cu`, `agents/effects.h` | Body temperature and damage | `Thermal.lean`, `thermal_ptx.cpp` |
| `chemistry/chemistry.h` | `conduct`, `diffuse_charge` | `Charge.lean`, `ChargePTX.lean`, `charge_ptx.lean` |
| `agents/reset.h`, `agents/types.h` | `reset_batch`, `place`, `initialize`, `BodyFields::world` | `reset_proof.cpp` |
| `agents/actions.h`, `agents/buffers.cpp` | `volume`, `check_environment` | `contract_proofs.cpp` arithmetic models |
| `agents/reset.h` | `floor_rank` | `Placement.lean`, `floor_proof.cpp` |
| `movement/movement.h` | `Block::index` | `Blocks.lean`, `owner_proof.cpp` |
| `movement/movement.h` | `Block::resolve`, `slide_path` | `Swaps.lean`, `resolve` and `slide` proofs |
| `movement/movement.h` | `move_block` | `Blocks.lean`, `Swaps.lean`, `conflict_proof.cpp` |
| `movement/exchange.h`, `worlds/state.h` | `exchange`, `load`, `store` | `Transport.lean`, `exchange_proof.cpp` |
| `fluids/flow.h` | `owns_cycle` | `Cycles.lean`, `CycleSearch.lean`, `cycle_proof.cpp` |
| `fluids/flow.h`, `worlds/state.h` | `transport`, `load`, `store` | `Rotation.lean`, `rotation_proof.cpp` |
| `fluids/flow.h` | `project`, `solve`, `relax` | `Relaxation.lean`, `relaxation_proof.cpp` |
| `worlds/state.h` | `to_bf16`, `from_bf16` | `BFloat16.lean`, `bfloat16_proof.cpp`, `bfloat16_test.cu` |

For CUDA proofs, run `scripts/setup_cuda.sh` and `scripts/check_cuda_proofs.sh` after proof setup.
Compare `build/proofs/cuda/DeviceLaunch.lean` with all four release PTX files in the same directory.
Review any new entry or layout before changing the expected counts in `scripts/check_launch_ptx.sh`.
The altered instructions must fail at the named checks.

For the body update, check both layouts.
Compare the parameter offsets and register inputs with the settlement kernel in `build/proofs/cuda/environment.ptx`.
The two equations in `build/proofs/cuda/Device.lean` must pass. Both changed equations must fail.
If the compiler changes its instruction order, check the input and output roles before updating the translator.

For charge, compare the four equations in `DeviceCharge.lean` with the two `conduct` kernels in `simulation.ptx`.
Both files are in `build/proofs/cuda/`. Check the tick pointer, signed byte and six face differences in each path.
The wrong sums must fail in Lean. The extractor must also reject the other changes in `scripts/check_charge_ptx.sh`.

For movement, `conflict_proof.cpp` uses the zero key with both draw types to get opposite mirror choices.
In a scratch copy, let both ends of each pair exchange parcels. Check that ESBMC reports the wrong winner.
Repeat with a skipped reservation check.

For fluid rotation, `RotationOnly::each` selects the second callback by the length of its pass name.
The test supplies the targets. In a scratch copy, replace `c.store(j, parcel)` with `c.store(j, displaced)`.
Check that ESBMC reports the wrong predecessor. Remove the reservation write to check the separate site assertion.

For pressure checks, `ShellSite::each` uses the array length of the pass name as a template parameter.
ESBMC 8.9 can otherwise merge different lambdas in `project` into one callback.
After a pass change, break each projected weight assignment in a scratch copy to check that each stage runs.

1. Run `scripts/setup_proofs.sh` once on Linux x86-64. Run `scripts/check_proofs.sh` at the repository root.
2. Run `scripts/build_cpp.sh -DSIM_VERIFY_CONTRACTS=ON` with Z3. Follow the CUDA checks in the README.
3. On failure, read the Lean goal or the counterexample in `build/proofs/*.log`.
   Trace the inputs through the native caller. Check units, local indices, locked sites, and array lengths.
   A timeout or an unwinding failure leaves the claim open.
4. If the input can reach the rule, keep a native regression case and fix the code.
   If the model admits an impossible input, identify the caller check before changing an assumption.
5. For a deliberate rule change, update the specification, model, and native checks together.
   Add new Lean claims to `Check.lean`. Break the rule in a scratch copy and confirm that the intended check fails.
6. Repeat the checks on the clean candidate. Advance the review commit only after comparing all affected rules.
