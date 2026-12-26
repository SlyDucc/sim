---
name: physics-contracts
description: Check changes to floor placement, motion controls, block movement, parcel exchange, and fluid cycles.
---

# Physics contracts

Compare the proposed changes with the [coverage and assumptions](../docs/reference/physics-verification.md).
The last source review used `9d5f1b5e06ef60b7529650f71349a9db4318b5c5`.

| Source under `src/` | Functions | Checks |
| :--- | :--- | :--- |
| `agents/actions.h` | `clip`, `control`, `interaction` | `actions_proof.cpp` |
| `agents/reset.h` | `floor_rank` | `Placement.lean`, `floor_proof.cpp` |
| `movement/movement.h` | `Block::index`, `Block::resolve`, `slide_path` | `owner`, `resolve`, and `slide` proofs |
| `movement/movement.h`, `worlds/state.h` | `exchange`, `load`, `store` | `Transport.lean`, `exchange_proof.cpp` |
| `fluids/flow.h` | `owns_cycle` | `cycle_proof.cpp` |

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
