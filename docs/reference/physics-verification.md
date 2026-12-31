---
type: Reference
title: "Physics verification"
description: "Defines invariants for placement, actions, closed transport, and independent worlds."
status: active
tags:
  - physics
  - verification
  - reference
generated:
  by: human+agent
  at: "2026-12-31T02:41:00Z"
stale_after: "2027-06-27"
---

# Physics verification

These rules apply to the [native interface](agent-interface.md) on both the CPU and GPU.
The caller supplies a valid grid, catalog, and initial state.
The [buffer contract](agent-interface.md#ownership) specifies lengths, alignment, and ownership.

## Reset and step

- A fresh reset initializes every state field in each selected world. Every material ID names a catalog entry.
- A partial reset leaves each unselected world unchanged.
  [Reset modes](agent-interface.md#reset) define which fields stay.
- Default placement uses distinct passable floor sites in order when enough sites exist.
  One agent takes the middle site at index `sites / 2`.
  For multiple agents, round `agent * (sites - 1) / (agents - 1)` to the nearest integer. Ties go to even indices.
- A finite motion command outside `[-1, 1]` saturates at the nearest endpoint. A nonfinite command becomes zero.
  An unknown interaction code acts as `None`. Every cell access must stay in its world.
- A step reads the input state and actions and writes the next state.
  Zero ticks still apply the actions and update the bodies. Sim reports only current state.

## Closed transport

A parcel holds material, temperature, charge, burn, age, and moisture when present.
A closed pass only moves parcels. Each output site takes one input parcel, and each input parcel appears once.
Count duplicates. Checking material totals alone would miss a swap that left the moisture behind.

1. Each movement phase partitions a world into blocks of eight sites. Each site belongs to one block.
2. A solid or reserved site stays fixed. The powder pass also locks shell sites when it protects the shell.
3. A proposal succeeds if its sites are distinct, unlocked, and still free.
   An accepted proposal keeps both sites. Each site names the other as its source.
   The smaller cell index performs the exchange once. A site without a partner keeps its parcel.
4. A directed fluid cycle with two or more sites has one owner, the smallest cell index in that cycle.
   The owner carries each parcel to its target and marks each cycle site as reserved.
   A path into the cycle cannot take one of its parcels. A site that targets itself stays fixed.

These rules preserve the collection of complete parcels through any sequence of closed passes.
Reactions, growth, eating, heat transfer, and boundary changes can change parcel fields.
The conservation claim excludes those operations.

## World independence and replay

Keep each world's configuration, inputs, clocks, and random keys together.
Selecting, duplicating, or reordering independent worlds must give each one its original result.
On the same device and build, exact changes must preserve every output bit for each replay frame.
Use the [replay criteria](determinism-and-parity.md) for comparisons across devices.

## Proof coverage

[Lean](../../proofs/) checks mathematical models. ESBMC checks functions from the shared headers as C++20.
The [script](../../scripts/check_proofs.sh) keeps loop checks active with a default unwinding bound of 10.
It uses Bitwuzla for bit vectors and floating-point operations. Logs go to `build/proofs/`.

| Rule | Check | Inputs and limits |
| :--- | :--- | :--- |
| Floor placement | [Lean](../../proofs/Placement.lean) | Two or more agents with enough passable sites |
| `floor_rank` | [ESBMC](../../tests/agents/floor_proof.cpp) | 1, 3, 4, or 8 agents and all valid site counts |
| Commands | [ESBMC](../../tests/agents/actions_proof.cpp) | All float bits, byte codes, and integer coordinates |
| Reset | [ESBMC](../../tests/agents/reset_proof.cpp) | Two `4×6×8` worlds, two agents each, and all reset modes |
| Thread assignment | [Lean](../../proofs/Launch.lean) | [CUDA kernel entries](#cuda-kernel-entries) |
| Original temperature and damage | [Lean](../../proofs/Thermal.lean) | [CUDA body update](#cuda-body-update) |
| Body heat exchange | [Z3](../../tests/agents/contract_proofs.cpp) | Real numbers before rounding |
| Charge diffusion | [Lean](../../proofs/Charge.lean) | [CUDA charge diffusion](#cuda-charge-diffusion) |
| Block addresses | [Lean](../../proofs/Blocks.lean) | Any even grid, all eight phases, either mirror per block |
| Block ownership | [ESBMC](../../tests/movement/owner_proof.cpp) | All phases on four grid shapes |
| Diagonal slides | [ESBMC](../../tests/movement/slide_proof.cpp) | Shortest face paths inside one block |
| Swap order | [Lean](../../proofs/Swaps.lean) | Any ordered list of proposals per block |
| Swap choices | [ESBMC](../../tests/movement/resolve_proof.cpp) | Eight local sites, both mirrors and both pass modes |
| Competing moves | [ESBMC](../../tests/movement/conflict_proof.cpp) | Two powders and all 256 reservation masks |
| Parcel transfer | [ESBMC](../../tests/movement/exchange_proof.cpp) | Two of eight sites, with or without moisture |
| Cycle owner | [ESBMC](../../tests/fluids/cycle_proof.cpp) | Every map from eight sites to those sites |
| Fluid cycles | [Lean](../../proofs/Cycles.lean) | Any finite map of sites to sites in the same world |
| Parcel rotation | [ESBMC](../../tests/fluids/rotation_proof.cpp) | All four-site maps with or without moisture |
| Closed passes | [Lean](../../proofs/Transport.lean) | Any finite sequence of permutations, including paired moves |

The command check reads any motion column and any of four vocal channels.
It checks the strict thresholds after Sim replaces nonfinite inputs and clamps finite inputs.
The [Z3 checks](../../tests/agents/contract_proofs.cpp) bound the byte count and row offsets of each agent array.
They also check the integer indices of each group of up to 32 channels in the signal reduction.

For [body heat exchange](agent-interface.md#body-heat-exchange), the model checks the signed heat balance.
The temperature difference cannot change sign when conductance is at most `1 / (1 + body capacity / cell capacity)`.
For simultaneous exchange, use the sum of the body capacities in the same bound.
The proof checks that the mean body temperature and the cell temperature cannot cross.
The [shared cell tests](../../tests/agents/shared_heat_test.cpp) check slot order, signed transfers, and cell rounding.
The checks also cover insulation and the energy available for shivering and voluntary heating.

With sunlight, the model bounds the absorbed heat between zero and the input for full sunlight.
It checks the heat balance of the body and the cell after this input.
The [solar tests](../../tests/agents/solar_heat_test.cpp) check light transmission and the reported gain.

An effort from 0 to 1 can consume only the fuel left after shivering, up to the active limit.
Zero effort preserves the passive fuel budget.
At fixed core and air temperatures, lower heat transfer cannot increase fuel demand in air colder than the target.
These checks use real arithmetic and exclude floating-point rounding and transfers between cells.

For path weights from zero to one, the combined protection cannot exceed the direct wind shadow.
An open path leaves some wind. An isolated block gives half of the direct protection.
Under a roof, the model checks that a draft replaces at most 75 percent of the air per step.
It also checks that the new air temperature stays between the local and outdoor temperatures.

The reset test checks the work counts and runs the shared code for one cell and one world's bodies.
It marks one entry per field in either world and checks which entries change.
It covers all selection bytes, both key sources, explicit 32-bit spawn coordinates, and zero or four vocal channels.
The check uses two gases, a solid shell material, and two inventory slots per agent.
It omits host validation, fluid fields, and default placement.

The script accepts a proof only when ESBMC reports a passed assertion with a message from the source.
It checks that an automatic alignment check alone cannot satisfy this condition.
It also changes copies of two headers to bypass vocal input limits and use the wrong signal stride.
Each change must fail its specific assertion.

Lean proves that a batch gives the same answer as separate runs when each world uses only its own state and schedule.
[Check.lean](../../proofs/Check.lean) allows only `propext`, `Classical.choice`, and `Quot.sound`.

The checks cover specific rules. They do not establish that every call uses valid buffers or a correct schedule.
The [native tests](agent-interface.md#verification-scope) exercise complete calls.
Run them on the GPU to test device code, stream ordering, and memory access.

## CUDA kernel entries

The [launch model](../../proofs/Launch.lean) follows the [shared dispatcher](../../src/simulation/execution.cuh).
It skips empty work. Each other launch has 1 to 1024 threads per block.
The total number of items must fit in a signed 32-bit integer.

For up to 65,535 worlds with at least one block of items each, the dispatcher uses one row per world.
Otherwise it numbers items across all worlds. With a single world the kernel always takes the row path.
Lean proves that each valid world and item has exactly one thread in the model.
It also proves that the unsigned thread index cannot wrap, including in a partial block.

The [CUDA check](../../scripts/check_launch_ptx.sh) reads all 62 kernel entries from four SM 120 release files.
The [extractor](../../tests/simulation/launch_ptx.lean) checks the arguments, registers and branch targets.
Lean [interprets the selected instructions](../../proofs/LaunchPTX.lean) and checks 123 equations.

| Entries | Checks on compiled PTX |
| :--- | :--- |
| 46 shared simulation passes and 10 agent passes | Thread index, bounds check and choice of layout |
| Pipe search | Thread index and world limit |
| Clock update | Thread index, world limit, byte offset and addition modulo `2^32` |
| Pressure | Active flag for the world that owns the block |
| Downhill and support | World of each block and active flag |
| Support after all blocks finish | Thread index, column limit, world of each column and active flag |

The CUDA compiler checks the [field offsets](../../tests/simulation/launch_layout.cu).
The proof assumes valid launch arguments, buffers and grid sizes. It trusts the extractor and PTX semantics.
It does not check the host launch instructions, each callback, synchronization or final machine code.
The [device checks](cuda-memory-and-safety.md) cover execution on the GPU.

## CUDA body update

The [thermal model](../../proofs/Thermal.lean) checks the original update with empty weather arrays.
It takes the state of one live agent after the oxygen update.
It specifies the calculation of body temperature, health, energy and survival.
For the [threshold cases](../../tests/agents/effects_test.cpp), Lean represents finite values in units of `2^-149`.
It checks rounding to the nearest value with ties to even. These cases have no overflow.

At 17°C in a cell at −63°C the result is exactly 5°C. A fused operation gives the previous float.
At 66°C the order of rounding can change whether the agent survives contact with steam.

The [CUDA proof script](../../scripts/check_cuda_proofs.sh) builds the release library for SM 120.
It keeps the [PTX instructions][ptx] from [the agent kernel](../../src/agents/environment.cu).
The [translator](../../tests/agents/thermal_ptx.cpp) follows the registers from the oxygen store to the survival store.
For each of the two paths, Lean checks that the output expressions equal the model for all inputs.
Both sides use the same arithmetic operations. Each product and sum has a separate rounding step.

The script changes a temperature weight in one path and the damage calculation in the other. Both checks must fail.

This check trusts the translator, parameter layout, input registers and field addresses.
It assumes the agent reaches the update with the correct contact damage, oxygen and immersion state.
It does not prove the memory accesses, thread schedule, final machine instructions or hardware arithmetic.
See [ADR 0006](../adr/0006-cuda-thermal-verification.md) for the scope of this check.

[ptx]: https://docs.nvidia.com/cuda/archive/12.9.1/parallel-thread-execution/index.html

## CUDA charge diffusion

The [charge rule](../../src/chemistry/chemistry.h) sums the charge differences across conducting faces.
It multiplies this sum by the smaller of `3 * tick_s` and `1/6`. It adds the cell charge after rounding the product.
The final conversion rounds to the nearest integer with ties to even. The allowed range is −127 to 127.

The [charge model](../../proofs/Charge.lean) uses the same [finite arithmetic](../../proofs/Binary32.lean)
as the body examples. It checks both signs of the [metal and water case](../adr/0007-default-cpu-rounding.md).
At 0.05 seconds, separate rounding gives zero for the metal. Fused CPU replay gives −1 or 1.

For `n` conversions, Lean bounds the sum of the absolute conversion errors by `n/2` charge units.
This also bounds the magnitude of the net conversion error.
Account separately for earlier arithmetic, changes at the range limits and charge consumed by material changes.

The [extractor](../../tests/chemistry/charge_ptx.lean) reads the two charge kernels from the SM 120 release build.
One runs charge alone. The other runs after heat and fire. Each has two paths for the batch layout.

The extractor checks the tick load, signed byte and six inputs to the sum.
Lean [interprets the instructions](../../proofs/ChargePTX.lean) from scaling the tick through the range limits.
It checks all four expressions against the same rule for any input values and shared arithmetic operations.

This check trusts the extractor and the roles of the input registers.
It assumes the correct cells, conductor masks, branch conditions and table entries.
It stops before material changes and stores. The [device tests](../../tests/worlds/worlds_test.cu)
check the resulting materials and charges for both signs.

## Movement

The [block model](../../proofs/Blocks.lean) uses row-major indices. A corner past the end of an axis wraps to zero.
Lean proves that site indices and block addresses map back to each other.
A pass that visits every block once visits every site once, even when blocks mirror the x and z axes.

The native block checks use grids of `4×4×4`, `10×8×6`, `16×10×16`, and `32×16×32`.
The [Z3 checks](../../tests/agents/contract_proofs.cpp) cover the axis formula for any valid even extent.

The [swap model](../../proofs/Swaps.lean) takes proposals in order after the material and path checks.
It proves that every accepted pair comes from a proposal. Later proposals cannot change the pair.
For every proposal between distinct unlocked sites, at least one site has a partner at the end.

Only the smaller cell index writes the pair. No write touches a locked site or another block.
For fixed proposals, any order that visits each site once gives the same output and preserves all parcels.
The model takes the proposal order as input. It does not choose materials, paths, or random draws.

The native resolver test uses local indices for the eight sites. A reserved source of `-1` means no move.

The [conflict test](../../tests/movement/conflict_proof.cpp) calls `move_block` with grid indices.
Two powders compete for one liquid site through a shared opening in the interior of a `4×4×4` world.
The test checks both mirror choices, both pass modes, all reservation masks, and optional moisture.
It uses a fixed layout and a zero key.

## Fluid cycles

The [fluid pass](../../src/fluids/flow.h) chooses one target for each site before it moves any parcel.
For targets `[1, 0, 1]`, sites 0 and 1 exchange parcels. Site 2 keeps its parcel even though it targets site 1.

The [search proof](../../proofs/CycleSearch.lean) follows the slow and fast cursors in `owns_cycle`.
For a map of `n` sites, the search stops within `n` visits by the slow cursor.
Only the least index of a cycle with two or more sites starts a rotation.
Each moving site has exactly one writer.

The [rotation proof](../../proofs/Rotation.lean) follows the parcel that the owner saves before each store.
The first return to the owner completes the cycle. Each destination receives its predecessor's original parcel.
Any order that runs each candidate once gives the same result and preserves all complete parcels.

The native rotation check supplies all 256 target maps on four sites to the second callback in `transport`.
It runs the candidates in index order with empty reservations and an unwinding bound of five.
It checks every parcel field, reservations, light, and dig progress against a separate walk from the destination.
These checks assume valid, fixed targets. They exclude target selection, compiler output, and GPU scheduling.

## Pressure relaxation

The [projection pass](../../src/fluids/flow.h) sets the weight to zero on the shell.
The solver reuses that weight to skip neighbor reads on every sweep.
Standalone pressure systems can supply arbitrary weights. The solver checks the boundary first for those calls.

[Lean](../../proofs/Relaxation.lean) proves the old and new conditions give the same result for any number of sweeps.
It assumes zero shell weights for projection and the same update of pressure and rounding bits.
For each axis, it proves that both neighbor addresses of an active site stay in the field.
This assumes valid row-major strides and an interior coordinate on that axis.

[ESBMC](../../tests/fluids/relaxation_proof.cpp) checks one sweep at any shell site of a `4×4×4` grid.
It tests finite incoming pressure and arbitrary standalone weights. The test omits face buffers to catch any face read.
Both projection paths must set the weight and pressure to zero for a solid or liquid shell site.
This check covers one active world and a positive finite tick duration.
The [flow test](../../tests/fluids/flow_test.cpp) runs the native solver on the whole grid.

## Storage precision

Sim stores some cell fields, including temperature, in `bfloat16`.
The [conversion](../../src/worlds/state.h) rounds a binary32 value to the nearest representable value.
At a tie, it chooses the value with an even low bit. It preserves the sign of zero and infinity.
All NaNs become the quiet NaN `0x7fc0`.

The [Lean proof](../../proofs/BFloat16.lean) uses the binary32 bits after removing the sign.
The following bounds apply to one conversion.

| Input magnitude | Guarantee |
| :--- | :--- |
| Zero or subnormal | Absolute error at most 2⁻¹³⁴, including values that round to zero |
| Normal, less than `0x7f7f8000` | Relative error at most 1/256, including a carry into the next exponent |
| `0x7f7f8000` through `0x7f7fffff` | The finite input rounds to infinity |

For a subnormal, 32,768 binary32 increments of 2⁻¹⁴⁹ give the absolute limit.
At its own exponent, a normal input has at least 8,388,608 binary32 increments.
The proof compares both significands on that scale.
Repeated rounding, heat exchange, and comparisons between densities can change later results.
The bound gives no limit on the error across a rollout.

[ESBMC](../../tests/worlds/bfloat16_proof.cpp) checks the shared implementation against the magnitude formula.
The [CUDA test](../../tests/worlds/bfloat16_test.cu) compares all binary32 inputs with CUDA rounding and Sim's NaN rule.
It also checks the bits from decoding all 65,536 stored values.

## Order of checks

1. Specify the invariant, valid inputs, and operations that can change the quantity.
2. Prove the rule and check the assumptions in the shared source. State any input or loop bounds.
3. Record a [baseline](performance-and-benchmarking.md) with fixed inputs and timing boundaries.
4. Measure one exact optimization at a time. Keep the workload and precision fixed.
5. Repeat the proofs, native replays, and [CUDA safety checks](cuda-memory-and-safety.md) on the candidate.
6. For an approximation, specify its error limit and range. Check whether it changes any discrete decision.

[ADR 0004](../adr/0004-physics-verification.md) describes the role of each verification tool.
