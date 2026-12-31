---
type: Reference
title: "Agent interface"
description: "Defines the native environment calls, state fields, commands, reset modes, and safety checks."
status: active
tags:
  - agents
  - cuda
  - reference
generated:
  by: human+agent
  at: "2026-12-31T02:41:00Z"
stale_after: "2027-06-30"
---

# Agent interface

The [C++ interface](../../src/agents/environment.h) and [CUDA interface](../../src/agents/environment.cuh)
accept commands and write only the current state.
A `Frame` holds the world and body arrays. Use `frame.read()` for a read-only view of those same arrays.
The [example](../../README.md#run-a-world) uses that view to control several agents.

## Calls

| CPU | GPU | Effect |
| :--- | :--- | :--- |
| `reset` | `reset_cuda` | Initialize the selected worlds or bodies |
| `step` | `step_cuda` | Apply commands and write the next frame |

Both calls return `void`. The CPU calls finish before they return.
The CUDA calls queue work on the supplied stream. Keep the buffers valid until the work finishes.
The [CUDA client](../../tests/agents/environment_test.cu) shows the order of the device calls.

## State

Let `W` be the number of worlds and `A` the number of agents per world.
Let `K` be the number of vocal channels. The default is zero.
The last dimension has stride one. A row belongs to agent `a` of world `w` at index `w * A + a`.

A frame holds the [cell arrays](material-physics.md#storage), bodies, a key, and two clocks per world.
The key contains two unsigned 32-bit words. The tick and step counters use signed 32-bit integers.
Both counters wrap after 32 bits.

| Body fields | Shape | Type |
| :--- | :--- | :--- |
| `pos` | `[W,A,3]` | `int32` in x, y, z order |
| `facing` | `[W,A]` | `int32`, values 0 to 3 for +x, +z, -x, -z |
| `energy`, `health`, `body_temp`, `oxygen` | `[W,A]` | `float32` |
| `alive`, `grounded` | `[W,A]` | Byte |
| `signal` | `[W,A,max(1,K)]` | `float32` |
| `inv_mat`, `inv_age`, `inv_burn`, `inv_has`, `inv_moisture` | `[W,A,inventory_size]` | Byte |
| `inv_temp` | `[W,A,inventory_size]` | `bfloat16` |

A body's energy is its current reserve. Each agent decides which readings to remember.
The caller can use `alive` to decide when to reset a world.
Use the [body parameters](../../src/agents/body_config.inc) to set physical limits and inventory size.
The library checks dimensions and needs finite parameters.
Use a valid material catalog with finite starting temperatures and in-range material products.

## Actions

The caller fills three arrays and passes them as [`sim::Actions`](../../src/agents/types.h).

| Field | Shape | Type | Meaning |
| :--- | :--- | :--- | :--- |
| `motion` | `[W,A,6]` | `float32` | Turn, forward, strafe, jump, pitch, yaw |
| `interaction` | `[W,A]` | `uint8` | One `sim::Interaction` code per agent |
| `signal` | `[W,A,max(1,K)]` | `float32` | Sound at `K=0`, otherwise the vocal channels |

Motion and signal values use the range `[-1,1]`. Sim clamps finite values and replaces nonfinite values with zero.
A command with all zeros leaves the agent idle. Gravity and other physical effects still apply.

| Motion column | Effect |
| :--- | :--- |
| `kTurn` | Turn a quarter turn left or right before moving |
| `kForward` | Move backward or forward |
| `kStrafe` | Move left or right |
| `kJump` | Jump or climb when the value exceeds 0.33 |
| `kPitch` | Aim down or up |
| `kYaw` | Aim left or right relative to the new facing |

By default, turn, movement, and aim use negative and positive directions for values outside `[-0.33,0.33]`.
The larger absolute movement value wins. A tie chooses the forward axis.
A nonzero pitch direction with absolute yaw less than `0.25` aims directly up or down.
A sound channel activates when its absolute value exceeds `0.2`.

| Code | Interaction | Effect |
| :--- | :--- | :--- |
| 0 | `None` | Skip the interaction |
| 1 | `Eat` | Eat an edible target or a held item when the target is empty |
| 2 | `PickUp` | Move a portable item into an empty inventory slot |
| 3 | `Place` | Place a held item at an empty site |
| 4 | `Dig` | Work on the target material until it breaks |
| 5 | `Push` | Exchange the target parcel with the parcel at the empty site beyond it |

An empty site contains a material such as air.
A successful push moves both [parcels](physics-verification.md#closed-transport).
Each parcel keeps its temperature, charge, burn, age, and moisture.
Light stays at each site. Both sites lose their dig progress.

Unknown codes act as `None`. Success depends on the current state.
For example, two agents can request the same item. Sim resolves the requests in a seeded order.

### Continuous movement

To use continuous movement, set `StepOptions.continuous` before a call to `step` or `step_cuda`.
Supply two separate arrays of type `float32` with shape `[W,A,kPoseWidth]`.
Set each row of `before` to zero at birth. Use the result in `after` as the next input.
For a replay, keep these arrays with the corresponding frames.

| Columns | Contents |
| :--- | :--- |
| 0 to 2 | Position offsets from the reference cell, in x, y, z order |
| 3 to 5 | Change of position in cells during the action, before physics |
| 6 | Heading relative to `facing`, in quarter turns |
| 7 and 8 | Pitch and yaw relative to the body, in quarter turns |
| 9 | Fraction of a dig stroke on the current target |
| 10 to 13 | Coordinates and material of that target |

Each continuous body is an upright capsule with a radius of 0.35 cells.
Its total height is 0.9 cells, including both rounded ends.

The straight section is 0.2 cells high.
Add the x and z offsets to the horizontal center of the cell at `pos`.
Add the y offset to the bottom of the cell to find the lowest point of the body.

Each turn adds up to one quarter turn. Forward and lateral speeds combine into a velocity of at most one cell per step.
Sim checks the full path against solid cells, the boundary, and other live bodies.
The body can slide along a wall. The rounded bottom can rest on a ledge or on another body.

Movement cost scales with the actual displacement. Turn cost scales with the angle.

A positive jump value sets the height in cells. A full jump can climb a step if there is clearance.
After movement, pitch and yaw direct a ray from the center of the capsule.
The ray extends 0.65 cells beyond the surface. Placement and pushing cannot put material inside a live body.

If a material moves into a body, Sim first adjusts its position within the cell.
If necessary, Sim then tries to lift the body by up to one cell. A trapped body takes crush damage.
Sim uses the reference cell for temperature and oxygen.

For an older continuous recording that used cell occupancy, set `continuous.legacy_cells` to `true`.
Without pose arrays, Sim uses the discrete commands.

Optionally supply `effort`, a `float32` array of shape `[W,A]`.
Each dig uses up to one stroke and costs energy in proportion to the work.
Consecutive digs at the same site and material add up to a full stroke.
A change of target or action clears any fraction. Without this array, each dig uses a full stroke.

## Ownership

1. Allocate two blocks of `state_bytes(env)` bytes. Use `bind_state` for each block.
2. Allocate `environment_bytes(env)` bytes for temporary storage. Reuse it for steps and resets.
3. Use at least four-byte alignment for each block. Keep writable buffers separate from other buffers.
4. Supply device pointers for all arrays on CUDA. Use `upload_catalog` for host tables.
5. For separate arrays, set the fields in the views directly. The caller must supply the specified lengths.
   Sim checks span lengths, alignment, and overlap. A raw pointer contains no allocation length.

The binding calls construct views without moving data.
Sim checks the inputs before launching work. Invalid sizes and overlapping outputs cause `std::invalid_argument`.
See [stream safety](cuda-memory-and-safety.md) for asynchronous errors.

## Reset

`reset(env, state, options, workspace)` changes only the selected worlds.
An empty selection includes all worlds. Otherwise supply a byte per world. A nonzero byte chooses that world.

| Mode | Cells | Tick |
| :--- | :--- | :--- |
| `Fresh` | Air inside the shell, default temperatures, fields at rest | Zero |
| `UseCells` | Keep the supplied valid cells, including any fluid fields | Zero |
| `BodiesOnly` | Keep the current cells | Keep the current tick |

A fresh fluid world starts with pressure from its columns and zero motion.
Only this mode needs reset workspace. Use `reset_bytes(env)` for a reset without a step.
Each selected world starts at step zero with empty inventories and zero signals.
The key is split number one of `{0, first_seed + w}`. The optional `seeds[W]` supplies both words per world.

By default, Sim places agents at evenly spaced passable sites on the interior floor.
Supply `spawn[W,A,3]` to choose interior positions, including positions in blocked cells.
If placement fails, the world starts with dead agents at a safe position.

## Step

`step(env, input.read(), actions, output, substeps, workspace)` uses separate input and output frames.
The world key splits into the next key, the action key, and the physics key.
Sim uses the action key to order conflicts. Each world resolves its own conflicts.

Sim copies the input frame into the output buffers and applies each command once.
With fluid flow, Sim compares each site before and after all commands.
A change of material clears motion on the faces of that site.
A change of material or gas density updates pressure at the site and in the fluid under it.
For example, two pushes can replace cool air with warm air at the same site.
Faces keep their motion when the materials on both sides stay the same.

Sim runs the requested number of ticks, then updates burial, damage, oxygen, energy, and health.
Zero ticks still give one action and body update. The caller swaps the frames for the next step.
Use `StepOptions` to set the pass schedule clock, residue, continuous motion, and heat exchange.
See [worlds and schedules](material-physics.md) for pass rates.

Set `Environment::season_ticks` to the number of physics ticks in a full
[daylight cycle](material-physics.md#seasonal-daylight). The default is zero for constant daylight.
The cycle follows each world's tick. A reset with `BodiesOnly` keeps the current season.

## Body heat exchange

To use [heat exchange](../../src/agents/heat.h), set `StepOptions::heat` for each action.
Empty arrays keep the original body temperature update.
Use the same device and [buffer ownership](#ownership) as the other step arguments.

| Field | Shape and type | Meaning |
| :--- | :--- | :--- |
| `outdoor` | `[W]` float | Outdoor air temperature in degrees Celsius |
| `direction` | `[W]` signed 32-bit integer | Wind travels along `+x`, `-x`, `+z`, or `-z` for codes 0 to 3 |
| `readings` | Optional `[W,A,7]` float | Heat budget for this action |
| `effort` | Optional `[W,A]` float input | Fraction of voluntary heating capacity to use |
| `active_cost` | Optional `[W,A]` float output | Energy spent on voluntary heating |
| `solar` | Optional `[W]` float input | Body temperature gain per action in full sunlight |
| `solar_gain` | Optional `[W,A]` float output | Degrees absorbed from sunlight before exchange |

Use finite temperatures. The shared `ThermalConfig` sets the wind speed in metres per second.
Its `reach` is a positive number of cells smaller than both horizontal dimensions.

An open path directly upwind carries the full wind speed. A barrier reduces this speed.
The reduction decreases with distance in open air. A closed room can block wind beyond the reach setting.

The model checks parallel paths on both sides and one cell higher than the body.
A path has to connect to the body without passing through a wall.
The model also checks for open sky over the body or either open side.

The direct path accounts for half of the possible reduction in wind speed.
Each of the three parallel paths and the sky check accounts for one eighth.
These weights approximate the flow around an obstacle.
A single adjacent block in open air cuts the wind speed in half.

The default setting is `Airflow::Ventilated`.
Each step replaces 75 percent of exposed air with outdoor air.
Under a roof, this fraction increases with local wind speed from zero in still air to 75 percent at 9 m/s.
Faster wind keeps the same maximum fraction.

The model uses the same wind paths for air and bodies.
Air can enter an open side even when the roof blocks the vertical path.
A closed room has no forced air exchange. Heat still moves through the six faces of each cell.

Two settings reproduce earlier recordings.
Use `Airflow::Bypass` for flow around obstacles without forced air exchange under a roof.
Use `Airflow::SingleRay` for the original model, which checks only the direct path and also stops at a roof.

The step sets `Batch::surface_resistance` for contacts between air and solid or powder cells.
The [transfer limit](../../src/chemistry/temperature.h) includes the resistance of half a wall cell and an air film.
The model uses a film coefficient of 8 watts per square metre per kelvin.
Wood slows heat loss more than metal at the same thickness.

The paid part of `life_cost` generates heat. The other action costs do not generate heat.
A body can spend extra energy to shiver up to `max_shiver` or its remaining energy, whichever is lower.
A zero `heat_per_energy` disables all metabolic heating and its extra costs.

By default, demand increases with the core temperature deficit up to `max_shiver` at a deficit of 10 degrees.
Set `ThermalConfig::loss_response` to true to make the cost respond to local heat loss.
The body estimates heat loss at `initial_temp` with the same transfer rate as the actual exchange.
It subtracts the heat from maintenance and adds 1% of the difference between `initial_temp` and core temperature.
Shivering supplies 20% of a positive deficit, subject to the fuel limits.
At the same core temperature, shelter can reduce fuel use before the body warms up.

To let each agent generate extra heat, set `ThermalConfig::max_active` to a positive energy limit per action.
The default is zero. Give each body a command in `HeatExchange::effort`, independent of digging effort.
Sim limits finite commands to the range from 0 to 1. Missing and nonfinite commands give zero effort.

The agent requests `effort * max_active` energy units and spends at most the energy left after shivering.
This command works at any core temperature and can cause heat damage. Set `max_shiver` to zero to disable the reflex.
Multiply the energy spent on maintenance, shivering, and voluntary heating by `heat_per_energy` to get metabolic heat.
The optional `active_cost` output gives the actual expense for each body, even if you omit `readings`.

To heat bodies with sunlight, supply a finite, nonnegative `solar` value for each world along with the weather arrays.
Sim treats missing, negative, and nonfinite values as zero. Set the value to zero at night.
The gain adds to metabolic heat before exchange. It costs no energy and does not change the light available to plants.

Sim multiplies this input by the [light](material-physics.md#seasonal-daylight) stored at the body's cell.
Only overhead layers reduce the light. A body at the water surface sees the light that reaches the surface.
If no `Light` or `Life` pass runs, Sim uses the stored value. This includes steps with zero material ticks.
The stored value is zero after a fresh reset.

The body exchanges heat with its cell once per action, after the material ticks and before health changes.
Wind increases the rate in air. Liquids use a separate rate. Insulation slows transfer in both directions.
Set `insulation` from 0 to 1 to block that fraction of the transfer in still air.

Each body has the heat capacity of four air cells. The model uses simulation units for heat production and transfer rates.
By default, bodies in the same cell exchange heat in slot order.

Set `ThermalConfig::simultaneous` to true to give all live occupants the same initial cell temperature.
The transfer rate then accounts for the total heat capacity of those bodies.
Each body pays for its own metabolic heat. Sim adds the signed transfers and rounds the new cell temperature once.
The heat that remains in the cell can warm the occupants on later steps.

Slots that started dead have zero readings, active cost, and solar gain.

| Column | Reading |
| :--- | :--- |
| 0, 1 | Wind protection before and after the step, from 0 to 1 |
| 2 | Local temperature before exchange |
| 3 | Metabolic heat generated in degrees of body temperature |
| 4 | Heat lost in degrees of body temperature. A negative loss means the cell warmed the body. |
| 5 | Energy spent on automatic shivering only |
| 6 | Local wind speed |

## Verification scope

The [physics invariants](physics-verification.md) define which changes each pass permits.
The [native tests](../../tests/agents/environment_test.cpp) check reset coverage, retained worlds, and buffer isolation.
The [action test](../../tests/agents/action_domain_test.cpp) checks every binary32 encoding.
The [CUDA test](../../tests/agents/action_domain_test.cu) checks the same domain on the device.
The [heat tests](../../tests/agents/heat_test.cpp) compare shelter materials, openings, water, and shared rooms.
The [solar tests](../../tests/agents/solar_heat_test.cpp) check the light clock, overhead cover, and heat budget.

The optional [Z3 checks](../../tests/agents/contract_proofs.cpp) cover the index bounds and reset placement.
They also check that movement blocks are disjoint and paired moves preserve the eight parcels in a block.

The [transport tests](../../tests/worlds/replay.h) compare parcels before and after 17 closed movement or flow ticks.
Reactions, eating, growth, and contact with the boundary can change the amount of a material or its energy.
The checks do not establish conservation for arbitrary catalogs or prove every kernel correct.
See [replay criteria](determinism-and-parity.md) for checks across devices and batch sizes.
