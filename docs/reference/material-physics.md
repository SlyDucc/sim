---
type: Reference
title: "Material physics interface"
description: "Defines the entry points, array shapes, and schedule for the material engine."
status: active
tags:
  - physics
  - reference
generated:
  by: human+agent
  at: "2026-12-29T20:44:00Z"
stale_after: "2027-06-29"
---

# Material physics interface

Use the [agent interface](agent-interface.md) to run brains, bodies, and physics together.
Use these lower-level calls for physics alone.

Include [worlds.h](../../src/worlds/worlds.h) for owned host arrays.
Include [device_worlds.cuh](../../src/worlds/device_worlds.cuh) for owned GPU arrays.
Both interfaces use the same [state](../../src/worlds/state.h) and [schedule](../../src/simulation/simulation.h).

## Entry points

| Name | Input | Result |
| :--- | :--- | :--- |
| `sim::make_grid` | X, Y, Z, and optional world count | Grid with checked dimensions |
| `sim::Worlds` | Grid and first seed | Independent worlds with air inside a bedrock shell |
| `sim::generate_world` | One host grid, cells, and optional seed and settings | Replaces cells and returns a layout |
| `sim::material_id` | Material name | Byte ID in the default catalog |
| `sim::Worlds::cells` | None | Mutable view of all fields |
| `sim::Worlds::enable_flow` | Current world state | Adds pressure and motion fields |
| `sim::DeviceWorlds` | Host worlds and a CUDA stream | A copy of the worlds on the device |
| `sim::DeviceWorlds::download` | Matching host worlds | Copies results back and waits for the stream |
| `sim::Worlds::advance` | A schedule | Changes the host state and advances the clocks |
| `sim::DeviceWorlds::advance` | A schedule and block size | Queues the updates on the supplied stream |
| `sim::run_ticks` | Borrowed batch, schedule, and workspace | Changes only the cell arrays on the host |
| `sim::run_ticks_cuda` | Same device views, stream, and block size | Queues changes to the cell arrays on the GPU |

## Storage

Each axis has an even length of at least four. The last axis has stride one.
The total cell count must fit a signed 32-bit index.
A batch of zero worlds does no work. Gravity points toward decreasing `y`.

| Fields | Shape per world | Type |
| :--- | :--- | :--- |
| `material`, `age`, `burn`, `dig_progress`, `moisture` | `[X,Y,Z]` | Unsigned byte |
| `charge` | `[X,Y,Z]` | Signed byte |
| `temp`, `light` | `[X,Y,Z]` | `bfloat16` |
| `odor`, `sound` | `[X/2,Y/2,Z/2]` | `bfloat16` |
| `pressure_pa` | `[X,Y,Z]` | `float32` |
| `velocity_m_s`, `displacement` | `[3,X,Y,Z]` | `float32` |
| `exchange_m_s`, `exchange_displacement` | `[X,Y-1,Z]` | `float32` |

The C++ views store each `bfloat16` value as its 16 bits.
Use `sim::from_bf16` and `sim::to_bf16` for conversions.
Physics alone can omit dig progress and moisture. World generation and the agent interface need both fields.
Only fluid worlds need the five pressure and motion fields.

## World generation

Include [generation.h](../../src/worlds/generation.h) and link to `sim::sim`.
`generate_world(grid, cells, seed, options, chem, customize)` fills one world on the CPU.
The seed defaults to zero and controls the layout independently of the physics key and tick.
Supply all cell fields, including dig progress and moisture, without pressure or motion fields.
Use the default catalog or tables with the same material order.

For a batch, pass a grid with one world and the view `host.cells().world(host.grid(), w)` for each world `w`.
After the last call, use `host.enable_flow()` if you need fluids.
For CUDA, construct `sim::DeviceWorlds device(host, stream)` after all host edits.
The constructor copies the state to the GPU.

### Presets and options

`sim::world_presets()` lists the names for `sim::WorldOptions::preset`.
The [generation tests](../../tests/worlds/generation_test.cpp) run every preset on a `32 × 16 × 32` grid.

| Preset | Layout and options |
| :--- | :--- |
| `ecosystem`, `arid`, `forest`, `highlands`, `wetland` | Single biome. The default is `ecosystem`. |
| `groves` | Small rock formations and groups of plants around shallow pools |
| `valleys` | Longer rock ridges with routes around their ends and larger pools |
| `washes` | The same ridges and pools as `valleys`, with sand and patches of soil over rock |
| `patchwork` | Set `region_side` to at least 8 cells, default 16. Sim uses all biomes when `region_biomes` is empty. |
| `flat_forage`, `flat_distractors` | Flat terrain with food |
| `wind_plain` | Level soil over rock with loose wood and food |
| `blank`, `empty` | Both start with air inside bedrock. `empty` adds a soil floor. |
| `water_cycle`, `fire_cycle`, `plant_cycle`, `support_collapse`, `powder_flow` | Physics scenes |
| `stage2` | `agents` sets the spawn count. With `per_cue = 10`, Sim places 10 fruit and 10 seeds. |
| `stage3`, `comm`, `building`, `step_up` | Square rooms. Set `side` to 0 through 3 to fix the orientation. |
| `reachable`, `depth`, `adaptation` | Scripted tasks with starting positions |

For `comm`, `food_side` chooses the west chamber with 0 or the east chamber with 1 before rotation.
For `building`, `n_bricks` sets the brick count. For `step_up`, it sets a maximum.
Sim leaves the starting position free and places up to one brick per available column on the near floor.
Set `breach_width` to 1 or 2 for `building`, or `ledge_height` to 2 or 3 for `step_up`.

Only presets in `sim::environment_names()` support `extra_food_density`.
This option sets the target number of extra food items per interior column. The default is zero.
The optional `edible` table marks existing food by material ID.

### Wind plain

The [plain](../../src/worlds/generation/biomes.cpp) starts with no roof or wall.
Crops and wood occupy at most one layer on the soil. Extra food also goes on the soil.
The seed chooses a set of alternate rows and columns for the wood.
The empty lanes on each side let wind flow around a block from all four directions.
Agents can move the wood or dig through the soil.

### Water under a plain

Set `WorldOptions::subsoil_saturation` to a value from 0 to 1 to put clay under a plain.
The value is a fraction of the clay's water capacity. Zero puts dry clay in the ground.
If you omit this option, the original ground stays in place.
Use `wind_plain`, `flat_forage`, or `flat_distractors` with a height of at least six cells.

Clay fills the bottom interior layer unless you set `subsoil_width` to a positive number of cells.
The width must fit inside both horizontal axes. The seed sets the direction and location of the strip.

Use the same seed and width to compare dry clay and wet clay with the same crops and surface.
Water can move through the soil after generation. The clay has a finite supply.
See the [surface and water checks](../../tests/worlds/habitat_test.cpp).

### Groves, valleys, and washes

On a `32 × 16 × 32` grid, each [habitat](../../tests/worlds/habitat_test.cpp) starts with 32 plants, 8 seeds, and 5 fruit.
These counts exclude extra food. The world seed sets the rock formations, pools, and ages of the initial plants and food.
Plants near the same pool tend to have similar ages. A strip of dry ground follows the outer shell.

Use the same grid and seed for `valleys` and `washes` to keep the ridges and water in the same locations.
In `washes`, sand dries faster than soil. Moist sand can support fruit production, but seeds need moist soil to sprout.
The width of the soil along a pool ranges from zero to three cells.
Where a pool has no soil, plants tend to start four steps inland.
Those sites have the same starting priority as sites one step from a pool with soil.

Water moistens nearby soil. The [life pass](#fruit-and-seeds) controls growth and decay after generation.
Agents can change the future food supply by eating plants or taking fruit before it leaves a seed.
These three presets leave the starting positions to the caller. The default biomes for `patchwork` stay the same.

### Custom terrain and starting positions

Sim runs the optional [callback](../../README.md#generate-terrain) after the preset and any extra food placement.
Use `WorldCanvas::set` for one interior cell or `load_materials` for a complete grid with a bedrock shell.
Both calls set the initial temperatures for the materials.

`WorldLayout::spawn` holds interior `[x,y,z]` positions.
`WorldLayout::fields` holds named integers, integer lists, position lists, or byte masks in `[X,Z]` order.

For terrain without positions, call `safe_spawn_spots` on the final materials.
Use `choose_spawns` to spread agents across the list or start them in a group.

Use `sample_spawns(spots, count, seed)` for a uniform draw without replacement.
It sorts positions by `x`, then `z`, then `y`, skips duplicates, and returns the selected positions in random agent order.
If only the height of a start changes, the same seed chooses the same ground columns.
The seed controls a separate random stream. Supply at least `count` distinct positions and a positive `count`.

To keep the cells during an [agent reset](agent-interface.md#reset), use `ResetMode::UseCells`.
Pass the positions separately in `Reset::spawn` in `[worlds,agents,3]` order.

## Owned state

1. Construct `sim::Worlds`. The key for world `w` starts at `{0, first_seed + w}` and its clock starts at zero.
2. Set the initial cell values. To use fluids, call `enable_flow()` after the edits and before the upload.
3. Read and write one world with `cells().world(grid, w)`. Use `grid.index(x, y, z)` to address a cell.
4. Call `advance()` for one tick or `advance(sim::pass_rates_for_ticks(n))` for one agent step of `n` ticks.
   The library updates the tick for each world. Each world keeps its own key.
5. Read the updated fields and apply the next agent actions. Get new views after moving a world or enabling flow.

For GPU agents, `device.batch()` returns device pointers. Order work on the same stream as `device.advance()`.
See [CUDA memory and safety](cuda-memory-and-safety.md) for lifetime rules.

## Caller buffers

Use [run_ticks](../../src/simulation/simulation.h) on the CPU or
[run_ticks_cuda](../../src/simulation/simulation.cuh) on the GPU.
The `sim::Batch` view carries the grid, cell pointers, catalog, keys, and start ticks.
Each array stores all worlds in order. Each world has one key and one start tick.
Supply a separate rate clock only when pass timing differs from the random draw clock.

Use `sim::default_catalog()` for the host tables or supply your own [catalog buffers](../../src/catalog/tables.inc).
Keep all buffers on the selected device. Use one distinct buffer per field.
Allocate `sim::workspace_bytes(grid, kinds, fluid)` bytes with at least four-byte alignment.
Reuse that workspace after completion. Concurrent calls need independent storage.

The borrowed calls change the cell fields in place. The caller advances its own clocks.
Keep each key stable and add the number of completed ticks to each start tick.
A direct pass uses its supplied key and phase. A scheduled pass derives its key from the tick and pass position.

## Fruit and seeds

In the [default catalog](../../src/catalog/catalog.inc), plants produce fruit and turn into rot at their age limit.
Fruit stays in its cell until age 80 unless another action or pass changes it.
At age 80 it becomes one seed in that cell. Fruit never emits seeds into nearby cells.

The [life pass](../../src/biology/ecology.h) updates age before it checks growth.
The new seed starts at age zero and can sprout during that pass if conditions allow.
An [agent that eats the fruit](agent-interface.md#step) before the pass leaves no seed.
For an older [replay](determinism-and-parity.md#replay-inputs), keep the original catalog.

## Seasonal daylight

Set `Schedule::season_ticks` to the number of physics ticks in a year.
Use `Environment::season_ticks` for [agent steps](agent-interface.md#step).
Zero keeps the usual constant daylight. Sim rejects negative values.
For example, use 960 for a year of 960 steps at one tick per step.
Use a period longer than the interval between growth passes so each region sees different seasons.

With a positive period, a band of low daylight moves in the direction of increasing `x`.
It crosses the full width once a year. The world tick sets the season independently of the pass rates.
The `Light` and `Life` passes apply local daylight at the top of each column before material blocks the light.
Generation and reset keep their usual initial fields.

The [daylight calculation](../../src/biology/season.h) divides the year into 512 parts.
Read the world tick as an unsigned 32-bit integer `t` and use integer division.

1. Calculate the time as `512 * (t % season_ticks) / season_ticks` and the position as `512 * x / nx`.
2. Let `d` be the shorter distance between them on the 512-part circle.
3. The fraction of full daylight is `min(1, 0.25 + d / 256.0)`.

In the default catalog, seeds and plants need at least half light to grow.
With less than half daylight, they also stop aging until the daylight returns.
Shade from other materials can block growth throughout the year. Shade alone never stops aging.
Fruit still decays to seed at age 80. Seasons add no materials and do not replace lost plants.

For custom catalogs, a material with an age limit needs at least one active emission rule to pause aging.
Daylight must be less than full and less than the light requirement of every active rule for that material.
A rule is active if it has a product and a positive chance.
The [season tests](../../tests/biology/seasons.h) check the light threshold, age changes and return of growth.

## Movement

Use `Batch::reserved` to hold parcels in place during `Move`, `Powder`, `Diffuse`, and `Flow`.
Supply one byte per site in `[worlds,X,Y,Z]` order. A nonzero byte reserves the site.
Sim reads the mask without changing it. A null pointer leaves all sites available to the movement rules.

An active `Flow` pass clears velocity and displacement on faces that touch a reserved interior site.
The pressure solver still uses the fluid at that site. Use a solid material to block pressure.

During block movement, each parcel changes places with at most one other parcel in its block.
A diagonal slide needs a shortest route through cells that share faces.
Solid cells and cells that the caller reserves block the route.
This rule applies to liquids and powders, including a slide that changes all three coordinates.

A liquid can spread across a level surface toward a drop within eight horizontal steps.
The search uses lighter cells and cannot cross a solid wall.
A liquid at rest with no nearby drop stays in place.
Use the separate fluid solver for pressure and flow through filled passages.

## Numerical checks

Use [same-device replays](determinism-and-parity.md) when checking thresholds.
The default [CPU rounding](determinism-and-parity.md#cpu-rounding) matches CUDA for `Chemistry::multiply_add`.
Fused CPU replay can change the material during charge diffusion.

The pressure solver uses the same arithmetic for each world, regardless of batch size.
A single iteration uses the same correction as the first iteration of a longer solve.
The [fluid tests](../../tests/fluids/flow_test.cpp) check both calls with zero initial correction.
