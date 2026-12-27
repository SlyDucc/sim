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
  at: "2026-12-27T00:41:10Z"
stale_after: "2027-06-27"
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
Physics alone can omit dig progress and moisture. The agent interface needs both fields. Only fluid worlds need the five pressure and motion fields.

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
