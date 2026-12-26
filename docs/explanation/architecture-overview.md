---
type: Explanation
title: "Architecture overview"
description: "Describes the main parts of Sim and how they connect."
status: active
tags:
  - architecture
generated:
  by: human+agent
  at: "2026-12-26T03:14:15-05:00"
stale_after: "2027-06-26"
---

# Architecture overview

The [material engine](../adr/0003-native-material-physics.md) advances a batch of independent worlds.
Each step consumes physical commands. The only result is the new state of the world and its inhabitants.
A C++ program can own its arrays or supply views of existing storage.

## Build targets

| Target | Entry point | Purpose |
| :--- | :--- | :--- |
| `sim::sim` | [C++ environment](../../src/agents/environment.h) | Reset and step worlds |
| `sim::cuda` | [CUDA environment](../../src/agents/environment.cuh) | Run the same calls on a GPU stream |

The default build creates the CPU library. Set `SIM_ENABLE_CUDA=ON` to add the GPU library.
[Each feature has one directory](../adr/0002-source-layout-and-code-style.md) for its C++ and CUDA files.
Separate build directories keep the host and GPU compiler settings independent.
Both executors call [`advance`](../../src/simulation/advance.h). For example, [`ecology.h`](../../src/biology/ecology.h)
defines the same moisture update for a CPU worker and a GPU thread.

## Data flow

The [agent interface](../reference/agent-interface.md) gives the caller a read-only view of the current frame.
The caller chooses the information available to each agent and writes motion, interaction, and signal commands.
Sim checks those commands and resolves conflicts in the order of a seeded draw.

Sim copies the previous state to a separate output frame.
The actions change that frame before the physics ticks.
After the last tick, Sim updates the bodies. Each body holds its current energy, health, and living status.
The caller swaps the two frames for the next step.

The [scheduler](../../src/simulation/advance.h) prepares the catalog and the pass keys.
Each pass reads a [view of the cell fields](../../src/worlds/state.h).
Material, temperature, charge, burn time, age, and moisture move together.
Light, sound, odor, and work on an unfinished dig belong to the site.

Each tick runs movement, support, reactions, heat, fire, charge, life, signals, and moisture in order.
The schedule can skip passes on some ticks.
When heat, fire, and charge have the same rate, each pass writes the input for the next pass.
When a site changes material, the scheduler clears its dig progress.

A fluid world replaces movement with a pressure solve and parcel transport.
A change to the material layout resets the affected faces and updates the pressure in the affected columns.

## Related documents

- [C++ and CUDA style](../reference/cuda-style-guide.md)
- [Source layout and code style](../adr/0002-source-layout-and-code-style.md)
- [Ownership and stream lifetime](../reference/cuda-memory-and-safety.md)
- [Replay checks](../reference/determinism-and-parity.md)
