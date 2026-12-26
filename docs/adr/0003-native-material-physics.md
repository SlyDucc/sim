---
type: ADR
title: "0003: native material physics"
description: "Run the same material rules on host or device arrays and keep the agent bindings with the agents."
status: accepted
tags:
  - architecture
  - cuda
  - physics
generated:
  by: human+agent
  at: "2026-12-26T03:14:15-05:00"
stale_after: "2027-06-26"
---

# ADR 0003: native material physics

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

Agents depend on the cell layout, pass order, and random draws for each world.
A GPU application needs to keep the state on the device between steps.
A standalone application also needs a CPU build with no device runtime.

## Decision

1. Share the pass rules between the C++ and CUDA builds.
   Give each cell, pair, block, or column one writer. Read a snapshot when neighbors need the same input.
2. Expose [world state, schedules, and stepping](../reference/material-physics.md).
   Accept caller buffers or let the library own them. Reuse the workspace for all ticks in a call.
3. Use the stream that the caller supplies. Copy results to the host only when the caller requests them.
4. Derive each draw from the world key and its logical index.
   Keep the rate clock separate from the tick that chooses the random key.
5. Supply a default catalog and accept caller tables.
   Keep the language bindings, sensors, and agent replays in [bruh](https://github.com/SlyDucc/bruh).
6. Give every controller the same [state and action interface](../reference/agent-interface.md).
   Sim accepts physical commands and writes only the current frame.
   The application supplies two state buffers. Each agent keeps its own history.

## Alternatives considered

An executable would need a protocol to exchange arrays, keys, and clocks.
Calling every pass separately would need the agent program to schedule each intermediate result.

## Consequences

### Positive

The agent can supply its own arrays to a single call. Native applications can run the same schedule independently.
The host build needs only a C++ compiler and CMake.

### Negative and risks

A change to a field or catalog table affects both projects.
Compare the [native replay](../../tests/worlds/worlds_test.cpp) and the external agent runs before measuring speed.
See [determinism and parity](../reference/determinism-and-parity.md).
