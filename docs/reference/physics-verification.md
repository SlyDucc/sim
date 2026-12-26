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
  at: "2026-12-26T15:12:00-05:00"
stale_after: "2027-06-26"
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
3. An accepted pair names each endpoint as the source for the other.
   The smaller cell index performs the exchange once. A site without a partner keeps its parcel.
4. A directed fluid cycle with two or more sites has one owner, the smallest cell index in that cycle.
   A path into the cycle cannot take one of its parcels.

These rules preserve the collection of complete parcels through any sequence of closed passes.
Reactions, growth, eating, heat transfer, and boundary changes can change parcel fields.
The conservation claim excludes those operations.

## World independence and replay

Keep each world's configuration, inputs, clocks, and random keys together.
Selecting, duplicating, or reordering independent worlds must give each one its original result.
On the same device and build, exact changes must preserve every output bit for each replay frame.
Use the [replay criteria](determinism-and-parity.md) for comparisons across devices.

## Order of checks

1. Specify the invariant, valid inputs, and operations that can change the quantity.
2. Prove the rule and check the assumptions in the shared source. State any input or loop bounds.
3. Record a [baseline](performance-and-benchmarking.md) with fixed inputs and timing boundaries.
4. Measure one exact optimization at a time. Keep the workload and precision fixed.
5. Repeat the proofs, native replays, and [CUDA safety checks](cuda-memory-and-safety.md) on the candidate.
6. For an approximation, specify its error limit and range. Check whether it changes any discrete decision.

[ADR 0004](../adr/0004-physics-verification.md) describes the role of each verification tool.
