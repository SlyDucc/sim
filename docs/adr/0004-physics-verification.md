---
type: ADR
title: "0004: physics verification"
description: "Separates mathematical guarantees from checks on native code and device execution."
status: accepted
tags:
  - architecture
  - verification
generated:
  by: human+agent
  at: "2026-12-26T15:02:00-05:00"
stale_after: "2027-06-26"
---

# ADR 0004: physics verification

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

A faster kernel can change which parcels move. Agreement between two builds can also hide a shared error.
The [native implementation](0003-native-material-physics.md) uses the same rules on the CPU and GPU.

## Decision

Use Lean 4 for mathematical properties that hold across implementations.
Check the assumptions in the shared C++ headers with ESBMC. Keep Z3 for arithmetic relations.
Keep these tools outside the simulator and its installed libraries.

Run the [formal checks](../reference/physics-verification.md) before timing a change and again on the candidate.
Use [replays](../reference/determinism-and-parity.md) and [device checks](../reference/cuda-memory-and-safety.md)
to test the compiled code.
Give each approximation an error bound and check whether it changes discrete decisions.

## Alternatives considered

A second simulator in Lean would duplicate the native rules.
Checking only finite examples would leave arbitrary sequences of closed moves outside the claim.

## Consequences

### Positive

A change to a shared header can fail a source check even when the mathematical proof still holds.
Applications can use the native library without any verification tools.

### Negative and risks

The connection between the mathematical model and the native checks needs review when a rule changes.
A source check covers its input domain and loop bounds. GPU scheduling remains a separate concern.
