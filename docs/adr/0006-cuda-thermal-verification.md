---
type: ADR
title: "0006: CUDA thermal verification"
description: "Check the arithmetic in both compiled CUDA body updates against one Lean model."
status: accepted
tags:
  - cuda
  - verification
generated:
  by: human+agent
  at: "2026-12-27T00:18:00Z"
stale_after: "2027-06-27"
---

# ADR 0006: CUDA thermal verification

- **Status:** Accepted
- **Date:** 2026-12-27

## Context

The [rounding rule](0005-body-temperature-rounding.md) affects which agents survive.
A proof of the rule alone cannot detect a change in compiler output.
CUDA 12.9 generates two paths through the body update in the same kernel.

## Decision

Extend the [verification checks](0004-physics-verification.md) to the PTX from the CUDA release build.
Translate the two sequences of arithmetic instructions into Lean expressions.
Check each expression against the same [body update](../../proofs/Thermal.lean).
Stop on an unknown instruction in the arithmetic sequence. Keep the proof tools out of the installed library.

## Alternatives considered

A small test kernel could use different instructions from the simulation.
A count of multiply and add instructions would miss an incorrect operand.

## Consequences

### Positive

The check can run on a CI host without a GPU.
Lean checks both paths even if a replay exercises only one of them.

### Negative and risks

The translator assumes the register roles and store order of the selected CUDA build.
A new compiler may need a new review of those assumptions.
The [proof limits](../reference/physics-verification.md#cuda-body-update) still need tests on a device.
