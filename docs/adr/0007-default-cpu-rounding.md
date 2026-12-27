---
type: ADR
title: "0007: default CPU rounding"
description: "Use separate rounding for multiplication and addition by default and keep fused CPU replay available."
status: accepted
tags:
  - physics
  - determinism
generated:
  by: human+agent
  at: "2026-12-27T00:38:08Z"
stale_after: "2027-06-27"
---

# ADR 0007: default CPU rounding

- **Status:** Accepted
- **Date:** 2026-12-27

## Context

A metal cell with charge 1 touches water with charge −9. The charge difference is −10.
The `float32` factor `3 * 0.05f` exceeds 0.15.

Rounding its product with −10 to `float32` gives −1.5. Adding 1 gives −0.5, which rounds to the even integer zero.

A fused operation gives a value less than −0.5. The resulting charge of −1 changes the metal to `chargedmetal`.
The old CPU default fused these operations. CUDA rounded them separately.

## Decision

Set [`Chemistry::contract`](../../src/worlds/state.h) to `false` by default.
Round the product and sum separately in `multiply_add`, even if the caller allows compiler fusion.
Keep `true` for explicit fused CPU replay. CUDA always rounds these operations separately.
The [body temperature and damage rules](0005-body-temperature-rounding.md) stay the same in both modes.

## Alternatives considered

Changing only charge diffusion would leave other differences in fluid flow and signal costs.
Removing the fused option would prevent callers from selecting the earlier CPU arithmetic.

## Consequences

### Positive

The [replay tests](../../tests/agents/batch_replay.h) compare CPU and CUDA results with the same defaults.

### Negative and risks

Older CPU runs can produce different materials and agent actions under the new default.
Keep the original build and [replay inputs](../reference/determinism-and-parity.md#replay-inputs) for an exact replay.
