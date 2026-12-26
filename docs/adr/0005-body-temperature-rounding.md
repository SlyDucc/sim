---
type: ADR
title: "0005: body temperature and damage"
description: "Use the same rounding order on the CPU and GPU for body temperature and damage."
status: accepted
tags:
  - physics
  - determinism
generated:
  by: human+agent
  at: "2026-12-26T23:45:00Z"
stale_after: "2027-06-26"
---

# ADR 0005: body temperature and damage

- **Status:** Accepted
- **Date:** 2026-12-26

## Context

An agent at 17°C enters a cell at −63°C. The new body temperature on CUDA is exactly 5°C.
One CPU mode used a fused multiply and add. The result was 4.9999995°C.

Only the agent at 5°C could heal. A similar difference in damage can change which agents survive.

## Decision

Round each product to `float32` before addition in the [body update](../../src/agents/effects.h).
Apply this rule to both temperature terms and to the damage from heat or cold.
Keep this order for both values of `Chemistry::contract`.
The [build](../../src/CMakeLists.txt) disables automatic fusion with `-ffp-contract=off` and `--fmad=false`.

## Alternatives considered

A tolerance around the comfort limit would also change which temperatures qualify for healing.
A change to all multiply and add operations would affect other rules, including charge and fluid flow.

## Consequences

### Positive

The [body tests](../../tests/agents/effects_test.cpp) check healing and survival with both CPU settings.

### Negative and risks

Older CPU replays can change after the first difference in temperature or damage.
Keep the original build and its arithmetic settings to reproduce an earlier run.
