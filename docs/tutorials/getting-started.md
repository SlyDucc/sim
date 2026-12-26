---
type: Tutorial
title: "Getting started"
description: "Shows how to set up Sim and run its tests for the first time."
status: draft
tags:
  - tutorial
  - getting-started
generated:
  by: human+agent
  at: "2026-12-26T00:47:52-05:00"
stale_after: "2027-06-25"
---

# Getting started

## Learning goal

Set up a local copy of Sim, build it, and run the tests.

## Prerequisites

- Install the toolchain for each language section in `AGENTS.md`.
- Install `vale` if you plan to edit documentation.

## Steps

1. Open the project root.
2. Run `scripts/build_cpp.sh`. Check that `worlds_test` passes.
3. If you have an NVIDIA GPU, follow [CUDA setup](../../README.md#cuda). Check that `cuda_worlds_test` passes.
4. [Run a world](../../README.md#run-a-world) with the installed library.
5. Run `vale README.md AGENTS.md docs` and confirm zero errors.

## Related documents

- Read [Architecture overview](../explanation/architecture-overview.md) to learn how the parts connect.
