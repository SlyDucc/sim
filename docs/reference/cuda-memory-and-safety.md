---
type: Reference
title: "CUDA memory and safety"
description: "Describes CUDA buffer ownership, stream lifetimes, and checks for GPU errors."
status: active
tags:
  - cuda
  - memory
  - reference
generated:
  by: human+agent
  at: "2026-12-26T01:34:37-05:00"
stale_after: "2027-06-26"
---

# CUDA memory and safety

The host owns each allocation. A kernel borrows the address and the number of elements for the duration of its work.

## Ownership and lifetime

Use [resource acquisition is initialization][raii] (RAII) for allocations, streams, and events that the code creates.
A move transfers ownership. A borrowed stream or buffer stays with its caller.
A destructor must not throw. Check cleanup errors explicitly when the caller needs to report a failure.

| Resource | Owner | Safe point for reuse or release |
| :--- | :--- | :--- |
| World state | World batch | After the last reader or writer finishes |
| Scratch buffer | Pass or batch | After prior work on every relevant stream finishes |
| Host transfer buffer | Caller | After the transfer completes |
| Stream or event | Code that creates it | After the final operation that needs the handle |

Allocate persistent storage once per batch. Reuse scratch space across ticks.
Keep world state on the GPU and copy only the fields the host needs.
Group adjacent field values when neighboring threads read the same field.

Check dimension products and byte counts for overflow before allocation.
Use distinct names for element counts and byte counts. Define what an empty batch does before launching a kernel.

## Streams and errors

Pass the work stream to the launch function. Within a stream, enqueue dependent operations in order.
Across streams, record an event after the producer and wait on it in the consumer.
Include every consumer before freeing a shared buffer.

Check CUDA calls for allocation, copies, events, synchronization, and release.
Check `cudaGetLastError()` after each launch. A successful launch can still fail during execution.
Check the result when the consumer waits for completion.
Report the operation, error text, pass, and tick. Avoid a device-wide wait per kernel.

The host world uses pageable memory. [CUDA can block the host][copies] during a transfer.
Use pinned host memory when a measured workload needs transfer overlap.

## GPU checks

Each [Compute Sanitizer tool][tools] runs the [physics replay](../../tests/worlds/worlds_test.cu)
and the [agent environment](../../tests/agents/environment_test.cu).
The replay covers fluid state, partial blocks, tall columns, and planes that need multiple tiles.
Run it from the project root after [CUDA setup](../../README.md#cuda).

```bash
scripts/build_cuda.sh --fresh -DSIM_CUDA_SANITIZERS=ON
```

| Tool | Checks |
| :--- | :--- |
| `memcheck` | Invalid or misaligned accesses and allocation leaks |
| `racecheck` | Shared memory hazards |
| `initcheck` | Reads of uninitialized device memory |
| `synccheck` | Misuse of synchronization primitives |

CTest runs each tool separately. The option `--error-exitcode 1` makes a reported error fail the test.
Use `ctest --test-dir build/cuda -L sanitizer --no-tests=error --output-on-failure` to repeat only these checks.
The normal CPU build needs no GPU or sanitizer.

A clean `racecheck` result cannot prove that global writes have a deterministic winner.
Include conflicting writes in [replay tests](determinism-and-parity.md#replay-coverage).
Add a small GPU case for each new simulation pass.
Keep sanitizer runs separate from [timing runs](performance-and-benchmarking.md).

[raii]: https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines#Rr-raii
[copies]: https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html
[tools]: https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html
