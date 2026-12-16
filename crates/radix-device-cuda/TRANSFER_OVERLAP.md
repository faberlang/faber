# CUDA transfer-stream before/after fixture

`src/transfer_overlap_test.rs::transfer_stream_busy_idle_before_after` is an
opt-in physical-device measurement for comparing single-stream and
nonblocking transfer-stream copies on a CUDA GPU.

## Comparison

The same executable runs two modes on the same GPU:

- **before**: pinned uploads and downloads use the null compute stream;
- **after**: pinned uploads and downloads use the nonblocking transfer stream.

A private `cfg(test)` control changes only the copy stream. Both modes retain
identical kernels, pinned staging, dependency events, and runtime timing. This
is a controlled single-stream baseline, **not** a measurement of a historical
compiler build. Production builds have no switch or environment override.

The fixture has two 8 MiB device buffers. Sixteen ticks each upload a distinct
input, launch 64 rounds of wrapping integer arithmetic, and enqueue the prior
tick's download while the current tick computes on the other buffer. Reusing a
buffer queues its next upload after its previous download on the copy stream.
All readbacks complete after one final context sync. Every downloaded word
must match the integer oracle, including across reuse of both buffers.

There are three sample pairs with alternating execution order. Each sample
uses a fresh session and one complete unreported warm-up batch. Input creation,
JIT, initial allocation/clear, warm-up, and output validation are outside the
reported host window. Pinned upload staging is reused after warm-up; per-read
pinned allocations still occur, exactly as in the runtime being measured.
Expect roughly 400 MiB of host input/staging memory per session.

## Run on a CUDA GPU host

From a clean checkout of the committed source, on a discrete CUDA GPU with
Rust, Python 3 and GNU `timeout` installed:

```sh
scripta/cuda-transfer-overlap target/cuda-transfer-overlap
```

This builds only the CUDA library test target in release mode and runs exactly
the ignored fixture, single-threaded. Compile plus execution is bounded to ten
minutes. No toolkit, LLVM, Faber build, or corpus run is needed. CUDA discovery
must report exactly one usable, discrete GPU; a missing driver or partial event
timing fails rather than yielding zero-filled measurements.

The command prints a before/after median table and writes `measurement.json`
with the source commit, GPU UUID/model/driver, toolchain, workload constants,
all raw samples, independent per-metric medians, and correctness results. It
also retains `measurement.log` and `gpus.csv`.

## Publication checklist

A published measurement records:

- The runner's `measurement.json`, including the measured source commit, GPU
  identity, all three before/after sample pairs, correctness results, and
  GPU busy, idle, GPU-window, and host-window medians. Report the observed
  numbers even if transfer-stream timing is slower.
- A short report linking those artifacts and reproducing the before/after
  median table with units. Preserve the raw log outside the tracked tree;
  the measurement JSON records its SHA-256.

A failed run must remain a failure, not a timing table.

## Meaning of the counters

The GPU values come directly from `RuntimeStats.gpu_steps`:

- **busy**: sum of all kernel start/end CUDA event durations;
- **window**: first kernel start through last kernel completion;
- **idle**: window minus busy, only with every launch timed;
- **host window**: submission through final context sync, including all copies.

Idle here means **compute-stream idle**, not that the entire GPU (including
copy engines) was idle. The GPU window excludes the first upload and final
copy tail; the host window includes them. Copies running beside a kernel can
change its duration through memory contention. Ratios and timing differences
are observations, not pass/fail speed thresholds or proof of copy-engine
utilization. Use a device timeline if direct engine-overlap attribution is
required.

## Submission-order regression (no GPU required)

`src/system_submission_test.rs` injects a recording CUDA Driver API table into
`SystemCudaDriver` and calls the production `write_async`, `launch`, and
`read_async` methods. Only the bound context, module signature, and device
allocations are seeded. Pinned staging is backed by owned host allocations;
all submission/event/wait calls are captured at the FFI boundary.

The non-ignored regression checks the complete submission trace: an upload
records its completion on the transfer stream, compute waits for that exact
event before launching with the uploaded pointer, and the download waits for
the producer's compute-completion event before submitting its copy. An unrelated
upload must not introduce a compute wait. Both successful timing capture and
the non-timing completion-event fallback are covered. Two further regressions
require a failed upload/producer wait to prevent the dependent kernel/copy
submission. Removing or moving either production wait, recording completion
before the operation, or using the wrong stream/event breaks these assertions.

This is a deterministic submission-order proof using CUDA's FIFO and event
contracts, not a physical execution or copy-engine-overlap measurement.

Run this CPU-only suite locally without a GPU:

```sh
cargo test --locked -p radix-device-cuda --lib system::submission_tests::
```

The narrow CPU-only proofs for the measurement control and accounting are:

```sh
cargo test --locked -p radix-device-cuda --lib system::transfer_overlap_tests::
```

The ignored hardware fixture is not included in either command.
