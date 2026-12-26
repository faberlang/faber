# CUDA chunked-streaming vs unchunked measurement

`scripta/cuda-stream-chunks` is an opt-in physical-device measurement for
comparing whole-transfer and chunked-stream execution on a CUDA GPU.

## Comparison

The runner executes the same oversized elementwise lane package twice on the
same GPU with the same `faber` binary (`--device cuda --partitions 1`):

- **unchunked**: runs with `--stream-chunk-bytes` set to at least the tensor
  backing size (forcing `StreamDecision::Off` in
  `crates/faber-device-runtime/src/device/stream_dispatch.rs`). This routes through the
  whole-transfer path rather than a streamed single chunk, because a streamed
  single-chunk call has no chunk boundary and would trivially report `Some(0)`
  idle.
- **chunked**: runs with `--stream-chunk-bytes` smaller than the tensor backing
  size (default `1048576` bytes = 1 MiB), routing an eligible single-partition
  `Lanes` call through `radix_device_core::stream::stream_lanes` over its
  three-slot upload/compute/download ring.

The comparison records:

- **chunked leg**: `device.stream.inter_chunk_idle_ns` (plus
  `device.stream.chunk_bytes`, `device.stream.launches`, `device.stream.chunks`,
  `device.stream.h2d_bytes`, `device.stream.d2h_bytes`, and
  `device.runtime.gpu_steps` totals).
- **unchunked leg**: `device.runtime.gpu_steps` idle (`sum(step.idle_ns)`), with
  `device.stream.launches == 0`.

By default the runner generates a self-contained elementwise lane fixture inside
`<artifact-directory>/fixture/` (`2,097,285` `u32` elements — 8 MiB plus a
532-byte odd tail — running 32 wrapping-arithmetic rounds per lane, emitting a
full-tensor rolling checksum and boundary samples). Pass `--fixture <path>` to
measure another package such as `corpus/product/stream-lanes`.

Both legs must produce byte-identical program stdout (after stripping `faber`'s
`device: ` receipt header lines, whose launch and peak-allocation counts
legitimately differ between whole and chunked runs). The runner fails closed
without writing a passing receipt if outputs diverge, if the unchunked leg
streams, if the chunked leg falls back (`device.stream.launches == 0` or
`device.stream.chunks <= 1`, reporting any `device.stream.fallbacks` such as
`lane_range_absent`), or if CUDA event timing is missing.

## Run on a CUDA GPU host

From a clean checkout of the committed source, on a discrete CUDA GPU with the
NVIDIA driver (`nvidia-smi`), `clang` with NVPTX support, Python 3, and a built
release `faber` binary (`cargo build --locked --release -p faber`):

```sh
scripta/cuda-stream-chunks target/cuda-stream-chunks
```

Pass `--faber <path>` (or set `FABER`) to select a specific `faber` executable,
or `--chunk-bytes`, `--unchunked-bytes`, `--elements`, `--rounds`, and
`--fixture` to adjust the run.

On any host without a usable CUDA GPU, `scripta/cuda-stream-chunks` probes
availability first and fails closed with `E_DEVICE_UNAVAILABLE` and exit status
`2` before creating artifacts or invoking `faber`.

On a passing CUDA run the command prints a markdown comparison table and writes
`measurement.json` alongside `measurement.log`, `gpus.csv`, `source-commit.txt`,
`rustc.txt`, `unchunked.stats.json`, `chunked.stats.json`, `unchunked.stdout`,
and `chunked.stdout`. Preserve the raw logs outside the tracked tree;
`measurement.json` records the log SHA-256 and output SHA-256.

## Publication checklist

A published measurement records:

- The runner's `measurement.json`, including the measured source commit, GPU
  identity (`gpus.csv`), byte-identical output digest, `device.stream` fields,
  and `device.runtime.gpu_steps` totals for both legs. Report the observed
  numbers even if chunked idle is higher than or equal to unchunked idle.
- The populated comparison table linking those artifacts with units.

A failed or fallback run must remain a failure, never a timing table.

## Meaning of the counters

Counters come from `faber run --stats-file` (`crates/faber/src/commands/run_stats.rs`):

- **`device.stream.chunk_bytes`**: effective per-chunk byte limit for the widest
  streamed binding (omitted when zero).
- **`device.stream.launches`**: streamed logical calls routed through
  `stream_lanes`.
- **`device.stream.chunks`**: total chunks executed across streamed calls.
- **`device.stream.h2d_bytes` / `device.stream.d2h_bytes`**: cumulative bytes
  uploaded and downloaded across streamed chunks.
- **`device.stream.inter_chunk_idle_ns`**: GPU compute-stream idle accumulated
  across a streamed call while `CudaRuntime`'s idle bracket is open
  (`begin_stream_idle` / `end_stream_idle`). Because each chunk's readback
  retires the CUDA queue into separate `gpu_steps` batches, the bracket sums
  in-batch idle (`wall_ns - gpu_busy_ns`) plus each cross-step gap between a
  batch's last launch end event and the next batch's first launch start event.
  Present (`Some`) only when every chunk launch was timed by CUDA events;
  absent (`None`) if any chunk launch lacked timing.
- **`device.stream.fallbacks`**: structured reasons (`entry`, `reason`, `calls`)
  when streaming was configured but a call remained on the ordinary path.
- **`device.runtime.gpu_steps[]`**: per-retired-batch `launches`,
  `timed_launches`, `gpu_busy_ns`, `wall_ns`, and `idle_ns`.

Idle here means **compute-stream idle**, not that copy engines were idle.
Timing ratios and deltas are observations, not pass/fail thresholds.

## Correctness verification (no GPU required)

The runner's own fail-closed probe, byte-identity check, and stats validation
fixtures run anywhere with Python 3 and no Cargo build:

```sh
scripta/cuda-stream-chunks --self-test
```

Targeted non-GPU unit, proof, and recording-driver tests in the tree cover the
streaming state machine, CUDA event ordering, idle bracket accounting, and CPU
dispatch:

```sh
cargo test --locked -p radix-device-core --lib stream
cargo test --locked -p radix-device-cuda --lib stream_bracket
cargo test --locked -p radix-device-cuda --lib stream_idle
cargo test --locked -p radix-device-cuda --lib system::submission_tests::
cargo test --locked -p faber --lib stream_dispatch
cargo test --locked -p faber --bin faber-bare stream_metadata_untimed_and_legacy_defaults
cargo test --locked -p faber --bin faber-bare device_stats_artifact_round_trips_counters_phases_and_entries
cargo test --locked -p faber --lib cpu_lane_stream_request_falls_back_and_preserves_output
```

The run-stats tests live in the binary target; the `--lib run_stats` filter
selects no tests. The CPU regression verifies ordinary KIR fallback and
preserved output; CPU streaming is not expected for this lane form. None of
these tests substitute for physical CUDA device evidence.
