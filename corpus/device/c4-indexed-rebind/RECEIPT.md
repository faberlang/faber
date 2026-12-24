# Indexed tensor reuse on Metal

The first A and B requests populated two source buffers and one shared output.
Four more requests in A, B, A, B order added **no buffer allocations or
uploads**. Checking every result on the host cost one blocking wait per
request. Checking only the last result reduced the six waits to one.

## Reproduce with the CLI

From the repository root, use a Metal-enabled Faber installation. Each
invocation retains two four-cell `f32` tensors in a list and uses a runtime
index to select the input for the same size-generic doubling kernel. The default run
checks 24 cells against two independent literal vectors. These small integers and
their doubles are exactly representable. The stdout oracle checks the order
independently of the index used for the assertions.

```sh
p=corpus/device/c4-indexed-rebind
mkdir -p target/issue-1801
faber check --lower "$p" --device metal
faber corpus corpus/device --case c4-indexed-rebind --target clif-jit --device cpu
faber corpus corpus/device --case c4-indexed-rebind --target clif-jit --device metal
for n in 0 1 2 3 4 5 6; do
  faber run "$p" --device metal --deterministic \
    --stats-file "target/issue-1801/$n.json" -- "$n"
done
faber run "$p" --device metal --deterministic \
  --stats-file target/issue-1801/final.json -- 6 final
```

Faber 1.42.0 (`99042d208216`), CLIF JIT, one physical Metal partition.
Both corpus runs passed one case with no refusals. Each prefix ran in a fresh
process. The six-request run alone includes both first uses and all four warm
calls. Its output was `2.0, 14.0, 2.0, 14.0, 2.0, 14.0` on separate lines.
All six launches used the same `metal4` KIR entry, with zero CPU launches.

| Requests completed | Buffer allocations | Peak bytes | Uploads | Host → device bytes | Device → host bytes | Submits | Blocking waits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0, setup | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1, first A | 2 | 32 | 1 | 16 | 16 | 1 | 1 |
| 2, first B | 3 | 48 | 2 | 32 | 32 | 2 | 2 |
| 3, warm A | 3 | 48 | 2 | 32 | 48 | 3 | 3 |
| 4, warm B | 3 | 48 | 2 | 32 | 64 | 4 | 4 |
| 5, warm A | 3 | 48 | 2 | 32 | 80 | 5 | 5 |
| 6, warm B | 3 | 48 | 2 | 32 | 96 | 6 | 6 |
| 6, final result only | 3 | 48 | 2 | 32 | 16 | 1 | 1 |

Counts are cumulative. Read `device.uploads` and the allocation, byte and
synchronization counters under `device.runtime`. Transfer bytes measure
runtime reads and writes on shared Metal storage. The six-request run recorded
18 logical range downloads totaling 96 bytes. The control read back only the
last four cells in three ranges. Both reported 16 zero-initialized output bytes.
After teardown, the runtime reported zero live buffers and three pooled
buffers totaling 48 bytes. These figures exclude driver and process overhead.

The six-request run reported 3,004,709 ns for host compilation, 703,291 ns
for KIR preparation and 25,792 ns for dispatcher/module setup. These are
single-run observations. The CLI samples Metal compilation during setup,
before lazy KIR module selection. Zero library and pipeline times in the
cold-start report cannot establish that no compilation occurred.

## Within one invocation

A separate trace on Faber 1.43.0, source revision `5325c6433571`, sampled
the dispatcher before each launch and before teardown. All seven snapshots
matched the corresponding prefixes above. The trace also showed the
following details that aggregate CLI counters cannot establish.

- The driver bound source handles `1, 4, 1, 4, 1, 4` and output handle `2`
  throughout. Every binding had offset zero and span 16 bytes. Handle numbers
  are local to this trace. Live buffer bytes rose from zero to 32 to 48 and
  stayed there until teardown.
- Both Metal compilation clocks started at zero. The first A loaded one
  module and spent 34,667,583 ns in library creation and 3,149,834 ns in
  pipeline creation. The module count and both clocks stayed unchanged from
  B through the last call. Timings include driver work and may vary with
  cache state.
- The driver made zero staging allocations and issued zero explicit
  buffer-to-buffer copy commands. Its clear count was also zero because
  fresh Metal buffers already read as zeros. The runtime's
  `device_cleared_bytes` counts the zero-initialization request. Neither
  these probes nor the CLI measure driver-internal copies, physical memory
  traffic or total process memory.
- In the final-only control, the first five launches incurred zero submissions,
  waits and downloads. The last host observation triggered one submit and
  one wait. Only the default run verifies the intermediate results.

After removing the probes and rebuilding, the six-request run produced the
same output, KIR entry and runtime counts.

### Isolating extra traffic with checked integers

A checked integer variant exposed additional readback. To reproduce it
without changing the corpus fixture, use the same working directory as above.

```sh
sed -e 's/f32/i32/g' -e 's/\.0//g' -e 's/← value \* 2$/← (value * 2) ↦ i32/' \
  corpus/device/c4-indexed-rebind/src/main.fab > target/issue-1801/checked.fab
faber run target/issue-1801/checked.fab --device metal --deterministic \
  --stats-file target/issue-1801/checked.json -- 6
```

All 24 cells passed. Runtime readback increased to 288 bytes while tensor
downloads remained 96 bytes. The trace showed one additional 32-byte binding
per dispatch and a 1,048,576-byte increase in peak storage on first use.
These match the fault arena in `crates/faber-device-runtime/src/device/fault.rs`
and the six 32-byte KIR records read by `deliver_tracked`. Uploads remained
32 bytes. To see these bindings, repeat the trace below with
`target/issue-1801/checked.fab` as input.

### Repeat the optional trace

The CLI fixture above needs no source edits. To inspect binding identities and
the lazy compiler clocks, build the indicated revision plus this fixture
with these temporary stderr probes. They read existing counters without
requesting a device sync.

In `crates/faber-device-runtime/src/device/session_lifecycle.rs`, insert
the following at entry to both `KernelDispatcher::dispatch` and
`KernelDispatcher::finish` for `SessionKernelDispatcher`. The latter snapshot
captures the last host observation before teardown.

```rust
let r = self.receipt();
let s = &r.runtime;
eprintln!(
    "launches={} allocations={} live_bytes={} h2d={} d2h={} submits={} waits={} compile_ns={:?} {:?}",
    s.gpu_launch_count, s.buffer_alloc_count, s.allocated_bytes,
    s.host_to_device_bytes, s.device_to_host_bytes, s.command_submit_count,
    s.blocking_wait_count, self.module_compile_timing(), r.transfers
);
```

In `crates/radix-device-metal/src/lib.rs`, insert this before
`self.windows.record_launch_encoded()` in `encode_prepared_launch`.

```rust
eprintln!(
    "loads={} staging={} clears={} bindings={:?}",
    self.counters.module_loads, self.counters.staging_allocations,
    self.counters.clears,
    args.iter().filter(|a| matches!(a, DriverArg::Buffer(_))).collect::<Vec<_>>()
);
```

In that same file, log `eprintln!("staging blit bytes={}", bytes.len());`
immediately before `blit.copy_from_buffer`, and log
`eprintln!("compiler at line {}", line!());` before each
`let options = metal::CompileOptions::new()` to distinguish the zero-fill
helper from the application module.

```sh
mkdir -p target/issue-1801
python3.13 scripta/generate-native --stage0 "$(command -v faber)" radix-target
FABER_VERIFY_ONLY=1 CARGO_PROFILE_DEV_DEBUG=0 cargo build --locked -j 3 \
  -p faber-bundle --bin faber-all --no-default-features --features emit-metal
target/debug/faber-all run corpus/device/c4-indexed-rebind --device metal \
  --deterministic --stats-file target/issue-1801/traced.json -- 6
```
