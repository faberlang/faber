# Resident Metal corpus experiment

Local spike on 033d8978 with the lane-only device bridge hook. These are debug builds. Each process registers the in-process Metal KIR printer, opens a SharedMetalContext and uses SystemMetalDriver::open_shared for each case. The device, command queue and pipeline cache live across cases. Each program has private buffers, an admitted Metal session, a CLIF-JIT host image and its own dispatcher. Repetitions reuse that image and dispatcher with a fresh program arena. The next program gets a new dispatcher. There is no cluster network or CPU device fallback.

## Results

| Input | Runs per program | Workers | Matched with GPU work | Timed GPU launches on matches | Wall |
|---|---:|---:|---:|---:|---:|
| Three starter programs | 1,000 | 1 | 3 | 5,000 | 2.05 s |
| Selected short programs | 5 | 1 | 65 | 850 | 9.34 s |
| Broad selection | 3 | 8 | 214 of 291 | 2,916 | 34.90 s |

The broad selection had 173 behavior and 41 device programs with verified launches. All 214 matched normalized stdout and status on all three runs, increased GPU launch and command submission counts every time, reported zero CPU launches and kept their session open. Live buffer counts matched between first and last runs. This is a narrow check on retention. It does not rule out leaks. The cumulative busy time reported for these programs was about 49.5 ms. It excludes host execution, compilation and gaps between commands.

- 17 other cases matched stdout on their first attempt but submitted zero GPU work. These include empty inputs. They stop at the launch guard, so the GPU total excludes them.
- 59 cases failed during preparation or host JIT. All 59 also returned 65 when run individually by the same-checkout CLIF-JIT CLI with explicit Metal selection.
- cross-entropy-batch-precision printed "wrong" on the first attempt. The same-checkout CLI reproduced this on Metal and printed "ok" on CPU. The source exercises very small and very large f32 values. The failing comparison has not been isolated.
- The first pilot lost per-launch timings late in the run. Adding Objective-C autorelease pools around cases and invocations yielded complete timing coverage on the subsequent runs. The shard sizes also changed.
- The slowest layer-normalization case spent 24.3 s across its three invocations, including an elementwise f64 reference calculation on the host. The device reported about 11 ms busy. Shards ranged from 6.2 to 34.8 s.
- Feeding the same three starter programs to the resident ISA compiler produced three shader-stage-function refusals in LIR lowering and no objects. The Metal result requires the CLIF host bridge.

## Matched comparison

Three trials on 65 preselected short, passing behavior cases with eight workers, one execution each. The same-revision CLI took 3.574, 3.520 and 3.619 s including discovery. Its median internal time after subtracting discovery per trial was 2.720 s. The resident pool took 1.597, 1.446 and 1.453 s using the prepared list, including launch of the eight processes. That is about 1.87× on this subset after removing CLI discovery. It measures the whole harness difference, including reduced reporting and a simpler judge. The comparison does not isolate Metal caching. The selection is biased toward short cases and both paths may benefit from system caches.

## Reproduce

From the lane root with the existing generated radix-target input, GNU awk, split, sed and timeout on macOS arm64, run the following. Only use trusted, small fixtures. The selector accepts zero-argument source files with text stdout and skips many special invocation requirements. The device suite uses the source path directly. This does not implement the complete package or corpus oracle. Output is captured after return, so large writes may block. The timeout is per worker process. A fatal exit requires a fresh process for the remaining cases.

```sh
d=target/spike
mkdir -p "$d/batch"
bash tools/resident-spike/build --no-default-features --bin metal --bin control
printf '%s\n' corpus/behavior/ldexp/kernel-ldexp/main.fab corpus/device/{c2-device-smoke,c2-device-scalar}/src/main.fab > "$d/gpu3"
tools/resident-spike/target/debug/metal 1000 "$d/gpu3"
bash tools/resident-spike/metal-select > "$d/gpuall"
split -n r/8 -d "$d/gpuall" "$d/batch/s"
# The known unsuccessful cases give xargs a nonzero exit.
printf '%s\n' "$d"/batch/s?? | xargs -n1 -P8 bash -c 'bash tools/resident-spike/metal-batch "$1" 3' _
cat "$d"/batch/s??.log > "$d/metal.log"
# Replay the fixed, checked-in cohort rather than selecting by machine timing.
bash tools/resident-spike/metal-compare
tools/resident-spike/target/debug/metal 5 "$d/gpu65"
```

If the lane hook has changed the generation fingerprint, regenerate before the ISA comparison.

```sh
bash tools/resident-spike/build --no-default-features --features bootstrap --bin spike-stage1
./scripta/generate-fab-emitters --faber "$PWD/tools/resident-spike/target/debug/spike-stage1" --out "$PWD/target/generated-emitters" isa
bash tools/resident-spike/build --bin compiler
tools/resident-spike/target/debug/compiler 3 target/spike/gpu3 >target/spike/isagpu.frames
```

## Scheduling comparison

Build the same two binaries for all modes. The coordinator gives each process one case at a time. `static` assigns indices by stride and `queue` gives the next index to whichever process finishes first. The original list determines reporting order. Workers share a Metal context across their own cases, with a fresh dispatcher per case. Each worker opens its context after launch. A dedicated pipe carries verdicts separately from the fixture's captured stdout.

```sh
bash tools/resident-spike/build --no-default-features --bin metal --bin metal_pool
mkdir -p target/spike
bash tools/resident-spike/metal-select >target/spike/all-metal
bin=tools/resident-spike/target/debug/metal_pool
"$bin" static 8 1 target/spike/all-metal 30000 >target/spike/static.tsv 2>target/spike/static.log
"$bin" queue 8 1 target/spike/all-metal 30000 >target/spike/queue.tsv 2>target/spike/queue.log
sort -k4,4nr target/spike/static.tsv | cut -f2 >target/spike/expensive-first
"$bin" queue 8 1 target/spike/expensive-first 30000 >target/spike/priority.tsv 2>target/spike/priority.log
```

Arguments are policy, worker count, repetitions, list and per-request timeout in milliseconds. The TSV columns are verdict, path, worker number, request duration and completion time since pool start (both in microseconds). Request duration includes process launch for the first case on a worker. The log records GPU receipts, individual worker peak RSS in bytes on macOS and total wall time through shutdown. First completion is measured internally. Rows print after all workers finish.

A failed check or worker loss gives a nonzero overall exit. The broad selection includes known failures. Compare sorted verdict/path pairs and per-path launch counts across modes, including all failures. A worker exit or timeout marks its current case EXIT. The next case gets a new worker. The trusted small-output restriction still applies. For a warm scheduling trial, save one timing order, then alternate modes without retraining it.
