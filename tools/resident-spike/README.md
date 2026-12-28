# Resident corpus spike

See [four-target fan-out](FOUR.md) for one frontend analysis followed by parallel ISA, CLIF, C and Go execution.

See [the Metal experiment](METAL.md) for resident kernel execution and ISA coverage.

See [resident compilation](RESIDENT.md) for the distinct-program experiment. The following measurements describe the earlier execution-only spike.

Local experiment at 033d8978 on macOS arm64 with Faber 1.43.0. Run from the repo root.

This is a trusted-input benchmark for arm64 macOS. Build the native bootstrap sources with `./scripta/generate-native radix-target` first. The standalone executor does not require the generated ISA provider. For in-process ISA compilation, follow the generation steps in [METAL.md](METAL.md). Use GNU awk, sed, split, timeout and jq. Run from the repository root. Large runs and intentional negative controls are opt-in.

The build script stages source and pinned Cargo templates under `tools/resident-spike/target/package` for a standalone locked build. Run it again after source edits. This keeps the experiment separate from the compiler workspace and its default build.

```sh
bash tools/resident-spike/build --no-default-features --bin resident-spike
bash tools/resident-spike/prepare
# The full selection intentionally reports the six unavailable objects and exits 1.
bin=tools/resident-spike/target/debug/resident-spike
"$bin" 1 1 target/spike/cases
# Compare just the successfully prepared subset and scale repeated invocations.
bash tools/resident-spike/compare
# Negative control expects status 1, two failures and one killed worker.
"$bin" 1 1 target/spike/returning --inject-failures
```

The arguments are repetitions, maximum workers and a trusted path list. Rebuild the ISA plugin when its sources change. Preparation builds it once with CLIF and runs a separate Faber ISA emit per case in parallel. The small Rust driver links the shared Faber runtime and uses its import table and fresh run arena. It does not compile fixtures through Cranelift. The driver loads the emitted Mach-O objects before forking, patches BR26, PAGE21 and ADD PAGEOFF12, changes pages from RW to RX and flushes the instruction cache. No executable link per fixture. Mappings live until parent exit.

The cluster analogy is prepared artifacts plus a queue of independent launches. The driver uses a flat local pool and Unix sockets, without modifying or invoking the device protocol. One active case per worker keeps process state private across concurrent launches. Workers return status and the coordinator checks stdout, expected status and stderr substrings, accounting for each submission exactly once. A trap can exit a worker. The coordinator reaps it and starts a new one if there is pending work.

## Observations

Of 67 selected behavior fixtures with stdout, 61 emitted and matched expectations. Stock CLIF-JIT passed 66 and refused the bounded-const-list index case. The six blocked before ISA emission involved non-scalar-type, inf-convert, runtime-call-tensor, shader-stage-function (twice) and runtime-call-convert. Inspect target/spike/obj/*.log. No fallback.

One matched 61-case run had 1.238 s stock wall time including 737 ms discovery. The spike used a prepared case list, took 727 ms including parallel re-emission, and spent 6.6 ms loading and 21.9 ms executing. The two discovery paths differ. Stock time after discovery was about 489 ms. A first-run speedup has not been demonstrated.

| Workers | Execution time for 52 returning images × 1,261 |
| --- | --- |
| 1 | 1,240 ms |
| 4 | 444 ms |
| 8 | 283 ms |
| 16 | 256 ms |
| 32 | 270 ms |
| 64 | 287 ms |

All 65,572 invocations passed in each configuration. A mixed 61 × 20 run with eight workers took 139 ms and matched all results despite 180 worker exits. With one worker an injected hang hit the two-second deadline, the next case caught a deliberately wrong golden and all 50 remaining cases passed.

## Limits

Trusted small local fixtures only. No sandbox, general Mach-O validation, device programs, arbitrary I/O, CLI semantics or full corpus judging. Output is drained after completion, so large writes can block until the deadline. No guarantee that process-global state is clean for arbitrary programs. Parent must remain single threaded before fork.

## BFAB encoder comparison

Run `bash tools/resident-spike/compare-bfab <baseline-ref> <save-directory>` from the checkout root against trusted, paired canonical HIR files. Each entry directory must contain a compact text file named `compact` and its corresponding indexed BFAB v1 file named `bfab`. The tool stages both versions of the encoder with the same S-expression reader and release digest library in an ignored directory.

Each pass alternates which encoder runs first on a single parsed tree. The second pass reverses the order for each entry. Timings cover only the binary encoding calls, including string-table construction, framing and checksums. Every call must reproduce the original bytes. The result excludes file reads, text parsing, equality assertions, HIR construction and program execution. Use a baseline revision with the same codec API and canonical schema.
