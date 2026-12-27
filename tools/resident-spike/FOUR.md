# One analysis for four host targets
For a fresh-process comparison of the same graph in memory, compact HIR and BFAB, see [snapshot replay](SNAPSHOTS.md).

Use a macOS arm64 checkout, trusted small console fixtures, GNU awk and split, Go, clang and the same generated prerequisites as [resident ISA compilation](RESIDENT.md). The worker links the two source emitters into the compiler. No installed Faber command is called during the measurement.

```sh
p=tools/resident-spike
bash "$p/four-setup"
bash "$p/build" --features four-way --bin four-way
bash "$p/four-run" target/four/smoke 16 2
FOUR_TIMEOUT_MS=45000 bash "$p/four-run" target/four/sweep 1622 10
```

The setup selects eligible sources once, prepares the C runtime PCH and resolves Go exports. The arguments to four-run are a new output directory, a prefix size from target/four/list and a count of single-threaded resident compiler processes. The comparison cohort is checksum ordered. Each process owns a round-robin shard. It waits for the current case before taking another. Only run lists from this selector. Do not use arbitrary programs or untrusted inputs. This is an experimental execution harness with no sandbox.

## Branches

The parent reads the stdout oracle separately and invokes package analysis once in portable HIR mode. It retains the library cache, evaluates emitter initializers and forks C and Go from the same analyzed graph. Each uses the emitter preflight and builds its own sealed HIR artifact with the appropriate host float setting. C uses clang with the runtime PCH. Go uses compile and link with a prepared import map.

The parent qualifies the graph for native execution and lowers one validated MIR. ISA and CLIF fork from that result. ISA uses sealed LIR and the trusted Mach-O loader. CLIF uses the JIT, with a host tensor bridge or CPU kernel session when needed. The children prepare independently and wait for the supervisor before entering generated code. No failed target triggers a second frontend pass. A failure in shared native preparation leaves the external children running. FOUR_NATIVE=1 selects native-first analysis as a separate control for the entire list. It can change target eligibility and semantics and is never a fallback.

Each branch has a private temporary directory, output files and process group. Compiler workers stay single threaded and check the thread count before forking. Only the children enter generated runtime code. The default whole-branch deadline is 15 seconds. Increase it for contended debug builds, keeping the memory watchdog active. The supervisor samples each direct child's RSS and kills its process group above 512 MiB. This is a sampled threshold with possible overshoot. It excludes compiler subprocesses spawned by a child. Runtime files have a 4 MiB size limit. Filesystem access outside the temporary directory remains possible.

## Results

The ordered matrix.tsv records the case ID, path, frontend and library module counts, branch count, four independent verdicts and timings in microseconds. Preparation ends after dispatch and can overlap target work. Wall time ends after judging. A pass requires a zero exit and matching normalized stdout. C-specific diagnostic pins are independent of this shared oracle. A target can decline before execution. The phase name reports where a branch stopped. Unavailable means it never launched. Inspect the case's prepare.err, target error streams and phase files for the reason.

The runner checks one row per input. four-report additionally requires exactly one local source module analysis per case and a zero local analysis count in every launched backend. Interruptions before a branch can record its count fail verification. This checks the compiler's analysis counter on this single-file path. It does not count lexer calls or all library work. An experiment can have a complete measurement with failing program verdicts.

## Portable qualification probe

Run `bash tools/resident-spike/four-qualification target/four/qualification` after setup and build. It checks five programs, including byte and tensor slices, sort direction, a generic reduction and a four-target control. The semantic unit tests are available with `cargo test --locked -p radix-semantic --lib view_qualification`.

The default probe enables a fresh view requirement collector only for the selected entry during portable analysis. It retains the original view kind and span after the common receiver and shape checks. C and Go qualify independently before invoking their emitters. A rejection there is reported as `qualify`. The native pair uses the common MirClif view rules and then performs its own backend lowering. Passing the view check alone does not establish ISA support.

Native qualification uses the analyzed entry's resolved reader, falling back to the package reader. This matters for generic policies written with localized names. Neither change requires a second source analysis. The collector is transient and never attached to persisted artifacts. This experiment does not generalize that data flow to multi-module programs, cached HIR, or other capability checks. Ordinary callers do not enable the collector.
