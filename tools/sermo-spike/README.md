# Sermo stream experiment

This local experiment compiles two Faber programs to native CLIF objects. Each object is linked twice against a scratch copy of the checkout runtime. One build uses the standard thread producer. The other substitutes a thread-local fiber table in `producer.rs`. Both use the original Sermo implementation and Faber-generated yield trampolines. The build does not change the workspace runtime or install a toolchain.

## Run

Use an arm64 macOS host with Faber, Rust, GNU sed and Clang. Run here with a compatible Faber compiler. The build prepares the isolated Cargo package's source under its ignored target directory. Rerun it after editing the prototype. The library uses opt-level 1.

```sh
bash build
target/threads 512 100
target/fibers 512 100
/usr/bin/time -l target/fibers 100000 0
/usr/bin/time -l env SERMO_EAGER=1 target/fibers 100000 0
/usr/bin/time -l target/fibers 100000 1
/usr/bin/time -l target/fibers 100000 10
/usr/bin/time -l target/fibers 100000 100
target/nested-fibers 50000
time bash parallel 8
bash cursor
cargo test --locked -p sermo-probe --lib -- sermo_generator producer::tests:: handler_test:: sermo_child_test:: --test-threads=1
```

The standard runtime starts a thread per producer. Keep that comparison small. The full fiber run used about 11 GB peak RSS. Peak memory depends on page size and frame count. The `parallel` script divides the same number of streams over independent processes, with IDs local to each process. It is a throughput control.

## Reading the output

- `streams.fab` opens all streams before reading any. Each round checks one value from every handler. Rounds below 100 cancel the rest. Round 100 checks exhaustion and completion. Open, pull and close are timed separately in nanoseconds.
- `nested.fab` parks a child under each parent and makes an ordinary scalar call per item. It verifies both items and both terminal statuses.
- The fiber archive reports peak registered and parked counts, total yields, and pending producers at reset. A fresh execution should finish with no pending producers.
- `cursor` extracts the Rust emitter's lazy function from the same sequence fixture and verifies each value directly using the Rust runtime. This isolates stackless generator state. It omits the route, transport, frame materialization and CLIF host.
- The wider `sermo::` test filter also exercises unrelated leaf behavior. Both runtime variants showed an existing float-opener expectation failure followed by a poisoned mutex in the ordered generator test. The latter passed in the focused run.

## Scope

Only use the native probe for trusted shallow handlers. The 64 KiB guarded fiber stack is fixed. Overflow and allocation failure can terminate the process. Native Faber producers must honor the yield cancellation result and return along their ordinary cleanup path. The probe saves call depth across switches but does not provide general per-fiber isolation for every arena or thread-local resource. Handles belong to one owning thread. A blocked handler stalls that owner. The experiment does not implement asynchronous I/O, migration, preemption, remote dispatch or bounded memory for a long-lived stream.

## Dormant channels and sparse demand

`dormant.fab` opens all channels and takes a value from every Nth channel in descending order. After a host sleep it checks the next value from each of those channels, then cancels the entire set. A stride of 1 starts every handler. `sample` checks the peak parked and delivered counts and records thread, descriptor and RSS samples while the process sleeps. Observations are single runs. This fixture has no sockets or network, and the sleep deliberately blocks the host.

```sh
bash build-dormant
bash sample dormant 1000000 100
bash sample dormant 10000000 1000
bash sample compact 1000000 1
bash sample compact 10000000 1
```

The native `dormant` binary uses the lazy fiber implementation with one guarded stack per started handler. One million started fibers used about 35 GB. Do not extrapolate from sparse activation to running every fiber. The stackless `compact` binary peaked at about 24 GB for ten million twice-read channels. Use a smaller count on memory-constrained hosts.

Both executables link the same CLIF consumer object. The optional compact adapter is specific to the sequence fixture. Its scratch registration hook verifies the route, environment length, scalar tag and absence of an error channel. It uses the signed opener in the second environment word to construct the Rust emitter's lazy generator from that same source. Negative internal producer IDs select the adapter. Each yield goes through normal Sermo receive and frame construction. The adapter retains a process-local slot per registration and only supports a single run with explicit cancellation. No general compiler lowering or runtime ABI changes are installed.

The scripts use GNU sed and macOS process sampling tools. The producer generator source is emitted into the ignored target directory. Rebuild the selected fixture after edits. Use the default feature set, with the scratch runtime prepared by the build, for the original focused regression tests.

## Async timer experiment

`await.fab` uses ordinary Faber async functions, nested awaits and Norma's `time.sleep_async`. Job 0 waits for the specified delay and job 1 waits for 1 ms. Jobs alternate those initial delays. Every job then waits another millisecond using its first result. The expected return is 9 × ID + 32. The two-job control checks that the later short task finishes first when both are admitted.

```sh
bash build-async
bash build-stackless
target/timers/native 2 1 100
target/timers/native 2 2 100
target/timers/stackless 2 2 100
cargo test --manifest-path control/Cargo.toml --locked -p sermo-generator-control --bin stackless cancelling_one_waiter
/usr/bin/time -l target/timers/native 100000 2048 20
/usr/bin/time -l target/timers/stackless 1000000 4096 20
```

Both launchers accept total jobs, maximum active jobs and long delay in milliseconds. Both start a fresh job when a slot frees up. Each slot has one outstanding timer. A single owner resumes only the job at the earliest due deadline. Only this probe supplies a scheduler. Build scripts share a scratch directory, so run builds separately.

- Native runs the emitted CLIF entry once per job via the existing fiber producer. The fixture reads its argument vector only at entry. A scratch hook intercepts the sleep route before its blocking leaf and yields without holding the conversation lock. It recognizes the route, not the syntax of a general await. The same route also backs synchronous sleep. Do not use the hook with unrelated programs or arbitrary process state.
- Stackless runs the generated Rust job, delayed helper and Norma sleep function unchanged, with a custom timer host installed through the runtime's host dispatch API. The timer response completes the Sermo future. The probe checks for exactly one wake before re-polling. The generated CLI entry is outside this measurement. The cancellation test drops an awaiting task at either wait and checks isolation from a second task.
- Lateness measures timer selection relative to the deadline set after suspension. It excludes time before admission and the cost of handling the response. The loop timing excludes sorting samples. Collecting two 64-bit samples per job costs 160 MB for ten million jobs even with a bounded window. Full admission used about 18 GB for a million native jobs and 12.6 GB for ten million stackless jobs. Start small.
- The probe supports only these timer requests. Arbitrary I/O, multiple simultaneous event sources, fairness for CPU-bound work, native task cancellation and per-task fault isolation remain open.
