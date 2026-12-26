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
