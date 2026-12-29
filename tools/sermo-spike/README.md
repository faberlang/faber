# Sermo stream experiment

Experimental tools for trusted fixtures on macOS arm64. The build scripts work in a scratch runtime copy. They share its target directory, so run one build at a time. The scripts below use Bash, GNU sed, GNU timeout, jq and the repository toolchain. Start with the small controls before running the high-memory trials.

The Cargo projects depend on generated source. `probe-cargo` stages each manifest and lock template under the corresponding ignored `target/package` directory before a locked build or test. Run it through the build scripts so the selected source exists. Neither probe is a member of the compiler workspace.

The original experiment compiled two Faber programs to native CLIF objects and linked each against scratch thread and fiber producer variants. Its comparisons used an earlier compiler and runtime that installed threaded producers. Current compilers may instead generate stackless continuations, bypassing those producer variants; reproducing the historical comparisons requires a compatible earlier compiler and runtime. The scratch builds do not change the workspace runtime or install a toolchain.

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
bash probe-cargo native test --lib -- sermo_generator producer::tests:: handler_test:: sermo_child_test:: --test-threads=1
```

The historical thread-producer comparison started a thread per demanded producer; keep that comparison small. The full fiber run used about 11 GB peak RSS. Peak memory depends on page size and frame count. The `parallel` script divides the same number of streams over independent processes, with IDs local to each process. It is a throughput control.

## Reading the output

- `streams.fab` opens all streams before reading any. Each round checks one value from every handler. Rounds below 100 cancel the rest. Round 100 checks exhaustion and completion. Open, pull and close are timed separately in nanoseconds.
- `nested.fab` parks a child under each parent and makes an ordinary scalar call per item. It verifies both items and both terminal statuses.
- The fiber archive reports peak registered and parked counts, total yields, and pending producers at reset. A fresh execution should finish with no pending producers.
- `cursor` extracts the Rust emitter's lazy function from the same sequence fixture and verifies each value directly using the Rust runtime. This isolates stackless generator state. It omits the route, transport, frame materialization and CLIF host.
- The wider `sermo::` test filter also exercises unrelated leaf behavior. Both runtime variants showed an existing float-opener expectation failure followed by a poisoned mutex in the ordered generator test. The latter passed in the focused run.

## Production CLIF continuation scale control

The production CLIF compiler admits supported generators to stackless continuations;
unsupported cases use the threaded fallback. Before scaling `dormant.fab`, use
a freshly built local compiler and checked-in runtime that include this support:

```sh
faber build --library-home ../../native -t clif --out-dir target dormant.fab
nm -u target/dormant.o | grep 'conversation_set_handler_stackless' || {
    echo 'stackless registration absent; stop before scaling' >&2; exit 1
}
if nm -u target/dormant.o | grep -q 'conversation_set_handler_producer'; then
    echo 'threaded producer fallback selected; stop before scaling' >&2; exit 1
fi
target/dormant 128 1 1500
```

The object must import stackless registration, not producer registration. A
producer-yield import alone does not prove fallback registration. Increase from
128 to 100,000, then 1,000,000 and only with ample memory 10,000,000; monitor
RSS and thread count, and stop if they exceed the budget. For each process, sample
`ps -o rss= -p PID` (KiB) and count `ps -M -p PID` rows minus the header.
The arguments are count, stride and sleep milliseconds; stride 1 checks two
values from every stream, then cancels every stream.

One local macOS arm64 run used a freshly built development CLI and the
checked-in runtime at opt-level 1, not a released binary. Sampled peaks were:

| Opened, twice read, cancelled | Peak sampled RSS (KiB) | Maximum sampled threads |
| ---: | ---: | ---: |
| 128 | 7,216 | 1 |
| 100,000 | 162,592 | 1 |
| 1,000,000 | 2,337,248 | 1 |
| 10,000,000 | 24,729,776 | 1 |

These are sampled process peaks for this fixture, not hard limits or evidence
that memory per frame stays bounded. They do not establish behavior for other
generators, workloads, hosts or threaded fallback.

The same compiler and runtime, with stackless registration verified by `nm`,
also ran `streams.fab` with 100,000 streams. `/usr/bin/time -l` reported peak
RSS of 107,675,648, 184,958,976, 262,193,152 and 880,148,480 bytes for 0, 1,
2 and 10 rounds respectively. The roughly 772 bytes of additional process peak
per frame is specific to this fixture; it is not an object-size measurement or
proof of bounded per-frame memory. Process peak records the entire run and does
not establish when allocations are released.

The same stackless check on `scoped.fab` passed its assertions both as written
and with only `) arena →` changed to `) →`; their respective peak RSS values
were 7,307,264 and 85,311,488 bytes. This compares fixture-level arena lifetime
effects, not individual frame reclamation. In the 100,000-stream dormant
sample, stride 100,000 started one handler and peaked at 87,184 KiB; stride 10
started 10,000 and peaked at 97,344 KiB. Both samples observed at most one
thread. These values are observations, not limits.

## Scope

Only use the native probe for trusted shallow handlers. The 64 KiB guarded fiber stack is fixed. Overflow and allocation failure can terminate the process. Native Faber producers must honor the yield cancellation result and return along their ordinary cleanup path. The probe saves call depth across switches but does not provide general per-fiber isolation for every arena or thread-local resource. Handles belong to one owning thread. A blocked handler stalls that owner. The experiment does not implement asynchronous I/O, migration, preemption, remote dispatch or bounded memory for a long-lived stream.

## Dormant channels and sparse demand

### Stock runtime control

On macOS, run `bash stock-control` to build the checkout's production CLIF
runtime, compile `dormant.fab` with the installed Faber, and relink its object
against that runtime. It runs two fresh processes with 32 open streams: stride
32 starts one handler, while stride 1 starts all 32. Each verifies two values
per started handler and cancels all streams. During the three-second sleep,
the script samples RSS, process threads and open descriptors; logs and samples
are saved under `target/`. These are snapshots, not timing or resource limits.
The producer unit test additionally checks unread and fully exhausted cohorts,
repeated reuse, stale handles and worker reclamation without timing thresholds.

One historical run with Faber 1.44.0-danger-zone and the checkout debug runtime measured the threaded producer path:

| Open | Started | Threads | RSS (KiB) | Descriptors |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 1 | 2 | 8736 | 3 |
| 32 | 32 | 33 | 9920 | 3 |

The script uses the installed compiler and does not force the threaded path.
With a newer compiler, inspect the object imports as in the production control
above before interpreting or comparing results. These single-process snapshots include the host thread and process baseline;
they illustrate the cost of started handlers, not a per-registration memory
estimate or a performance guarantee. The fixture uses no network sockets.

`dormant.fab` opens all channels and takes a value from every Nth channel in descending order. After a host sleep it checks the next value from each of those channels, then cancels the entire set. A stride of 1 starts every handler. `sample` checks the peak parked and delivered counts and records thread, descriptor and RSS samples while the process sleeps. Observations are single runs. This fixture has no sockets or network, and the sleep deliberately blocks the host.

```sh
bash build-dormant
bash sample dormant 1000000 100
bash sample dormant 10000000 1000
bash sample compact 1000000 1
bash sample compact 10000000 1
```

In the historical experiment, the native `dormant` binary used the lazy fiber implementation with one guarded stack per started handler. One million started fibers used about 35 GB. Do not extrapolate from sparse activation to running every fiber. The stackless `compact` binary peaked at about 24 GB for ten million twice-read channels. Use a smaller count on memory-constrained hosts. These scratch adapters require the earlier producer-installing compiler path.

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
bash probe-cargo control test --bin stackless cancelling_one_waiter
/usr/bin/time -l target/timers/native 100000 2048 20
/usr/bin/time -l target/timers/stackless 1000000 4096 20
```

Both launchers accept total jobs, maximum active jobs and long delay in milliseconds. Both start a fresh job when a slot frees up. Each slot has one outstanding timer. A single owner resumes only the job at the earliest due deadline. Only this probe supplies a scheduler. Build scripts share a scratch directory, so run builds separately.

- Native runs the emitted CLIF entry once per job via the existing fiber producer. The fixture reads its argument vector only at entry. A scratch hook intercepts the sleep route before its blocking leaf and yields without holding the conversation lock. It recognizes the route, not the syntax of a general await. The same route also backs synchronous sleep. Do not use the hook with unrelated programs or arbitrary process state.
- Stackless runs the generated Rust job, delayed helper and Norma sleep function unchanged, with a custom timer host installed through the runtime's host dispatch API. The timer response completes the Sermo future. The probe checks for exactly one wake before re-polling. The generated CLI entry is outside this measurement. The cancellation test drops an awaiting task at either wait and checks isolation from a second task.
- Lateness measures timer selection relative to the deadline set after suspension. It excludes time before admission and the cost of handling the response. The loop timing excludes sorting samples. Collecting two 64-bit samples per job costs 160 MB for ten million jobs even with a bounded window. Full admission used about 18 GB for a million native jobs and 12.6 GB for ten million stackless jobs. Start small.
- The probe supports only these timer requests. Arbitrary I/O, multiple simultaneous event sources, fairness for CPU-bound work, native task cancellation and per-task fault isolation remain open.

## Loopback TCP and Metal

Two local processes use one TCP connection. From this directory run the controls and bounded trials first. Use the same macOS Faber setup as above plus jq, GNU sed, and GNU timeout for sampling.

```sh
bash build-loopback
bash build-once
target/tcp/once cpu
target/tcp/once metal
bash run-loopback cpu 100000 100000
bash run-loopback metal 4096 4096
bash run-loopback batch 4096 4096
bash run-loopback batch 1025 1025
bash sample-loopback scoped 1000000 10000
```

- `caller.fab` declares one external signed transform and calls it from an async function. The one-shot native control links the complete caller against a scratch host that handles that route with a blocking TCP exchange. It deliberately splits the frame header between writes. The Faber main checks that 5 returns 17. This host is only for one call.
- For scale, the Rust host uses the same generated Faber request function unchanged. Its HostDispatch retains a Sermo response sender and cancellation token for each pending future. It polls all jobs in a window to pending before writing the entire window. On each reversed reply the client checks the tag, wire ID, original sender wakeup and returned arithmetic result. It then checks EOF and the peer exit status.
- The client binds an ephemeral IPv4 loopback port and starts the Faber answering process, which connects back. The responder uses Norma TCP, dispatches through a Faber answer and sends replies in reverse order. Each six-byte frame carries tag 1, a little-endian u32 ID and one byte. The fixture maps x to 2x + 7 for 0 ≤ x < 120. IDs are per connection. Process arguments supply the expected total and window. There is no protocol for arbitrary Faber types or remote kernel uploads.
- `cpu` uses a native scalar answer. `metal` runs one Metal kernel per request in the answering process. `batch` groups the same wire requests into an internal block answer of up to 1,024 lanes per launch. `scoped` is generated by adding only the arena modifier to the batch responder's window helper. All Metal modes include a single asserted startup launch. A kernel reachable only through an answer failed device admission in the initial trial. The script checks timed GPU launch counts, positive GPU busy time and zero CPU device launches against the stats file.
- Pass a positive total divisible by the window size. `first_us` and `exchange_us` start at connection acceptance and include creating and checking futures. `total_us` includes process startup and waiting for exit. For the largest trial use `bash sample-loopback batch 10000000 10000000` with ample memory. It used about 12 GB on the client and 4 GB on the responder. Compare the same total with a window of 10000 for batch and scoped. The sampler reports separate RSS readings, not summed peaks.
- Trusted local experiments only. Hosts block on socket I/O. There is no authentication, retry protocol, remote cancellation or multi-machine validation. Run trials individually to avoid colliding stats filenames. All build scripts share scratch files. Rebuild the selected experiment after switching.

## Resident GPU lookups over loopback

`bash build-loopback` also prepares the Faber lookup caller. Run `bash run-resident ROWS REQUESTS WINDOW [BANKS]` here. The optional bank count defaults to one. The helper specializes the table extent in a scratch source file. It requires a multiple of the window and at least one window per bank. Run trials individually.

```sh
bash build-loopback
bash run-resident 65536 8196 2049 2
bash run-resident 1048576 102400 10240 4
```

The server initializes each f32 bank on Metal before accepting lookup work. The wire carries a one-byte tag, a u32 ID and a u32 key in little-endian order. The six-byte reply retains the ID and returns one byte. The bank rotates each window. The expected result is 1 + ((key + bank index) modulo 251). The first two requests check the ends of the bank. Replies run in reverse order. The oracle repeats after 251 banks.

The internal block handler takes a query record with a reference to the retained bank and an ordinary list of keys. Allocate its two temporary tensors inside the handler. Placing a fresh key tensor in the record instead pins its backing for the entire run. We check one initializer launch per bank and one lookup per group of up to 1,024 items. The only expected host writes are batches of 1,024 i32 indices. Readback volume ranges from four bytes per lookup to a full output block when the final batch is partial. The checker compares both transfer and device runtime counters, and rejects missing timing or CPU launches.

Allow at least four bytes per row per bank plus headroom for the host, buffers and driver. The 1D initialization kernel hit E0696 at 2,147,483,648 rows before reaching Metal. To check that boundary without allocating a large tensor, specialize the source as in run-resident and use `faber emit -t metal` only. On unified memory the reported device allocations and transfer counters are more useful than process RSS for measuring persistent tensor storage. This is a synthetic read-only lookup workload, without arbitrary uploads, eviction, concurrent clients or updates to stored values.

## Arena lifetime control

Run `bash arena-check` after selecting the compatible compiler. It builds a scratch fiber runtime with test counters and snapshots them just before run teardown. The plain control is derived from `scoped.fab` by removing only the postfix arena modifier. Both variants open and consume 1,000 conversations of 100 frames, checking the values, totals and terminal status. The second control compares one and two pulls on the same 1,000 live streams. It reports the difference in committed root arena bytes per additional frame.

A function can own a local conversation for the whole scope. This does not free a frame within a still-open conversation. The current compiler rejects an arena helper taking an existing channel or receive view (E1973) and an arena modifier directly on an answer (E1966).
