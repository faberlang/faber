# Performance: state the fact, then measure the emitted path

Faber's fast forms are source-level facts the compiler can use, not a promise that every backend currently exploits them. The examples below are small contrast programs; each checked corpus file contains both sides of its pair. For kernel/device target support and current limits, see the kernel guidance in `SKILL.md`, `references/idioms.md`, and `canonical-faber/references/patterns.md`.

## Hot-loop pairs

| Slower shape | Prefer | Cost reason and checked corpus exemplar |
|---|---|---|
| Computed offsets such as `values[3 * node + component]` | When data is a flat sequence, walk `for from values let value` directly; if the computation needs coordinates, state the range and index clearly. | A computed offset does not expose a simple relation to the collection's length and needs a checked read. The direct element binder avoids an element-index operation and is the only host form that currently emits no per-element index check. The contrast is in `corpus/reference/concept/performance-computed-index/performance-computed-index.fab`. |
| A sequential loop over independent work | `for … thread` when host work is independent; use a lane `kernel` for numeric tensor work that should run on a device. | Parallel scheduling costs can outweigh a small loop; kernels keep tensor work in the device execution path instead of doing scalar host element traffic. The same map appears as sequential host, host-threaded, and kernel forms in `corpus/reference/concept/performance-host-thread-kernel/performance-host-thread-kernel.fab`. |
| Append into a dynamically growing result list | Declare the known maximum with `list<T, size N>` when it is known. | Dynamic append may grow storage and reallocate; a sized list exposes the capacity fact and can reserve storage, but its runtime representation may initialize spare slots. It is a size contract, not a universal speed promise; measure the backend. Both append-built alternatives are in `corpus/reference/concept/performance-sized-list/performance-sized-list.fab`. |
| Call a small helper for every item in a hot loop | Inline only if measurements justify it; otherwise retain the abstraction. | A non-inlined call adds call overhead and can limit optimization, but inlining varies by compiler and backend. The helper and equivalent inlined arithmetic are paired in `corpus/reference/concept/performance-helper-hot-loop/performance-helper-hot-loop.fab`. |
| Host-threaded iteration over tensor elements | Use a lane kernel when the work is numeric tensor work and device placement is appropriate. | Host threading still performs host-side element work; a kernel maps independent coordinates to device lanes. Device dispatch is not free, so keep small work on the host. Both host-thread and kernel forms, alongside sequential host, are in `corpus/reference/concept/performance-host-thread-kernel/performance-host-thread-kernel.fab`. |

### Index-check contract

On the host, the only form that currently emits no per-element index check is the direct element binder `for from xs let x` (no source index is needed). A computed index is not a recognizable proof of bounds. `for exclusive xs.length()` with `xs[i]` is the intended explicit range/index form, but **the current compiler still emits a checked `.get(i).cloned()` read** even though the loop bound proves `i < xs.length()`; this is an open compiler bounds-proof finding, not a reason to distort the source or claim the check is gone. The range form is measured as emitted today. In a kernel, `for from t at [i] thread lane` ties its coordinate to the tensor extent. Do not use `unsafe`, manual clamping, or a different loop to hide a check; inspect generated output and report a proven-but-checked access as a compiler finding.

## Parallel and device execution

`thread` marks independent lane execution; it is not a general-purpose lock or an arbitrary host thread-pool API. A host `for … thread` expresses independent host iteration. A direct host effect written in a lane body (such as `print`) is refused (`unproved_call_effect`), and an error that escapes a lane follows the kernel fault rule: the lowest failing lane's first throw site wins, identical at every thread count, delivered at loop completion to the enclosing catch or caller, or at the next host read or `do batch` handler inside `do batch`; writes from other lanes on a failing loop are unspecified (`corpus/reference/keyword/itera/filum-error.fab`). In a kernel, `for from xs at [i] thread lane` distributes tensor elements over lanes, and lane values publish through stores. `return thread` expresses a lane-local early exit but is currently refused as `SEM010:return_thread_lowering_pending` until lowering supports it. Use `faber run --device cpu --threads N` to run kernels on CPU workers; `--device interpreter` is sequential. `auto` is GPU-only. Metal/CUDA/WGSL/AMD operation support remains target-specific: check the chosen device and cite a checked corpus exemplar rather than assuming support. Loop spelling is specified under Loops in `grammar/EBNF.md`; kernel tiers and device limits are cross-linked from the three skill references named above.

## Measurements

The following historical measurements were made on macOS 27.0.1, Apple M5 Max, with branch-built `faber 1.18.1` from source commit `aea74f45` (`cargo build --release -p faber --target-dir /Volumes/Lanes/agent-builds/faber-perf-fast-forms`). They were not re-measured during this audit. Each pair is one identical-input corpus program with a command-line selector; the computed-index runs used `computed benchmark` vs `direct benchmark`, and the list runs used `dynamic benchmark` vs `sized benchmark` (each selects 50 sweeps). Each variant was built by this binary with `faber build -t rust --release`, then the generated release executable was run directly. Times include process startup, input construction, the selected loop, and output. One unreported warm-up per variant preceded the three recorded runs; the recorded order alternated the forms. The output checksum matched between variants.

| Pair and engine | Input/work | Form A: 3 runs; median | Form B: 3 runs; median |
|---|---|---|---|
| Computed index vs direct binder — Rust release executable | 200,000 nodes × 3 components (600,000 list elements), 50 sum sweeps (30,000,000 element visits), checksum `8999985000000` | `values[3 * node + component]`: 0.024665 s, 0.024695 s, 0.024424 s; **median 0.024665 s** | `for from values let value`: 0.025701 s, 0.025668 s, 0.025036 s; **median 0.025668 s** |
| Dynamic append vs sized-list append — Rust release executable | 200,000 integers (`0 ‥ 199999`) appended and summed 50 times, checksum `999995000000` | unbounded `list<int>`: 0.022833 s, 0.023296 s, 0.023249 s; **median 0.023249 s** | `list<int, size 200000>`: 0.015161 s, 0.014722 s, 0.014899 s; **median 0.014899 s** |

These results are specific to this workload and machine. The direct binder avoids the host element-index check, but its median was about 4% slower in this Rust-release run, so the source fact is not a universal speed guarantee. The sized-list variant was about 36% faster here; its bounded representation reserves storage, and a different element type or runtime may have a different setup cost. Measure rather than assuming a broad speedup.

The independent structural-FEA study found that eliminating unnecessary copying changed a 32×8×8 Rust-release run from 3.80 s to 0.171 s. A follow-up found host `ref` parameters measurably paid in that workload (3.04 s to 2.02 s at 64×16×16); cross-module inference remains open compiler work. Treat both as workload-specific observations.

## Checked corpus exemplars

All checks below used the branch-built `faber` binary; each returned `ok`:

- `corpus/reference/concept/performance-computed-index/performance-computed-index.fab` — computed index vs direct binder.
- `corpus/reference/concept/performance-helper-hot-loop/performance-helper-hot-loop.fab` — helper call vs inline body.
- `corpus/reference/concept/performance-sized-list/performance-sized-list.fab` — dynamic vs sized append-built lists.
- `corpus/reference/concept/performance-host-thread-kernel/performance-host-thread-kernel.fab` — sequential host vs host-thread vs lane kernel.
- `corpus/reference/concept/performance-fast-forms/performance.fab` — direct range and lane-kernel reference.

The new exemplars are generated into the `full` and `public` corpus suites. Spelling in these samples follows the live loop grammar in `grammar/EBNF.md` (`itera_stmt`, `itera_clause`, `apud_clause`, `filum_clause`) and the neighboring corpus.

## Corpus references

- Computed index, direct traversal, and helper calls: the `performance-computed-index` and `performance-helper-hot-loop` exemplars above.
- Sized-list capacities and repeated append: the `performance-sized-list` exemplar above.
- Sequential, host-thread, and lane-kernel iteration: `performance-host-thread-kernel` and `performance-fast-forms` above.
- Language spelling authority: `grammar/EBNF.md` (Loops, tensor iteration and thread clauses).

Parallelism and target capability limits are gathered here and cross-linked from `SKILL.md`, `references/idioms.md`, and `canonical-faber/references/patterns.md`; retain those links rather than duplicating divergent advice.
