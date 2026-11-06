# Performance: write the fact, then measure the emitted path

Faber's fast forms are source-level facts the compiler can use; they are not a promise that every backend currently exploits them. For parallelism/device selection and target limits see the linked kernel/device guidance in `SKILL.md` and `references/idioms.md`. Check exemplars with `faber check`; the measured kernel exemplars are in `corpus/acceptance/fusion-containment`, `corpus/acceptance/a2-flood`, and `corpus/acceptance/bio`.

## Hot-loop pairs

| Slower shape | Prefer | Cost / evidence |
|---|---|---|
| `values[3 * node + component]` or `m.connectivity[8 * cell + a]` in a loop | State the traversal as `for range 0 ‥ n let i` and index `a[i]`; where walking elements directly fits, use `for from xs let x` or `for from xs at [i] let x`. | Computed offsets hide the relationship between loop bounds and index, so each read needs a checked access. **Today only `for from xs let x` emits no per-element host index check.** `for range 0 ‥ a.length()` with `a[i]` still emits checks today; an open compiler fix is intended to remove them. Measure its current cost rather than claiming it is already elided. An emitted check on a form whose bounds prove safety is a missing compiler fact, not a reason to obscure the source. Corpus: `corpus/reference/keyword/lista/range-index.fab`, `corpus/reference/keyword/itera/apud-lista.fab`. |
| Sequential loop over independent coordinates | `for … thread` for independent host work; for numeric tensor work, a `kernel` with `for from tensor at [i] thread lane`. | `thread` expresses lane independence; a kernel keeps data on the device and avoids host dispatch/element traffic. Host lane loops are not a substitute for a GPU kernel. `corpus/reference/concept/performance-fast-forms/performance.fab`; tested device shapes in `corpus/acceptance/fusion-containment`, `a2-flood`, `bio`. |
| Append/push a result list in each iteration | Allocate the known result size and fill indexed slots, or use a bounded/sized list when its capacity is statically known. | Repeated append may reallocate and grows storage dynamically; known output size avoids growth/copying. `corpus/reference/concept/lista/exact-bound-lattice.fab` demonstrates explicit and inferred sized lists; `corpus/reference/operator-group/bounded-collection-push/bounded-append-index-trap.fab` documents capacity failure, not an optimization to ignore. |
| Call a small host helper per item in a tight loop | Inline only after measuring; otherwise keep a helper where abstraction is useful. For device loops use a kernel helper, not a host call. | A non-inlined host call adds call/dispatch overhead and can inhibit optimization; helper call cost depends on compiler/backend and inlining, so do not assert a fixed speedup. For a kernel, only kernel-legal calls are permitted. |
| Host `thread` loop over tensor elements | Kernel launch with lane iteration (`for from t at [i, j] thread lane`) and device-resident state. | Host iteration crosses the host/device boundary or executes scalar work on host; the kernel lets the device distribute independent elements. Keep a small workload on host if dispatch dominates. Tested exemplars: `corpus/acceptance/fusion-containment`, `corpus/acceptance/a2-flood`, `corpus/acceptance/bio`. |
| Manual reduction/shift loops | `reduce via max … coalesce …` or the matching reduction; express stencil boundaries as `shift().edge<…>()` views. | Reductions and views expose tensor structure to device lowering and avoid materializing per-element host intermediates. Tested f32 device shapes: the same three acceptance suites above. |

### Index-check contract

A check is removed on the host only for the direct element binder `for from xs let x` (no index is needed). A source-level index is not generally proof: a computed index has no recognizable bound relationship. `for range 0 ‥ a.length()` with `a[i]` is the intended explicit form, but still emits a check in the current compiler (open fix). In kernels, `for from t at [i] thread lane` gives a coordinate tied to the tensor extent. Do not use `unsafe`, manual clamping, or a different loop to hide a check: inspect generated output and report a proven-but-checked form as a compiler finding.

## Parallel and device execution

`thread` marks independent lane execution; it does not mean an arbitrary host thread pool or a lock primitive. `for … thread` is the host parallel form. In a kernel, `for from xs at [i] thread lane` distributes tensor elements over lanes; lane values publish through stores. `return thread` ends a lane, but currently is check-only and runtime execution refuses it (`return_thread_lowering_pending`). Use `faber run --device cpu --threads N` to run kernels on CPU workers; `--device reference` is sequential. `auto` is GPU-only. Metal/CUDA/WGSL/AMD operation support is target-specific; use `faber check --device cpu|metal|cuda` and cite a corpus exemplar rather than assuming a device capability. The grammar surface for loops is documented under Loops in `grammar/EBNF.md`; kernel tiers and device limitations are in `SKILL.md` and `references/idioms.md`.

## Measurements

Report the engine, identical input, all runs and the median. Do not compare a debug build with a release build or attribute a workload result to the compiler without isolating the source shape. In the structural FEA study, eliminating unnecessary copying changed a 32×8×8 rust-release run from 3.80 s to 0.171 s; this is a study result, not a universal benchmark. The follow-up found host `ref` parameters were a measurable cost (3.04 s to 2.02 s at 64×16×16); cross-module inference remains open compiler work. Treat these as workload-specific observations.

## Corpus references

- Direct range and lane kernel: `corpus/reference/concept/performance-fast-forms/performance.fab`.
- Sized-list capacities: `corpus/reference/concept/lista/exact-bound-lattice.fab`.
- Actual device fast-path study: `corpus/acceptance/fusion-containment`, `corpus/acceptance/a2-flood`, `corpus/acceptance/bio`.
- Language spelling authority: `grammar/EBNF.md` (Loops, tensor edge policies and reductions).
