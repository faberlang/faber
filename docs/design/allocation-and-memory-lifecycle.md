# Allocation and memory lifecycle

This note records, from the live code, where allocation happens on the three
run routes: the native CPU (Cranelift host) route with its root arena, the
live device route driven by `SessionKernelDispatcher`, and the
training/composite device-program route with its declared buffer lifetimes.
It also records the type classification that decides whether a store or bind
allocates. It covers runtime object handles, tensor buffers and arenas; it
does not claim that parser, CLI, I/O, or compiler scratch never uses the
system allocator. Every claim below names the code it comes from; the tree is
ground truth.

## Type classification and what it means for allocation

The classifier is `TypeTable` (`crates/radix-types/src/types.rs`); the bind
rules, the semantic borrow pass and the alias-bind emitters all consume it,
so they cannot disagree. Operator ruling 7b25889f R1 settled the
register-class case: register `vector`/`matrix` values are silent values that
copy on every store, retiring the earlier aliasing posture for them (pinned in
`crates/radix-semantic/src/passes/borrow_alias_register_option_test.rs` and
`crates/radix-hir-ts/src/types.rs::register_class_store_copies`).

1. **Register-class values** (`TypeTable::is_register_class_value`): the
   widthless scalars and register `vector`/`matrix` values — lanes held
   directly, with no storage handle. `b ← a` copies, exactly as for a scalar.
   Allocation consequence: a store from a place (a name, field, element or
   null assertion) duplicates the whole value, costing allocation
   proportional to the lane count; a store of a fresh construct, conversion,
   call result or literal duplicates nothing extra, because it is already a
   value of its own. `ref` is refused for them as for scalars
   (`TypeTable::is_scalar_for_access_marker`).
2. **Bounded explicit values** (`TypeTable::is_explicit_value`): bounded
   lists (including finite ranges), `octeti`, strings, ASCII, queues and
   stacks are inline values that deep-copy rather than share. An unmarked
   bind or store from a named place is refused (`E1665`/`E1666`): choose
   `copy` for an independent copy, `own` to move, or `ref` for a read-only
   view. A `ref` view freezes its source (`E1535`/`E1537`). Closure capture
   from a named place is refused (`E1664`); pass the value as a parameter
   instead. Fresh values and a local returned at its last use need no marker.
   See `grammar/EBNF.md` for the complete acquisition rules.
3. **Aliasing containers** (`TypeTable::is_aliasing_container`, consumed as
   `binds_by_sharing`): unbounded `lista` (including ranges without a maximum),
   unbounded stacks and queues, maps, ledgers, sets, tensors, `sparsa` and
   `pages` — plus genus and contract instances, decided per consumer. `pages`
   remains aliasing despite its fixed capacity. An unmarked bind shares the
   source's storage instead of taking a value of its own. Allocation
   consequence: the bind itself allocates and copies nothing; all of the
   allocation happened when the container was constructed. Writes through the
   alias reach the shared storage, which is why writes through an unmarked
   alias of a `de` parameter are rejected by the borrow pass. An optional
   container aliases through the option
   (`binds_by_sharing_through_option`); an optional register-class value
   still copies.
4. **Exclusive values** (`TypeTable::is_exclusive_value`): a value bound with
   an `own` (or elaborated `copy`) marker transfers ownership. Allocation
   consequence: the transfer allocates nothing — the destination names the
   storage the source held, and the source is consumed; `unmarked`/`ref`/`mut`
   binds are not transferable sources.

Text deserves its own sentence: `textus` bytes are immutable and shared, so
ordinary clones share the bytes rather than re-allocating them
(`crates/radix-mir-values/src/value.rs`). Text is not an aliasing container
in the classifier above; its sharing is a property of its carrier.

### Zero-copy is not zero-allocation

Three distinctions the routes keep, all still true:

- A bind-by-sharing (or a clone of a container carrier) is zero-copy at the
  bind, but the container's storage was allocated at construction; sharing
  never un-allocates it.
- A tensor view binding on a device is zero-copy: a view binds its own byte
  range of the one uploaded backing and nothing is copied into a second
  buffer (`crates/faber/src/package/device/session_dispatch.rs`,
  `bind_tensor_for`). The backing upload itself is the allocation, and it
  happened once for the whole backing.
- `DeviceRuntime::wrap_mapped` (`crates/radix-device-core/src/runtime.rs`) is
  an explicit zero-copy import over a `MappedRegion`: the imported region
  must already exist, and importing it neither copies nor allocates device
  storage.

## Native CPU (CLIF) route: the root arena owned by `main`

The Cranelift host runtime (`runtime/clif`) gives every run one root arena
owned by `main`. Cranelift's emitted `main` calls `__faber_clif_v1_main`
(`runtime/clif/src/lib.rs`), which runs `run_program`: `with_run_arena`
creates one stack-owned `Arena` — one program, one run, one root arena — and
passes its address as the hidden first argument to the emitted
`faber_clif_incipit`. Runtime ABI calls receive and pass that arena pointer.

The allocator capability is explicit and per program: CLIF carries an arena
pointer. There is no production `static mut`, `thread_local!`, or global
`AtomicPtr` selecting an arena; the only `thread_local!` is behind
`#[cfg(test)]` (`runtime/clif/src/arena.rs`), for isolated tests. CLIF's
process globals (`CONTEXT`, output buffering, display tokens) do not select
an allocator. The CLIF arena also owns a lazily initialized `TensorHost`
through `UnsafeCell<*mut TensorHost>` (`runtime/clif/src/tensor.rs`): the
host itself is bump-allocated with arena-registered drop glue, has its own
generational registry and root-frame collector, and is reached through the
explicit arena argument, not a process-global allocator selector.

### State of arena regions

`runtime/clif/src/arena_region.rs` supplies a stable allocator API capability
(`allocator-api2`) over root-owned bump chunks, with intrusive power-of-two
size-class free lists. The current state of the regions:

- The root arena must remain stationary while raw region capabilities exist,
  just like its raw ABI handles. Its destructor destroys the host and all
  region vectors before releasing the chunks. Tensor allocation always routes
  to the root arena's `TensorHost`, never into a child arena.
- Allocation and recycling are constant-time, with no lock and no
  per-object system allocation. A freed block stores only its next free
  pointer; blocks are aligned to their size class, so reuse honors
  over-aligned requests.
- Chunks remain root-owned until shutdown: the region retains a
  per-size-class high-water mark rather than returning chunks to the system
  allocator early. Collection drops unreachable tensors immediately,
  recursively destroys owning fields, and recycles their storage; it does
  not keep every dead tensor live until exit. Heap-owning arena payloads
  (bignums, compiled regexes, matches, conversations) register drop glue,
  which runs before chunks are released.
- Proof tests: `freed_blocks_are_reused_with_size_class_alignment`,
  `vector_drop_destroys_elements_before_recycling_storage`,
  `live_vectors_never_alias_recycled_blocks`,
  `collectible_tensor_storage_plateaus_and_live_payloads_stay_independent`
  and `nested_lane_copies_keep_independent_collectible_buffers` (in
  `runtime/clif/src/arena_region.rs` and `runtime/clif/src/tensor.rs` test
  modules).

### Phase 1 scoped `arena` functions and methods

A function or `class` method carrying the contextual postfix `arena` modifier
(same spelling in English and Latin) executes its body inside a pooled child
arena attached to the run's root context (`runtime/clif/src/arena.rs`,
`runtime/clif/src/promote.rs`, `crates/radix-mir-clif/src/lower/frame.rs`):

- **Root-context active pointer and pool.** `Arena::active` points to the
  currently active child arena (null means root itself). On entry—after the
  call-depth check passes—`arena_enter_child` pops a reusable child `Arena`
  from `root.child_pool` (capped at `CHILD_POOL_CAP = 8`) or allocates a fresh
  one, installs it as `root.active`, and returns the previous `root.active`
  pointer. Nesting `arena` functions saves and restores the outer child
  pointer along the call stack.
- **Warm chunk retention and reset.** `arena_release_child` calls
  `reset_for_pool`, which runs registered `DropNode`s in LIFO order while child
  chunks remain live, clears all address-keyed caches (`text_char_lists`,
  `text_meta`, `inf_*`, `rational_*`) and integer-list free lists, rolls up
  test counters into `root`, trims overflow chunks whose total data capacity
  would exceed `CHILD_WARM_CAP_BYTES` (1 MiB, returning freed overflow counts
  to `child_overflow_chunks_freed`), and rewinds retained warm chunks to
  `used = 0`. If `root.child_pool` already holds `CHILD_POOL_CAP` entries, the
  reset child box is dropped.
- **Cross-arena promotion with `owns_ptr` fast path.** `promote_to_arena`
  (fallible core `try_promote_to_arena`) walks the returned or thrown value
  graph using a cycle-preserving memo table and copies only nodes owned by the
  detached child arena into `root`'s active arena. Values failing
  `child.owns_ptr(ptr)`—including rodata, stack values, and parent- or
  root-owned allocations—pass through untouched in O(1). Scalars, root-owned
  tensor handles, and direct `sret` wide values emit no promotion call on
  normal return; error-channel wide integers and wide raw bits are boxed in
  the active arena and promoted via `TAG_WIDE_INT` / `TAG_WIDE_BITS`.
- **CLIF exit epilogue order.** On every normal return
  (`crates/radix-mir-clif/src/lower.rs`) and error-channel exit
  (`crates/radix-mir-clif/src/lower/conversation.rs`), emitted code runs in
  strict order:
  1. `detach_arena_child` (`__faber_clif_v1_arena_detach`) restores
     `root.active` to the saved parent while keeping the detached child live.
  2. `promote_value_for_arena` / `promote_error_bits_for_arena`
     (`__faber_clif_v1_arena_promote`) copies any child-owned exit graph into
     the restored active arena (skipped for scalars, tensors, and direct `sret`
     wide returns).
  3. `finish_stepped_cursors` closes stepped iterator state.
  4. `leave_tensor_roots` pops the function's tensor root frame.
  5. `write_back_pointer_params` commits scalar `mut` parameter writebacks.
  6. `release_arena_child` (`__faber_clif_v1_arena_release`) resets the
     detached child and returns it to `root.child_pool`, followed by
     `leave_call_depth`.
  On generator returns (`crates/radix-mir-clif/src/lower/stepped.rs`), step 5
  is absent and the same detach → cursors → tensor roots → release → call-depth
  order applies.
- **Root-routed subsystems and mutation guards.** `TensorHost` and its region
  buffers stay on the root arena; `TextView.index` lazily caches character
  offsets without mutating a parent-owned view from inside a child arena
  (`runtime/clif/src/text.rs`); `sermo::Slot::drop` tombstones slots and
  cancels/joins active handler producers before child chunks rewind
  (`runtime/clif/src/sermo.rs`).
- **Static boundary soundness.** Grammar and semantic checks enforce Phase 1
  boundaries before lowering: `arena` is refused on interface methods
  (`E1964`), kernels (`E1965`), `answer` routes (`E1966`), closures (`E1967`),
  and function types (`E1968`); it cannot combine with `static`, `async`, or
  `generator` (`E1969`), cannot be generic (`E1970`), forbids `mut` non-scalar
  parameters (`E1971`) and `mut` receivers (`E1972`), rejects inputs
  transitively carrying capturing closures, interfaces, dynamic values, or
  conversation handles (`E1973`), requires promotable return and error-channel
  types (`E1974`), and forbids `thread` (`E1975`) and `do device` (`E1976`)
  inside the body. Non-CLIF targets treat `arena` as a semantic no-op while
  preserving `HirFunction::is_arena` in FHIR (schema 169).
- **Proof tests.** Unit and lowering proofs live in
  `runtime/clif/src/arena_child_test.rs`, `runtime/clif/src/promote_test.rs`,
  `runtime/clif/src/text_child_test.rs`,
  `runtime/clif/src/sermo_child_test.rs`, and
  `crates/radix-mir-clif/src/arena_lower_test.rs`. End-to-end JIT/AOT plateau
  and regression proofs live in `crates/faber/tests/clif_scoped_arena_test.rs`
  (run with `--features clif-test-counters` for exact child counters).

The LLVM host runtime this audit originally also covered was removed with the
llvm-host native target.

## Live device route: `SessionKernelDispatcher`

The device route's memory owner is `SessionKernelDispatcher`
(`crates/faber/src/package/device/session_dispatch.rs`), the runner's
`KernelDispatcher` over one device session; the CLIF JIT device bridge
(`crates/faber/src/package/clif_device.rs`) drives the same dispatcher, so
both routes share one memory contract.

- **Upload on first device use.** The first device use of a tensor uploads
  its whole backing once. Views of that backing share its residency slot and
  bind only their own byte ranges; a bind whose offset is not a multiple of
  the 16-byte binding alignment, or whose view is non-contiguous or
  out of bounds, is refused before any upload. A host write makes the device
  copy stale and forces a re-upload.
- **Device-resident outputs.** Kernel outputs remain on the device until the
  host reads them, so a kernel write never waits. A fresh output's host twin
  is deferred zeros: the launch materializes no host bytes, and the first
  host access that needs real bytes materializes the whole buffer; buffers
  whose host twin is still deferred zeros are cleared by the device itself
  (counted as `device_cleared_bytes`, outside `uploads`).
- **Range-only download.** Host observations download physical element
  ranges, not whole backings: `download` reads the requested element range
  into the live host backing and counts it in `TransferStats`
  (`downloads`, `downloaded_elements`, `downloaded_bytes`), alongside
  whole-backing upload counters.
- **Sweep tied to host `Rc` counts.** Each owned device buffer is a
  `BufferState` holding a `Weak<DenseCell>` to its host backing. A backing
  reports its residency token to the dispatcher's `ReleaseQueue` when it
  drops (its `Rc` count reaching zero), and `sweep` — run before binding a
  new call — releases exactly the session buffers whose backings died,
  proportional to the buffers that died since the last call, never scanning
  live ones. Scratch with no host twin (reduction partials, scan-prefix
  buffers, the per-launch scalar arena) is intentionally outside this table
  and is released explicitly at `finish`.

### The steady-loop allocation promise (R7)

The route's memory contract is a promise, not best effort: once a steady
kernel loop — the same kernels called with the same shapes — has completed
its first iteration, it performs zero device buffer allocations and zero
device buffer releases.

- **Counters.** The counters are the runtime adapters' own allocation and
  release calls that reached the driver:
  `RuntimeStats::buffer_alloc_count` and `RuntimeStats::buffer_release_count`
  (`crates/radix-device-core/src/runtime.rs`), never logical session
  receipts. An allocation served from the adapter's buffer pool is not a
  driver allocation (`buffer_pool_hits`); parking a released buffer for
  reuse is not a release, while evicting a parked buffer under budget
  pressure is.
- **Why the first iteration allocates.** A rebinding loop needs two device
  buffers live at once: while iteration `n` runs, the destination still
  holds iteration `n - 1`'s output, which is the call's own argument, and
  the runner rebinds the destination only after the call returns. On the
  first output of each byte-size/layout pair the dispatcher therefore
  allocates and parks a compatible spare after allocating the output itself
  (`output_spares`). The next iteration takes that spare from the runtime
  pool; after that, the sweep supplies each destination. Measured on the cpu
  device and on Metal, allocations happen only in iteration one and every
  later launch reuses a pooled buffer.
- **Guard test.**
  `crates/faber/src/package/device/steady_alloc_test.rs` wraps one device
  runtime in a `SteadyProbe` that records a violation whenever a driver-bound
  allocation or release moves the counter pair after the warm-up launch,
  re-checking after readback and after session teardown. It runs on the cpu
  device in the normal test ladder and against `MetalRuntime<FakeMetalDriver>`;
  `crates/faber/src/package/device/steady_alloc_hw_test.rs` runs the same
  guard on a physical Metal device.

## Training/composite route lifetimes

The composite (training) route declares its lifetimes as program metadata
(`crates/radix-mir/src/device_program/types.rs`) instead of deriving them:

- `DeviceProgramLifetime` is the execution regime for the whole program:
  `SingleRun` (default, a one-shot run) or `RepeatingStep` (a repeating
  training step whose per-program state persists between iterations). It
  carries no step count and executes no loop.
- `BufferLifetime` is per buffer: `PerProgram` (allocated once for the whole
  program, persists across steps), `PerStep` (live within one training step,
  recycled between iterations) and `ObservationPoint` (read back at the
  declared observation point). Their diagnostic spellings are fixed by
  `BufferLifetime::spelling`.

Every resource and result referencing one buffer key must agree on name,
role, storage and lifetime; `DeviceProgram::validate` checks that agreement
(`crates/radix-mir/src/device_program/types.rs`). The composite plan
assembly (`crates/faber/src/package/composite_plan.rs`) joins an analyzed
package with the device program into a plan and renders it as inspection
JSON; it validates identity, not execution, and materializes no buffers.

## CLIF runtime allocation audit

The non-test inventory was collected with
`find runtime/clif/src -type f -name '*.rs' ! -name '*test*' -print0 | xargs -0 grep -nE 'Box::leak|Box::into_raw|Box::new|Vec::new|StableBox'`.
Every match is classified below. `ArenaVec::new` is an empty descriptor only;
its backing storage grows through an explicit `&Arena`. Temporary vectors are
scratch unless noted otherwise.

| File:line(s) | Classification |
| --- | --- |
| `runtime/clif/src/regex_program.rs:99` | Temporary match-result staging returned to the caller; retained match objects use `Arena::put_drop`, and list cells are copied to arena storage. |
| `runtime/clif/src/lib.rs:79` | Process stdout buffer for I/O, not a language value or allocator selector. |
| `runtime/clif/src/lib.rs:101` | Empty argument result; zero-capacity vector. |
| `runtime/clif/src/lib.rs:2673` | Temporary set-algebra staging; returned entries are copied into `ArenaBuf`. |
| `runtime/clif/src/lib.rs:2969` | Temporary list-byte-encoding staging; the returned list cells are copied into `ArenaBuf`. |
| `runtime/clif/src/lib.rs:3548` | Temporary open-data byte conversion staging; validated cells are copied into an arena-backed list. |
| `runtime/clif/src/lib.rs:3148` | Temporary interval materialization; returned cells are copied into `ArenaBuf`. |
| `runtime/clif/src/tensor.rs:106-111,140,275-276,287,292,408-412,1541` | Routed through the root's recyclable region: tensor boxes, shape/cell/lane buffers, registry, free list and root frames use explicit `RegionAllocator` capabilities. Empty `RegionVec` descriptors allocate nothing. |
| `runtime/clif/src/tensor.rs:1619,1626` | Temporary recursive shape-expression decoding, destroyed after validation. No retained tensor payload uses these system allocations. |
| `runtime/clif/src/arena_region.rs:62-96` | The arena itself: recyclable blocks come from `Arena::alloc_raw`, never a per-object system allocator. |
| `runtime/clif/src/sermo.rs:174` | Leaf-bridge opener metadata inside a `Conversation`; the containing slot is arena-owned with drop glue so the vector is destroyed while the arena is live. |
| `runtime/clif/src/sermo.rs:405` | Process conversation handle/index metadata; slots themselves are arena-owned. This registry does not select an allocator. |

There is no production `Box::leak` or `StableBox` hit. `RegionBox::new_in` is not a system-allocator bypass: it uses the
explicit root-region allocator.
CLIF heap-owning arena payloads (including bignums, compiled regexes, matches,
and conversations) register drop glue, which runs before arena chunks are
released. Retained CLIF list/map/record/tensor cells are arena-backed.
Remaining system vectors are temporary conversion staging, empty descriptors,
leaf bridge metadata, or I/O; none is an ambient allocator selector.

### Collectible tensor region

The host, tensor boxes, dense buffers, nested lane buffers, registry, free list
and root-frame storage all use the root arena or the region
(`runtime/clif/src/tensor.rs`: the `RegionBox<Tensor, RegionAllocator>` slot
tensor, the `RegionVec` shape, cell and lane buffers, the `entries`/`free`
registry vectors, and the `RootStack` frame and storage vectors). Root-stack
capacity is reserved once; only entered frames are initialized, and `enter`
zeroes a frame's words before any of them is published or scanned
(`RootStack::new` reserves `ROOT_WORDS` words and initializes none of them).
Arithmetic loops, exact reductions (float sums use the exact dyadic
accumulator), overflow checks (`checked_add`/`checked_sub`/`checked_mul`
trapping `NUMERUS_OVERFLOW`) and matrix accumulation order are unchanged.
Known-size output construction uses a bounded spare-capacity loop with bulk
copies: `from_fn` (`runtime/clif/src/arena_region.rs`) reserves the exact
count, fills `spare_capacity_mut()[..count]` and sets the length once, and
`append_copy`/`clone_copy` copy copyable buffers as one bulk copy, avoiding
the allocator-backed vector library's generic per-element growth/clone
checks. Tensor lift series borrow already decoded operand buffers
(`float_series`/`int_series` return `Cow::Borrowed` for a tensor operand's
decoded cells) instead of allocating and copying those buffers a second time;
integer-to-float conversion and scalar broadcast retain their existing
semantics (they are the `Cow::Owned` cases).

Proofs: `freed_blocks_are_reused_with_size_class_alignment` (including 4096-byte
alignment), `vector_drop_destroys_elements_before_recycling_storage`,
`live_vectors_never_alias_recycled_blocks`, and
`collectible_tensor_storage_plateaus_and_live_payloads_stay_independent`
(6,400 registrations/100 collections, no fresh bump allocations after warmup,
and an independently pinned tensor unchanged). `nested_lane_copies_keep_independent_collectible_buffers`
checks deep-copy independence for nested owning vectors. Existing tests retain the
stale-generation, root-frame, pin, copy and arithmetic contracts.

## Churn measurement

The ignored test `arena_churn_measurement` in the CLIF runtime executes 20,000
iterations of text and eight-cell list construction, printing the legacy
`Box`/`Vec` time and the root-arena time. Both tests were run three times in
release mode with `cargo test --release -p faber-host-clif
arena_churn_measurement -- --ignored --nocapture`.

Fresh measurements (2026-11-11), all durations in microseconds:

| Runtime | Run 1 legacy / arena | Run 2 legacy / arena | Run 3 legacy / arena |
| --- | --- | --- | --- |
| CLIF | 1,295.625 / 654.000 | 1,566.083 / 757.250 | 1,245.083 / 638.750 |

Host: Mac17,14, Apple M5 Max, arm64, Darwin 27.0.0. The studio machine
was shared throughout. Load averages were 19.79, 20.22, 19.42 at the start
and 31.70, 37.99, 29.19 near the end; unrelated builds were active. These are
wall-clock micro-measurements, not isolated performance claims.

### Collectible-host before/after benchmarks

The baseline is the merged pre-change snapshot, retaining the collectible
system-allocated host. Both sides use the same branch-built Faber compiler;
the baseline CLIF corpus recipe explicitly points to the snapshot runtime.
Each invocation of `scripta/corpus-bench` selected **one** `--case`, used
`--repeat 11 --warmup 2`, and verified the checksum before and during timing.
CLIF archives are release builds. The cohort originally also timed the LLVM
host as a shared-load control; that runtime is removed and its columns are
dropped here.

Final complete cohort, CLIF median wall milliseconds (including process
startup):

| Case | CLIF before / after |
| --- | --- |
| `list-copy-share/main.fab` | 267.133 / 273.907 |
| `recursion-tree/main.fab` | 364.091 / 351.944 |
| `text-split-wordcount/main.fab` | 780.436 / 1,065.538 |
| `tensor-elementwise/main.fab` | 489.959 / 323.689 |
| `tensor-matmul/main.fab` | 29.572 / 25.951 |

Load varied substantially, and the text row slowed. These cohort numbers must
not be read as isolated allocator speedups or regressions. An initial
implementation using the vector library's generic collection had a repeatable
elementwise penalty; it was reworked, not accepted as the price of correctness.

To check the final tensor paths more fairly, the verified before/after CLIF
executables were also run in alternating order (reversing the order each
pair). With two warmup pairs and 15 measured pairs, elementwise medians were
294.011 ms before / 280.805 ms after. A longer matmul check with two warmup
pairs and 65 measured pairs gave 26.026 / 25.680 ms wall time and
23.301 / 22.929 ms process CPU time. No arithmetic/reduction kernel was
serialized, split, or given a fallback. The allocation changes retain the
existing matrix kernels and accumulation order.

## Corpus comparison

Full reference/behavior corpus legs were deliberately not rerun for that
change. The earlier full-leg number is history, not proof of the current tree:

```text
corpus clif summary: 1459 case(s): 792 passed, 506 rejected, 0 expected-fail, 0 not-applicable, failed: 161 [fail]
```

Fresh targeted checks on the CLIF runtime passed
`case/sections/runtime-trap-stderr.fab`. The runtime subprocess regressions
also pass, checking exact stderr bytes and exit class.

Three crash cases were rerun on the merged pre-change snapshot and on that
revision, with identical outcomes. CLIF still reported signal 11 for
`duplicability/own-of-sermo-stays-legal/main.fab` and passed the other two.
The failure predates the recyclable tensor region; its cause was not diagnosed
or fixed there.
