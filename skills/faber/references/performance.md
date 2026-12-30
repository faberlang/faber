# Performance: expose the fact, pick the route, inspect the output

Live performance reference for Faber host and device code: backend/device
selection, host memory and arenas, integer cost and LIR elisions, text/byte
carriers, GPU kernels and cluster scaling, IR caching, and honest measurement.

## 1. The One-Line Model & Code Inspection Rule

Faber's fast forms are **source-level facts** the compiler can prove and lower
cleanly, not optimization pragmas:

1. **Route before shape.** Backend (`clif`/`llvm`/`isa`/`rust`) and device
   (`--device cpu|metal|cuda|amd`) choice spans 2×–1000×; source shape decides
   whether `flow_range`, LIR, and KIR can prove bounds and select fast plans.
2. **Inspect generated target code as text.** Passing tests routinely hide
   `wide_limbs` FFI escalation, opaque container calls in hot loops, double
   copies, or unproven bounds checks. Audit with:
   - `faber cost <path>` — integer widths, candidate native routes, conversion classes
   - `faber emit -t lir <file>` — host LIR after interval elisions and cleanup
   - `faber emit -t llvm [--asm] <file>` / `faber emit -t isa --asm <file>` — native IR/asm
   - `faber emit -t rust <file>` — readable host source and plain-slice lowering

`.dot4` uses scalar lane expansion on host and native GPU integer-dot ops
(PTX `dp4a`, NVPTX `idp4a`, AMDGCN `sdot4`/`udot4`, Metal MSL helper).

---

## 2. Backend & Device Route Selection

### Host native backends

| Backend | Role | Strengths & Tradeoffs |
| --- | --- | --- |
| `clif` / `clif-jit` *(default)* | Default for `build`, `run`, `test`, `fsh` | Fastest dev compile (`2.60 s` `m36`, `3.91 s` `m80`), lowest build RSS (`281–392 MiB`). |
| `llvm` *(opt-in: `faber build -t llvm`)* | Production CPU-bound binaries (LLVM 18+) | **2.03×–3.85× faster** runtime than `clif`, **~30% smaller binaries** (`12.1–12.6 MiB` vs `17.4–17.9 MiB`), up to **2.27× lower exec RSS**. |
| `isa` (`-t isa`) | Zero-LLVM single-file native (`faber:isa`) | Fast single-file emit (`1.21–2.17 s`), `12.1–12.3 MiB` binaries, `9.2 MiB` exec RSS; slower on unoptimized checked-overflow loops. |
| `rust` (`-t rust --release`) | Rust interop & plain-slice host tensor loops | External `faber-emit-rust` plugin via `rustc`. |

Phase 5a medians (`docs/design/llvm-benchmark-report.md`, Linux `x86_64`, LLVM
18.1.3, median of 5, exact `clif` stdout parity):

| Workload | `clif` | `isa` | `llvm -O3` | `llvm -O3` vs `clif` |
| --- | ---: | ---: | ---: | ---: |
| `scalar_fp_loop` | 568.6 ms | 314.6 ms | 280.8 ms (`184.8 ms` ThinLTO) | **2.03×–3.08×** |
| `ovf_hot_cold` (5M checked ops) | 85.5 ms | 536.4 ms | **27.9 ms** | **3.07×** |
| `rt_adt_collections` | 53.4 ms (`21.5 MiB` RSS) | 49.2 ms (`9.4 MiB`) | **30.3 ms** (`9.4 MiB` RSS) | **1.77×** (**2.27× lower RSS**) |
| `m36` (36 modules) | 237.8 ms | — | **61.8 ms** | **3.85×** |
| `m80` (80 modules) | 168.2 ms | — | **49.5 ms** | **3.40×** |

**Current `-t llvm` caveats:**
- `faber build -t llvm --release` currently maps to `O2`; for `-O3`, set
  `[target.llvm] opt = "O3"` in `faber.toml` and **omit `--release`**.
- `faber run -t llvm` is not yet wired; build and run the binary directly.
- Multi-CGU ThinLTO (`cgu_count`, `thinlto = true`) hits 7/8 CGUs on warm
  edits, but warm wall time stays roughly flat (`0.99×`–`1.07×`) at `1.15–1.67
  GiB` peak build RSS due to monolithic LIR preflight/decode.

### Device routes (`--device NAME` or `[device]` in `faber.toml`)

Route choice is configuration, never source:
- `--device cpu` **(default when `--device` is omitted)** — CPU workers
  (`--threads N`, `--partitions N`). Auto device selection and the MIR
  interpreter are completely removed.
- `--device metal`, `--device cuda` (`sm_80+` required), `--device amd` —
  explicit GPU opt-ins.

Route impact spans orders of magnitude: `fusion-containment` (256 particles)
ran `1.218 s` on 4 CPU threads vs `0.271 s` on Metal; `bio-md` contacts ran
`0.756 s` in Rust plain-slice host loops vs `3.89 ms` as Metal lanes. CPU
workers scale lane-shaped work (`heat2d` 4 workers = `2.57×` 1 worker), while
tiny kernel sequences stay launch-bound.

---

## 3. Host Memory & Allocation Lifecycle

### 4-way ownership and copy classification

From `crates/radix-types/src/types.rs` and
`docs/design/allocation-and-memory-lifecycle.md`:

1. **Register-class values** (scalars, `vector`, `matrix`): copy on every bind
   from a place (fresh constructs copy nothing extra); refuse `ref`/`copy`/`own`
   (`E0739`).
2. **Immutable fixed-length text** (`string[N]`, `ascii[N]`): immutable
   UTF-8/ASCII values (`is_bounded_text`) that share bytes cleanly — **not**
   `E1666` bounded buffers.
3. **Mutable bounded buffers** (`list<T, [N]>`, upper-bounded `list<T, [lo…hi]>`,
   `list<b8, [N]>`, `queue<T, [N]>`, `stack<T, [N]>`): never alias; unmarked
   bind from a named place is `E1666` (spell `copy`, `own`, or `ref`). Closure
   capture is `E1664`.
4. **Aliasing containers & classes** (unbounded `list`/`queue`/`stack`, `map`,
   `ledger`, `set`, `tensor`, `sparse`, `pages[N]`, `class`): unmarked binds
   share storage with zero copy/alloc; `own` transfers storage with zero alloc.

*Zero-copy ≠ zero-allocation:* sharing a container or binding a device tensor
view allocates nothing at the bind, but construction/first upload still
allocated the backing once.

### Root-arena CLIF runtime, tensor region & 256 MiB GC

- **Root arena (`runtime/clif`):** One stack-owned `Arena` per run, zero
  production `Box::leak`/`StableBox`. In the 20,000-iteration churn benchmark,
  root-arena runs ~**2× faster** (`639–757 µs` vs `1,245–1,566 µs` legacy).
- **Recyclable tensor region (`RegionAllocator`):** Lock-free power-of-two
  region recycles dropped tensor buffers immediately with zero per-object
  system allocations.
- **`TensorRegistry` 256 MiB GC:** Collects once `COLLECT_BYTES_FLOOR = 256 MiB`
  of distinct new backing addresses accumulate
  (`crates/faber/src/package/clif_registry.rs`), capping staging-tensor growth
  without thrashing under resident model weights.

### Scoped `arena` functions & methods (`fn f(...) arena → T`)

Mark loop-called scratch-heavy sync helpers with postfix `arena` (same spelling
in `en` and `la`; composes with `pure`/`readonly`; exemplar
`corpus/reference/modifier/arena/arena.fab`):

```fab
import from "faber:console"

fn summarize(signed seed) pure arena → signed {
    mut list<signed> nums ← []

    for exclusive 8 let i {
        nums.append(seed + i)
    }

    return nums[0] + nums[7]
}

main {
    mut signed total ← 0

    for exclusive 10 let i {
        total ← total + summarize(i)
    }

    console.out ⇇ "§\n"(total)
}
```

- **Pooled child arenas:** Pops from `root.child_pool` (`CHILD_POOL_CAP = 8`),
  rewinds chunks on exit, trims overflow above `CHILD_WARM_CAP_BYTES = 1 MiB`.
- **O(1) promotion:** `promote_to_arena` skips non-child pointers via
  `child.owns_ptr(ptr)` in O(1); **zero promotion calls** emit for scalars,
  root-owned tensors, and direct `sret` wide values.
- **Phase 1 boundaries (`E1964`–`E1976`):** Concrete sync functions/methods
  only. Refused on interface methods (`E1964`), kernels (`E1965`), `answer`
  routes (`E1966`), closures (`E1967`), function types (`E1968`),
  `static`/`async`/`generator` (`E1969`), generics (`E1970`), `mut` non-scalar
  params (`E1971`) or `mut` receivers (`E1972`), non-promotable capturing
  closures/interfaces/dynamics/conversations (`E1973`–`E1974`), and `thread`
  (`E1975`) or `do device` (`E1976`) in the body.

### Integer list buffer recycling vs sized `list<T, [N]>`

- **Displaced integer list recycling:** Ordinary growing `list<signed>` /
  `list<unsigned>` recycle displaced power-of-two buffers into per-arena free
  lists (`docs/design/clif-list-buffer-recycling-proof.md`); exact-sized lists
  bypass the growth pool.
- **`list<T, [N]>` is a capacity contract, not a reserve hint:** Removes growth
  reallocations (18–21 → 0) and enforces the bound at append (which can add
  shape guards and showed mixed wall time). Use `[N]`/`[lo … hi]` for real
  invariants — e.g. `list<T, [1 … ∞]>` for non-optional `first()`/`last()`
  (`corpus/reference/concept/performance-sized-list/performance-sized-list.fab`).

---

## 4. Numeric Cost, Range Narrowing & LIR Optimizations

- **`signed` vs `unsigned`:** `unsigned` states a non-negative domain (never C
  wrapping), letting the compiler drop negative-domain checks on counts, sizes,
  and indices.
- **Critical `wide_limbs` 24× cliff:** Exact host arithmetic widens static
  intervals (`u64 + u64 → u128`, `u64 - u64 → i128`). Chaining **3+ `signed`
  ops** in one hot expression can escalate to `i128` /
  `__faber_clif_v1_wide_limbs_binop` (**`~676 ms` vs `27.9 ms`** at `llvm -O3`,
  `docs/design/llvm-benchmark-report.md` §6.1). Keep hot steps two-operand or
  narrow/`unsigned`, and audit with **`faber cost <path>`** (`--json` lists
  `arithmetic` routes; `docs/design/integer-cost-report.md`).
- **Flow-refined interval pipeline (`flow_range` → `MirValidationContext::proven_int_ranges` → `radix-lir-lower`):**
  Interval facts from loops, `if`/`while`/`until`, `⊔`/`⊓`, `trapping<T, lo ‥ hi>`,
  and `%` (`docs/design/range-narrowing.md`, `crates/radix-lir-lower/src/proven_range.rs`)
  now **automatically elide** on host LIR:
  - Overflow traps on fitting `Add`/`Sub`/`Mul` (plain `IntBin`).
  - `Div`/`Mod` zero and `MIN / -1` guards; positive pow2 `Div`/`Mod` →
    `AShr`/`LShr`/`And` (even on negative signed); native `<=64`-bit `Div`/`Mod`
    when `MIN / -1` is impossible.
  - Bounded shift traps (`0 ≤ count < width`), sub-carrier narrowing copy
    checks, and `VariantField` tag checks.
  - `PhysicalOrigin`/`OutParam` double `memcpy` and redundant `memzero`;
    inlined `array_length`, `array_get`, and `call_depth`.
  - Post-lowering cleanup (`crates/radix-lir-lower/src/cleanup.rs`): trampoline
    threading, unreachable-block pruning, intra-block local `store → load`
    forwarding, dead/write-only local-slot elimination, and `SExt`/`ZExt`/`Trunc`
    folding.
  - Proven slices/indices: `proven_slices` bypasses checked slice helpers
    (`SliceFrom` for suffix slices, `TextSliceBytes` for `ascii`) and
    `MirProjection::ProvenIndex` carries bounds proofs downstream.
- **Kernel `W0062` contrast:** Device kernels enforce ranged integer cells in
  device lowering, refuse ranged *float* cells (`E0684`), and warn `W0062` when
  an unproven narrowing annotation inserts a runtime guard instead of helping.
- **Static fact integrity (`W0074` / `W0075`, all kernel tiers & `thread lane`):**
  Unlike `W0053`, these `PERF` warnings stay active in `default`, `relaxed`,
  and `unsafe` kernels as well as `for … thread lane` bodies so static proofs
  are never silently discarded at the point of fact loss:
  - **`W0074`:** Fallback (`⊥`) or lossy (`wrapping` / `saturating`) conversion
    applied to a `size` parameter or proven-bounded integer drops its static
    range or symbolic axis identity (for example `let i32 c_len ← C ↦ i32 ⊥ 0`).
    Fix by asserting the bound (`assert C ∈ 1 … max`) and binding directly
    without `⊥` or a lossy policy (`let i32 c_len ← C`).
  - **`W0075`:** A `mut` store, `if`-join, or `when` merge degrades a bounded
    or axis-linked integer local that carried a symbolic axis bound or is read
    in a loop bound, tensor index, or divisor (ordinary counters and float
    accumulators stay silent). Fix with `let` and `.maximum()` / `.minimum()`,
    or store into a ranged integer cell such as `trapping<i32, 0 … C>`.
- **Floats, decimals, complex & raw bits:** Host `f32` chains (2+ ops) compute
  in `f64` and round once at the store; kernels (including `--device cpu`)
  round per op at declared width (`--deterministic` pins FMA and reductions).
  `float[S, E, M]` and `decimal[W, S]` (`d64` runs on host + CPU/Metal/CUDA/AMD)
  round at the store; `complex<T>` (`cf32`/`cf64`) packs real/imag pairs;
  `bits[W]` (`b8`–`b512`) operates at fixed width without exact-integer helpers
  (moving `scipy-fft` bit-reversal to `b64` removed repeated width helpers).

---

## 5. Text, Bytes & Collections on the Host

- **Model A chunked UTF-8 `TextView` (`runtime/clif/src/text.rs`):** Strings
  and slices `≤ 64 B` (`SMALL_INLINE_TEXT_MAX`) store inline so short slices
  never pin giant parents; `EMPTY_TEXT` and `ASCII_SINGLE_TABLE[128]` are
  zero-alloc static handles; longer slices share bytes via zero-copy `TextView`
  with O(1) `char_len`/`is_ascii`, 8-byte SWAR counting, and lazy sparse
  `ChunkIndex` (`K = 1024` scalars).
- **`ascii`/`ascii[N]`, `s.bytes()`, `.join()`:** Unbounded `string[i]` warns
  `W0039` (walks UTF-8, traps on non-ASCII) — use `ascii`/`ascii[N]` for O(1)
  indexing or `for from s let ch` for scalars. `s.bytes()` borrows storage in
  **O(1)** as `ref list<b8>` without copying. `list<string>.join(sep)` runs in
  linear `O(total_len)` (vs quadratic `+` loops).
- **`PackedByteList` (`list<b8>`):** Dedicated **1 B/elem** carrier (**16×
  smaller** than 16 B polymorphic `List` cells) that decodes directly into
  dense/packed tensors without 16× expansion.

| Slower shape | Prefer | Why & exemplar |
| --- | --- | --- |
| Computed offset `values[3 * n + c]` | `for from values let v` | Zero per-element index checks (`corpus/reference/concept/performance-computed-index/performance-computed-index.fab`). |
| Sequential loop over independent work | `for … thread` or `kernel` | Match host threads vs device lanes (`corpus/reference/concept/performance-host-thread-kernel/performance-host-thread-kernel.fab`). |
| Per-iteration list slice `xs[i ‥ i + w]` | Index `xs[i + k]` directly | List slices allocate and copy every iteration. |
| Small helper in hot loop | Measure before inlining | Inline only if emitted code + paired timing justify it (`corpus/reference/concept/performance-helper-hot-loop/performance-helper-hot-loop.fab`). |

- **Host lane launches & Rust plain-slice tensor lowering:** Disjoint host
  copies (`for from src at [i] thread lane let v { dst[i] ← v }`,
  `corpus/behavior/thread-loop/host-list-copy/main.fab`) and simple rank-1 lane
  maps (`corpus/reference/concept/host-lane-launch/direct-index.fab`,
  `staged-scalar.fab`) lower to host worker launches. On Rust, rank-3+ proven
  `for range` chains over a dense statically shaped tensor pair (no `at [...]`,
  no `thread lane`, no `catch`) lower to row-major plain slices with zero
  per-element checks (`bio-md` Rust host: `31.3×` RMSD beating Numba `0.0258 s`
  vs `0.032 s`, `24.1×` Rg, `9.6×` contacts):

```fab
import from "faber:console"

main {
    let tf32[2, 2, 2] grid ← tf32[2, 2, 2] {}
    mut f32 total ← 0.0

    for exclusive 2, exclusive 2, exclusive 2 let i, j, k {
        total ← total + grid[[i, j, k]]
    }

    console.out ⇇ "§\n"(total)
}
```

---

## 6. Device Kernels, Tensors & GPU/Cluster Scaling

### Lanes, inner bounds, residency (R7) & math tiers

- **Lane independence & bounds:** `for from t at [i] thread lane` requires
  one writer per coordinate (`E0884`; bijective permutations like `out[[p, i]]`
  admitted). Walk literal or `<size N>` inner bounds (`1.2 µs` vs `1.5 µs`
  guarded vs `2.3 µs` unproven on a 960-lane Metal loop). Unproven kernel
  indices emit **`W0053`** (1 compare/lane/access). Public entry kernels may
  return scalar reductions (`corpus/behavior/kernel-launch/scalar-energy-sum/main.fab`;
  C plugin requires verified exact-fold plans, `E1765`).
- **`do device` / `do batch` & R7 zero-alloc promise:** Keep state and control
  reductions on-device inside `do device { … } catch err { … }` (refuses host
  calls/allocations; `faber check --device <d>` prints launch & host-sync
  counts). Inside `do batch`, a mid-block host read emits **`W0061`**. Under
  **R7**, after iteration 1 (`SessionKernelDispatcher` warm-up + `output_spares`),
  steady-shape loops perform **zero** driver-level `buffer_alloc_count` or
  `buffer_release_count`. On Metal M5 Max, a dependent launch costs `1.1–1.7 µs`
  vs **`152 µs`** with host readback (~100×); `a2-flood` dropped `142.3 s →
  59.6 s` (in-flight windows) → `57.5 s` (`0.952` GPU util, on-device gauges).
- **KIR loop-fault and vectorization advisories (`faber check --device <d>`):**
  After KIR simplification and loop unrolling, `--device` emits **`I0011`**
  when a runtime `bounds` or `arithmetic` fault check survives inside a kernel
  loop, and **`I0012`** when a counted unit-stride loop walk over a
  vectorizable scalar buffer declines width-4/width-2 load widening (with its
  specific reason slug such as `unproven-bounds`, `non-unit-stride`,
  `stored-in-loop`, `exit-before-load`, `body-too-large`, `nested-loop`,
  `header-side-effect`, or `unsupported-access-pattern`). Clean kernels whose
  bounds/arithmetic invariants prove out and whose unit-stride walks vectorize
  emit neither advisory.

```fab
import from "faber:console"

@ public
kernel bump(tensor<f32, [4]> src, mut tensor<f32, [4]> dst) → void {
    for from src at [i] thread lane let v {
        dst[[i]] ← v + 1.0
    }
}

main {
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    let tensor<f32, [4]> a ↤ flat
    mut tensor<f32, [4]> b ← empty

    do device {
        bump(a, mut b)
    }
    catch err {
        panic "device fault"
    }

    console.out ⇇ "§\n"(b.flatten())
}
```

- **Tiers & limits:** `default` (IEEE floats, FMA + reordered reductions;
  on Metal, native `precise::*` transcendentals and `1.0f / precise::sqrt` for
  `rsqrt`, keeping `kir_math_erf`/`kir_math_hypot` where MSL has no intrinsic),
  `relaxed` (`fast::*` transcendentals + `fast::divide`, ~2× on division-heavy
  solvers), `unsafe` (`relaxed` + may drop unproven index checks); `--safe` /
  `[device] safe = true` forces `default`, `--deterministic` pins FMA and
  reductions and on Metal selects software `kir_math_*`
  (`#pragma clang fp contract(off)`) expansions. `W0053`/`W0061`/`W0062` fire
  only in device-intent blocks. Kernel indices are `i32` (`E0680` on bare
  `signed`); `i64`/`u64`/`d64` run per target (Metal carries them); `f64` runs
  on CPU/CUDA and is refused on Metal/WGSL/AMD (`E1183`).

### Stencils, reductions & row ops

- **Zero-halo stencil views:** Bind `src.shift([…]).edge<via wrap|clamp>()`
  before the lane loop or directly in whole-tensor `⇇`
  (`corpus/device/c4-shift-view-whole-tensor/src/main.fab`). Never call
  `.materialize()` for neighbor reads (`chemical-diffusion`: `604 ms → 18.4 ms`
  host; `1.7 s → 0.4 s` Metal):

```fab
@ public
kernel smooth<size N>(tensor<f32, [N]> src, mut tensor<f32, [N]> dst) relaxed → void {
    let tensor<f32, [N]> left ← src.shift([1]).edge<via wrap>()
    let tensor<f32, [N]> right ← src.shift([-1]).edge<via wrap>()

    for from src at [i] thread lane let v {
        dst[[i]] ← (left[[i]] + right[[i]] + 2.0 * v) / 4.0
    }
}

main {
    pass
}
```

- **Reductions & row ops:** `reduce via …` / `∑ ∏ ∀ ∃` build parallel
  workgroup trees (RMSNorm 960 values: `4.1 µs` vs `7.7 µs` hand-split).
  *Grouped `per` caveat:* scales with bucket count on Metal (`256` buckets over
  `1.39M` cells = `2.8 ms` vs `0.04 ms` plain sum). `.softmax()` (`14.37 ms →
  0.415 ms` on `[256, 49152]`, ~2× MLX), `.rms_norm()`, `.layer_norm()`, and
  `.attention<via causal>(...)` (uncached & cached) own fused parallel bodies;
  write into a reused `mut` output (`out ⇇ x.softmax()`) in hot token loops to
  skip ~`0.5 µs` fresh-result overhead.

### GEMV & GEMM (`⇇ ⋅`), bulk I/O & cluster scaling

- **Shared-input GEMV (`f32`, `f16`, `bf16`):** Plain `q ⇇ wq ⋅ x`,
  `k ⇇ wk ⋅ x`, `v ⇇ wv ⋅ x` in one kernel fuse into one launch across **`f32`,
  `f16`, and `bf16`** weights (`2.9×` faster than 3 launches, within `4.5%` of
  hand-stacked weights; decode GEMVs `2.75 ms/tok` vs `4.3 ms` hand-split;
  output head `527 GB/s`). Whole-tensor `←` into a `mut` kernel tensor param is
  `E1561`.
- **Direct GEMV codegen (`crates/radix-kir-lower/src/gemv.rs`):**
  - Omits `kir_fault` bindings whenever the body has no fault site.
  - Defaults to **`CrossLaneFold::Defined`** (`GEMV_FOLD_PARTIALS`), **not**
    target hardware subgroup folds (`CrossLaneFold::Target` ran `10–12%` slower
    on Metal `gemv-layer`, and `Defined` matches `--deterministic`).
  - Uses four-wide `Dot(load4, load4)` on `f32` everywhere and `f16`/`bf16`
    where wide half loads are supported (outside `--deterministic`).
- **Folded transpose:** `y ⇇ x ⋅ w ⊺` folds into the contraction on
  single-device Metal/CUDA/spanned CUDA/AMD/CPU (don't share the transposed
  view with another consumer; `corpus/device/companion-transpose-stages`).
- **Bulk I/O & `F16`/`BF16` storage:** Load/save tensors via bulk `via le|be`
  (`bio-md` loads `120 MB` in `30 ms`; `PackedByteList` decodes directly
  without 16× expansion). **`DenseKind::F16`/`BF16` with `FreshZeros`** store
  native 2 B/elem with zero-copy LE views and zero redundant host zero-fill.
- **Dispatch & cluster scaling:** Zero-alloc `DispatchScratch`;
  `FAULT_ARENA_BYTES = 4 MiB` (`131k–262k` launches); Metal
  `UNTIMED_WINDOW_LAUNCHES = 256` and **`SharedMetalContext`** scaling to
  **65,536 partitions** (one shared `MTLCommandQueue` + pipeline cache per
  physical GPU); GPU cluster runtime scaling to **16,384 partitions across
  2,048 workers** with N-D **`DeviceMesh`**, `LinkMatrix::Mesh`, and autonomous
  worker collectives (`O(log W)` binomial-tree broadcast, Bruck & factored
  2D/3D mesh-ring `AllGather`).

---

## 7. Compile-Time Performance & Default-On IR Cache (`V2Store`)

`target/faber/ir/v2` is **default-on** (legacy rollout env vars are retired):

- **Storage & GC:** Zstd-1 `FBRB` blobs (`5.1×` smaller cold store, `7.5×–9.5×`
  compression), **256 MiB** unified budget, zero `fsync`, zero-write warm hits.
- **Speedups (`docs/design/ir-cache-v2-release-gate-s2.md`):** **`7.65×`–`77.9×`**
  warm Wasm builds (`m80`: `6.443 s → 0.083 s`, `30.3 MiB` RSS), **`11×–16×`**
  warm `faber check` (~3× lower RSS).
- **CLI:** Pass **`--no-ir-cache`** on every cold compile benchmark; inspect
  or sweep with **`faber cache status|clean|gc|doctor`**.
- **Compact text vs `--experimental-bfab`:** Compact single-line HIR text is
  production default; BFAB v1 (`--experimental-bfab`) stays opt-in (`NO-GO /
  REVISE` in `docs/design/bfab-production-decision-o4.md`: `0.28×` wire bytes,
  `0.99×` RSS, but `1.16×` slower E2E wall time).

---

## 8. Inspecting Generated Code & Measuring Honestly

1. **Inspect text output first:** `faber cost <path>`, `faber emit -t lir|llvm|isa|rust <file>`
   (with `--asm` on `isa`/`llvm`).
2. **Counters vs wall time:** `faber run --device <gpu> --stats` reports
   `gpu_launch_count`, `cpu_launch_count`, `launch_count`, `command_submit_count`,
   `blocking_wait_count`, and `blocking_wait_ns`. Take speed ratios from
   **unmetered** runs (`--stats` alters launch-bound timing).
3. **Paired, interleaved, fresh processes:** Alternate A/B order, record
   load/power, pass `--no-ir-cache` for cold builds, measure slopes across
   sizes, and probe `2ᵏ − 1`, `2ᵏ`, `2ᵏ + 1`. Use `faber perf corpus/bench`,
   `faber perf corpus/bench-gpu`, and `faber perf --compare <base> <cand>`.
4. **Fault determinism:** Escaping lane faults report the lowest failing lane's
   first throw identically across thread counts (`return thread` is `E1037`).

### Checked corpus exemplars

- `corpus/reference/modifier/arena/arena.fab` — scoped `arena` function & method.
- `corpus/reference/concept/performance-computed-index/performance-computed-index.fab` — computed index vs direct binder.
- `corpus/reference/concept/performance-helper-hot-loop/performance-helper-hot-loop.fab` — helper call vs inline body.
- `corpus/reference/concept/performance-sized-list/performance-sized-list.fab` — dynamic vs sized append-built lists.
- `corpus/reference/concept/performance-host-thread-kernel/performance-host-thread-kernel.fab` — sequential host vs host-thread vs lane kernel.
- `corpus/reference/concept/performance-fast-forms/performance.fab` — direct range & lane-kernel reference.
- `corpus/behavior/thread-loop/host-list-copy/main.fab`, `corpus/reference/concept/host-lane-launch/direct-index.fab` — host lane copies & launches.
- `corpus/device/c4-shift-view-whole-tensor/src/main.fab`, `corpus/device/companion-transpose-stages` — stencils & folded transposes.

See also: `SKILL.md`, `references/idioms.md`, `references/patterns.md`.
