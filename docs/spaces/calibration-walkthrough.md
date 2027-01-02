# Space Optimization Calibration Walkthrough

Whole-space extrema (`⊓`, `⊔`, `reduce via min`, `reduce via max`,
`reduce via argmin`, `reduce via argmax`) preserve exact source semantics over
cartesian spaces. When an objective decomposes into at most degree-2 factor
tables with proven arithmetic bounds, the compiler lowers the reduction into
factored table preparation and prefix-bounded search while falling back cleanly
to ordinary direct execution whenever algebraic legality, numeric proof, or
resource budgets do not hold.

## 1. Writing an ordinary calibration reduction

[docs/spaces/calibration.fab](calibration.fab) declares six self-contained
examples on synthetic integer data:

- **`Dials` (`[3, 3, 2]` = 18 points):** `a ∈ [0, 1, 2]`, `b ∈ [0, 1, 3]`,
  `c ∈ [0, 2]` with score
  `(a + b + c - 4)^2 + (2 * a - b + 2 * c - 1)^2`. Both `(0, 3, 2)` and
  `(2, 3, 0)` score `1`.
- **`DialsHole` (`[3, 3, 2]` minus `(0, 3, 2)`):** applies
  `without a ≡ 0 and b ≡ 3 and c ≡ 2` to exclude the earliest minimum.
- **`ExtendedDials` (`[4, 3, 2]` = 24 points):** appends `a = 9`
  (`a ∈ [0, 1, 2, 9]`) to demonstrate prefix pruning without modifying the
  declared space or its legal members.
- **Weak-bound control (`ExtendedDials`, constant `7`):** evaluates
  `p.a - p.a + 7`, where every prefix lower bound equals the incumbent.
- **`CalibrationGrid` (`[12, 5, 4]` = 240 points):** evaluates a repeated
  two-row quadratic residual (`∑ from 0 ‥ 8`) against synthetic target vectors
  `t1` and `t2`, admitted on host as `bounded` with `split_depth = 1`.
- **Unsupported safe declines:** `p.a * p.b * p.c` on `Dials` (degree-3
  interaction) and `12 / p.x + p.y * p.y` on `GuardedDiv` (`without x ≡ 0`).

Running the file on Cranelift JIT produces identical results under normal and
`--deterministic` execution:

```sh
faber check --library-home native --deny W0046 docs/spaces/calibration.fab
faber run --target clif-jit docs/spaces/calibration.fab
faber run --target clif-jit --deterministic docs/spaces/calibration.fab
```

Observed stdout:

```text
dials min=1 argmin=(0,3,2) ord=5
dials_hole argmin=(2,3,0) ord=15
extended_dials score=1 argmin=(0,3,2) ord=5
weak_bound score=7 argmin=(0,0,0) ord=0
two_row t1 min=4 argmin=(5,2,3) ord=111
two_row t2 min=4 argmin=(10,3,3) ord=215
declines cubic=0 guarded_div_min=4 argmin=(4,1) ord=4
```

## 2. How exact optimization works (semantics first)

### Original declaration-order ties and masks

Every cartesian space orders points row-major by axis declaration order and
axis-member order. On `Dials`, `a` is outer (`[0, 1, 2]`), `b` is middle
(`[0, 1, 3]`), and `c` is inner (`[0, 2]`):

- `(0, 3, 2)` sits at coordinate indices `[0, 2, 1]`, ordinal `0*6 + 2*2 + 1 = 5`.
- `(2, 3, 0)` sits at coordinate indices `[2, 2, 0]`, ordinal `2*6 + 2*2 + 0 = 16`.

Because tie-breaking selects the smallest legal declaration ordinal,
`argmin` on `Dials` returns `(0, 3, 2)` (`ord = 5`) and beats `(2, 3, 0)`
(`ord = 16`). Filtering with `without` removes excluded points from the legal
domain while preserving relative declaration order: in `DialsHole`, removing
ordinal `5` (`(0, 3, 2)`) shifts `(2, 3, 0)` from ordinal `16` to `15`, and
`DialsHole.ordinal` reports `15`.

### Factor table size

Any degree-2 polynomial over axes `A_0, ..., A_{r-1}` decomposes into one
constant term, per-axis unary tables, and upper-triangular pair tables. Total
table cells equal:

```text
1 + sum(|A_i|) + sum_{i < j}(|A_i| * |A_j|)
```

For `Dials` with extents `[3, 3, 2]`:

```text
1 + (3 + 3 + 2) + (3*3 + 3*2 + 3*2) = 1 + 8 + 21 = 30 cells
```

At 8 bytes per `i64` cell, the dense factor layout occupies `240` bytes.

### Lower-bound inequality on `ExtendedDials` (`a = 9`)

Expanding `(a + b + c - 4)^2 + (2a - b + 2c - 1)^2` yields:

- `Const = 17`
- `U_a(a) = 5*a^2 - 12*a`
- `U_b(b) = 2*b^2 - 6*b`, `U_c(c) = 5*c^2 - 12*c`
- `P_{a,b}(a, b) = -2*a*b`, `P_{a,c}(a, c) = 10*a*c`, `P_{b,c}(b, c) = -2*b*c`

At `split_depth = 1`, prefix `a = 0` finds incumbent `1` at `(0, 3, 2)`
(`ord = 5`). Before scoring the 6 points with prefix `a = 9`, the prefix bound
sums the fixed prefix contribution and the exact axis-by-axis minima over the
remaining suffix axes (including precomputed pair row minima `min_c P_{b,c}`):

- `Const = 17`
- `U_a(9) = 5*81 - 12*9 = 297`
- `min_{b ∈ [0,1,3]} (U_b(b) + P_{a,b}(9, b) + min_{c ∈ [0,2]} P_{b,c}(b, c))`
  `= min(0, -4 - 18 - 4, 0 - 54 - 12) = -66`
- `min_{c ∈ [0,2]} (U_c(c) + P_{a,c}(9, c)) = min(0, -4 + 180) = 0`

Summing those terms gives lower bound `17 + 297 - 66 + 0 = 248`. Because
`248 > 1`, no point in the `a = 9` suffix can improve `min`, certifying the
exclusion of all 6 points (`ord = 18..23`) for this objective. Every `a = 9`
point remains a legal member of `ExtendedDials`: a different objective (such as
`max`, or a different target) or a weaker bound still evaluates those points
normally.

### Weak-bound counterexample

On `weak_bound_argmin` (`p.a - p.a + 7`), every point scores `7`, so the
prefix bound is `7` at every prefix. Because elimination requires a strict
inequality (`bound > incumbent` for `min`), `7 <= 7` retains every prefix:
all `24` points are scored, `0` are excluded, and earliest `(0, 0, 0)` at
`ord = 0` wins.

## 3. Inspecting plans before running (`faber cost`)

`faber cost` inspects space-optimization lowering plans statically from analyzed
source without compiling or executing kernels:

```sh
faber cost docs/spaces/calibration.fab
faber cost --json docs/spaces/calibration.fab
```

Excerpt from `faber cost docs/spaces/calibration.fab`:

```text
space optimizations:
  calibration_repeated_argmin ... op=argmin space=CalibrationGrid rank=3 extents=[12, 5, 4] capacity=240 deps=[a, b, c] captured=4
    compile-time: algebraic=legal(row-sum, terms=1/3/3, layout_cells=150, layout_bytes=1200) numeric=proven(cell=i64, acc=i64, preflight=true) cost=economic(direct=44160, factored=23370, est_bytes=1240, budget_bytes=1048576) route=bounded split_depth=1
    runtime: pending_guards=input-range-preflight(tensors=4, row_extent=8), bounded-pilot-dense-switch(pilot_prefixes=4) selectivity=unmeasured (compile-time inspection; pruning depends on runtime inputs)
  cubic_decline_min ... op=min space=Dials rank=3 extents=[3, 3, 2] capacity=18 deps=[a, b, c] captured=0
    compile-time: algebraic=declined(unsupported-higher-order-product, expr=binary-mul (polynomial degree > 2 (2 + 1)), ...) numeric=not-evaluated cost=not-evaluated route=direct decline=unsupported-higher-order-product detail="polynomial degree > 2 (2 + 1)"
    runtime: pending_guards=none selectivity=unmeasured (compile-time inspection; pruning depends on runtime inputs)
  dials_argmin ... op=argmin space=Dials rank=3 extents=[3, 3, 2] capacity=18 deps=[a, b, c] captured=0
    compile-time: algebraic=legal(scalar, terms=1/3/3, layout_cells=30, layout_bytes=240) numeric=proven(cell=i64, acc=i64, preflight=false) cost=uneconomic(direct=252, factored=909, est_bytes=240, budget_bytes=1048576) route=direct decline=uneconomic detail="factored work (909) did not beat direct work (252) by 25% margin"
    runtime: pending_guards=none selectivity=unmeasured (compile-time inspection; pruning depends on runtime inputs)
  guarded_div_argmin ... op=argmin space=GuardedDiv rank=2 extents=[4, 2] capacity=8 deps=[x, y] captured=0
    compile-time: algebraic=declined(unproven-trap, expr=binary-div (trap guarded only by domain mask; cannot speculate over holes), ...) numeric=not-evaluated cost=not-evaluated route=direct decline=unproven-trap detail="trap guarded only by domain mask; cannot speculate over holes"
    runtime: pending_guards=none selectivity=unmeasured (compile-time inspection; pruning depends on runtime inputs)
```

Each site keeps five inspection dimensions strictly separate:

1. **Algebraic eligibility:** whether the expression factors (`scalar`,
   `row-sum`, `float-quadratic`) or declines (`unsupported-higher-order-product`,
   `unproven-trap`, `empty-domain`, etc.), alongside the 30-cell layout for
   `Dials`.
2. **Numeric proof:** proven cell and accumulator widths plus whether runtime
   argument bounds need preflighting (`preflight=true` for captured tensors).
3. **Cost and memory-budget decision:** estimated work (`economic`,
   `uneconomic`) and peak buffer footprint against the memory budget
   (`1,048,576` bytes by default). Notice `dials_argmin` is algebraically legal
   and numerically proven, yet selects `direct` because factored overhead
   exceeds direct work on 18 points.
4. **Pending runtime guards:** `input-range-preflight` and
   `bounded-pilot-dense-switch` only resolve when runtime arguments and data
   arrive.
5. **Unmeasured selectivity:** compile-time inspection always reports
   `selectivity=unmeasured (compile-time inspection; pruning depends on runtime inputs)`
   and never predicts runtime pruning rates.

## 4. Reproducible differential and measured evidence

All results below were captured at compiler revision `609446521` (`main`).

### Verification commands

```sh
faber corpus run corpus/reference --target clif-jit --filter space-opt-7-4
faber corpus run corpus/reference --target clif-jit --filter space-opt-7-3
faber corpus run corpus/device --target clif-jit --device cpu --filter space-opt-6-8
cargo test --locked -p faber-device-tests --test device_suite space_opt_7_4 -- --nocapture
cargo test --locked -p faber-device-tests --test device_suite space_opt_7_3 -- --nocapture
```

All three corpus checks ([corpus/reference/concept/space-opt-7-4/space-opt-7-4.fab](../../corpus/reference/concept/space-opt-7-4/space-opt-7-4.fab),
[corpus/reference/concept/space-opt-7-3/space-opt-7-3.fab](../../corpus/reference/concept/space-opt-7-3/space-opt-7-3.fab),
and [corpus/device/space-opt-6-8](../../corpus/device/space-opt-6-8/src/main.fab))
passed (`1 passed, 0 failed` each), and both `device_suite` filters passed
without skipped assertions.

### Cross-route differential summary (`space_opt_7_3`)

`space_opt_7_3` reconciles 36 rows across host and device backends (with
host float controls verified separately in
[corpus/reference/concept/space-opt-7-3/space-opt-7-3.fab](../../corpus/reference/concept/space-opt-7-3/space-opt-7-3.fab)
and [corpus/reference/concept/space-opt-5-5/space-opt-5-5.fab](../../corpus/reference/concept/space-opt-5-5/space-opt-5-5.fab)):

| Control group | Routes & tiers verified | Winner / invariant |
| --- | --- | --- |
| `rank1_7`, `rank2_5x4`, `rank4_3x2x3x2` | `DirectHost` (`HostClif`), `DenseDevice` (`CpuKir`), `BoundedDevice` (`CpuKir`; `rank2`/`rank4` only, as rank-1 has no prefix split) | Exact score/ord parity; `rank4` `BoundedDevice` scores `24`, excludes `12` (`664 B`) |
| `rank3_dials_good`, `rank3_reordered_9201`, `rank3_weak_bound` | `DirectHost` (`HostClif`), `DenseDevice` (`CpuKir`), `BoundedDevice` (`CpuKir`) | `ext_dials` scores `18`, excludes `6`; `weak_bound` scores `24`, excludes `0` (`ord = 0`) |
| `rank3_hole_no_ord10`, `rank3_empty_fallback` | `DirectHost` (`HostClif`), `DenseDevice` (`CpuKir`), `BoundedDevice` (`CpuKir`) | Hole promotes `ord = 17` (`23` scored); empty returns fallback `-999` |
| `rr_targets_5_1`, `rr_targets_9_1` | Same compiled `CpuKir` binary across input change | Winner updates `ord = 9` (`score = 18`) -> `ord = 11` (`score = 82`) |
| `uneven_195_tight_tile`, `uneven_195_budget_dense`, `space_opt_6_8_16B_ord` | `BoundedDevice`, `DenseDevice`, `OrdinaryDevice` (`CpuKir`) | Tight budget shrinks tile (`120` scored / `75` excl, `1688 B`), then `DenseDevice` (`1288 B`), then 16 B ordinary `grid_reduce` (`0 B` table) |
| `rank4_3x2x3x2` (Metal), `space_opt_6_8_metal` | `MetalEmissionOnly` vs `MetalHardware` | MSL emits `prefix_bounds` + `suffix_partials` (`376 B`); physical Metal executes [corpus/device/space-opt-6-8](../../corpus/device/space-opt-6-8/src/main.fab) (`gpu_launch_count > 0`, `cpu_launch_count = 0`; hosts without physical Metal report `Skipped` rather than a hardware pass) |

### Measured work, coverage, and timing breakdown (`space_opt_7_4`)

Output from `cargo test --locked -p faber-device-tests --test device_suite space_opt_7_4 -- --nocapture`,
reporting direct/dense evaluations separately from bounded coverage
(`uniquely_scored_points`, `certified_exclusions`, `static_holes`), separating
`prep_ns`, `synchronized_search_ns`, and `replay_ns`, and verifying exact
domain partitioning via `reconcile_small_domain_coverage`:

| Case | Route | Tier | Score | Ord | Scored | Excl | Holes | Prep (ns) | Search (ns) | Replay (ns) | Peak memory (B) | Sync / Readback |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ext_dials_24` | `DirectHost` | `HostClif` | 1 | 5 | 24 | 0 | 0 | 0 | 538,459 | 0 | 0 | 0 / 0 |
| `ext_dials_24` | `DenseDevice` | `CpuKir` | 1 | 5 | 24 | 0 | 0 | 111,917 | 11,084 | 0 | 448 | 1 / 1 |
| `ext_dials_24` | `BoundedDevice` | `CpuKir` | 1 | 5 | 18 | 6 | 0 | 19,042 | 321,250 | 0 | 736 | 1 / 2 |
| `weak_dials_24` | `DirectHost` | `HostClif` | 7 | 0 | 24 | 0 | 0 | 0 | 12,125 | 0 | 0 | 0 / 0 |
| `weak_dials_24` | `DenseDevice` | `CpuKir` | 7 | 0 | 24 | 0 | 0 | 10,417 | 8,500 | 0 | 168 | 1 / 1 |
| `weak_dials_24` | `BoundedDevice` | `CpuKir` | 7 | 0 | 24 | 0 | 0 | 13,708 | 327,917 | 0 | 432 | 1 / 2 |
| `two_row_512` | `DirectHost` | `HostClif` | 0 | 2 | 512 | 0 | 0 | 0 | 1,708,917 | 0 | 0 | 0 / 0 |
| `two_row_512` | `DenseDevice` | `CpuKir` | 0 | 2 | 512 | 0 | 0 | 17,958 | 16,166 | 0 | 2,216 | 1 / 1 |
| `two_row_512` | `BoundedDevice` | `CpuKir` | 0 | 2 | 128 | 384 | 0 | 23,708 | 96,834 | 0 | 2,800 | 1 / 2 |
| `two_row_512` | `BoundedUninst` | `CpuKir` | 0 | 2 | - | - | 0 | 0 | 103,417 | 0 | 2,712 | 1 / 1 |

On `two_row_512` (`[16, 8, 4]` = 512 points), the uninstrumented control
(`enable_work_counters = false`) runs as a single unsynchronized dispatch
(`sync = 1`, `readback = 1`, so its combined wall time is recorded under
`Search (ns)` with `Prep (ns) = 0`), allocates `2,712` bytes (removing the
`88`-byte work-counter buffer from the `2,800`-byte instrumented run), and
emits no per-grid work log. Note that eliminated candidates are
`certified_exclusions` rather than direct evaluations, and device hardware
timing depends on problem scale, work-counter overhead, and target
characteristics rather than a universal speedup guarantee.

## 5. Explicit unsupported cases and current limits

- **Unsupported expressions and traps:** Higher-order axis products
  (`p.a * p.b * p.c`), non-polynomial/opaque calls, and partial operations
  guarded only by a space mask (`12 / p.x` behind `without x ≡ 0`, which
  could trap if evaluated speculatively across factor tables) decline cleanly to
  ordinary `direct` evaluation.
- **Floating-point limits:** `FloatRefined` runs on host (`HostClif`) only,
  admitting finite dyadic quadratic forms proven exact in source evaluation
  order with outward-rounded fixed-point enclosures and direct replay of
  ambiguous candidates ([corpus/reference/concept/space-opt-5-5/space-opt-5-5.fab](../../corpus/reference/concept/space-opt-5-5/space-opt-5-5.fab)).
  Non-dyadic literals, out-of-range values, and narrow `f32` intermediate
  stores decline to `direct`. Device floating-point space optimization is
  currently deferred.
- **Device limits:** Staged device optimization (`BoundedTiled` /
  `DenseFactored`) covers proven integer factor plans under an explicit buffer
  budget on CPU KIR and Metal. Tighter budgets step down cleanly from
  `BoundedTiled` to `DenseFactored` to ordinary device `grid_reduce` without
  silently falling back to host CPU scoring.
