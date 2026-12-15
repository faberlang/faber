# Perf attribution: 2026-12-01 proof run 46596151486

Range-level attribution only. **No cause is isolated here**: the timing rows were
measured by the operator on the proof timing box and are quoted, not remeasured.
Nothing in this note is a timing receipt; every claim below is reproducible from
the clone with the `git` command printed beside it.

## Run and range

- Proof run: `46596151486`, receipt `perf-7f3819d007-20261201T071027Z.json` against
  baseline `perf-1c13ad768e-20261130T071027Z.json`.
- The issue body's `30df04c4dd` is the proof repository's `headSha`, not a radix
  commit; the radix range resolved from the run is `1c13ad768e..7f3819d007`
  (`faber-v1.27.0` -> `faber-v1.28.0`), 1,641 commits.
- Endpoints (both present, `1c13ad768e` is an ancestor of `7f3819d007`, which is
  contained in `main`):

```
$ git rev-parse 1c13ad768e 7f3819d007
1c13ad768eee77991d8fc79eba8f8cf188a250bd
7f3819d00773a1135ea09df7cc7193fbfb3975a8
$ git merge-base --is-ancestor 1c13ad768e 7f3819d007 && echo ancestor-ok
ancestor-ok
```

## Rows reported by the proof run (>= 5% slower, quoted)

| Case | Column | Base -> head | Step | Spread |
|---|---|---|---|---|
| `bench/bits-xorshift/main.fab` | `clif-jit` | 30.3 -> 33.3 ms | +9.9% | 0.1% |
| `bench/bits-xorshift/main.fab` | `clif-jit@1` | 30.3 -> 33.3 ms | +10.0% | 0.0% |
| `bench/bits-xorshift/main.fab` | `clif-jit@8` | 30.3 -> 33.3 ms | +9.9% | 0.0% |
| `bench/closure-variable-callback/main.fab` | `clif-jit` | 21.3 -> 24.3 ms | +14.1% | 0.3% |
| `bench/closure-variable-callback/main.fab` | `clif-jit@8` | 21.3 -> 24.3 ms | +14.2% | 0.1% |
| `bench/float-accum/main.fab` | `clif-jit` | 33.3 -> 36.3 ms | +9.0% | 6.8% |
| `bench/float-accum/main.fab` | `clif-jit@1` | 33.3 -> 36.4 ms | +9.1% | 8.3% |
| `bench/float-accum/main.fab` | `clif-jit@8` | 33.4 -> 36.3 ms | +8.9% | 6.3% |
| `bench/lanes-small/main.fab` | `clif-jit` | 105.6 -> 228.7 ms | +116.6% | 23.6% |
| `bench/lanes-small/main.fab` | `clif-jit@8` | 165.7 -> 1804.9 ms | +989.4% | 30.1% |

The bench cases themselves live in the public `faberlang/proof` repository
(`corpus/README.md`); this tree holds no copy of them.

## Method

For each case, one scoped history over the path that defines the construct the
case exercises at `HEAD`, then the same scoped diffstat:

```
git log --oneline 1c13ad768e..7f3819d007 -- <path>
git diff --stat  1c13ad768e..7f3819d007 -- <path>
```

**Ranking rule** (fixed in advance so the pick is not arbitrary): keep commits
that change lowering/codegen behavior in that file, drop renames, test-only
commits, and documentation changes, and cap the list at three. Every named
commit below touches a function that still exists at `HEAD`.

## bits-xorshift (+9.9-10.0%, spread <= 0.1%)

Path: `crates/radix-mir-clif/src/lower/wide.rs` (exact-`u64` bit-pattern carrier)
and `crates/radix-mir-clif/src/lower/call.rs` — the shift/xor loop routes a
`u64` word through the wide pattern ABI.

```
$ git log --oneline 1c13ad768e..7f3819d007 -- crates/radix-mir-clif/src/lower/wide.rs
d3b3b015f6 Use English names for internal type identities
33fc52623d clif: keep exact u64 through saturating u64 stores
02982d137a refactor(radix-mir-clif): extract explicit state machines from FunctionLower
4ddca81ee0 Preserve exact u64 shift results through wrapper calls
```

Candidates, in order:

1. `4ddca81ee0` — propagates exact-return facts across direct calls to a fixed
   point and tracks returned shifts through the wide pattern ABI. Mechanism: a
   shift result now stays in the wide `I128` carrier across a wrapper call
   instead of narrowing, adding wide arithmetic on the loop's hot path.
   `HEAD`: `wide.rs:245` `bit_pattern_plan`, `wide.rs:653` `bit_pattern_flow`,
   `call.rs:328` `u64 call result without exact flow`.
2. `33fc52623d` — a followed-on commit that keeps exact `u64` through saturating
   `u64` stores. Same carrier machinery. `HEAD`: `wide.rs:175`
   `u64_store_convert`, `wide.rs:196` `is_u64_carried`.
3. `02982d137a` — the `FunctionLower` state-machine refactor that rewrote the
   same lowering entry points without (per its commit message) changing
   behavior. Listed because it is the only other behavior-adjacent commit in
   the file in the range; a refactor is expected to be neutral and is a weaker
   candidate than 1 and 2.

## closure-variable-callback (+14.1-14.2%, spread <= 0.3%)

Path: `crates/radix-mir-clif/src/lower/call.rs` and
`crates/radix-mir-clif/src/lower/closure.rs` — an indirect call through a
closure value captured in a variable.

```
$ git log --oneline 1c13ad768e..7f3819d007 -- crates/radix-mir-clif/src/lower/closure.rs
02982d137a refactor(radix-mir-clif): extract explicit state machines from FunctionLower
$ git log --oneline 1c13ad768e..7f3819d007 -- crates/radix-mir-clif/src/lower/call.rs
(10 commits: two renames, four test/edge-case commits, `4ddca81ee0` still
listed, and the `02982d137a`/`0038831c56` lowering changes)

Candidates, in order:

1. `02982d137a` — the only non-rename, non-test commit in `closure.rs` and the
   largest single change to `call.rs` in the range; it rewrote the closure
   environment and call lowering into state machines. Mechanism: per-call state
   setup/restore in the indirect-call path.
   `HEAD`: `closure.rs:58` `closure_environment`, `call.rs:441` the callee
   result-slot comment block.
2. `ab0054704e` — `Protect captured reference aliases in readonly closures`
   carries a new readonly (`immutata`) qualifier through types, HIR, and
   lowering and extends the purity checker to readonly closures. It is outside
   the path list above (the only range commit whose subject names closures), so
   it is a weaker candidate than a commit in the file: its own guard is a
   checking-time rule, and no execution cost is shown.
3. `d9e51a441b` — guards unfinished custom tensor edge views in `call.rs`;
   tensor-edge specific, so it should not reach a scalar closure call. Kept in
   the list only because it changes the file the indirect call lowers through.

## float-accum (+8.9-9.1%) — confirmed regression, no in-range float-lowering change

Each column's step **exceeds** its own reported spread: +9.0% vs 6.8%
(`clif-jit`), +9.1% vs 8.3% (`clif-jit@1`), +8.9% vs 6.3% (`clif-jit@8`).
Under the run's counting rule (a change counts at 5% and beyond the samples'
spread) all three columns count; this case is **not** spread-absorbed and is
not downgraded. An earlier draft of this note read the rows backwards and
called the case noise; that verdict is withdrawn.

The bench source is recoverable at the base endpoint (it left this tree with
`2bae7c31af`, which migrated the proof workloads):

```
$ git show 1c13ad768e:corpus/bench/float-accum/main.fab | sed -n '8,18p'
main {
    mut float acc ← 1.0
    mut float f ← 0.5

    for inclusive 6000000 let i {
        f ← f * 1.0000001 + 0.0000001
        acc ← acc + f
    }

    print acc
}
```

Two plain `mut float` locals, one counted `for inclusive` loop, one multiply,
one add, and two local stores per iteration — the loop lowers through
`crates/radix-mir-clif/src/lower/arith.rs` and the local-store path in
`crates/radix-mir-clif/src/lower/store.rs`. Scoped history over the first:

```
$ git log --oneline 1c13ad768e..7f3819d007 -- crates/radix-mir-clif/src/lower/arith.rs
d3b3b015f6 Use English names for internal type identities
f6fd3b2eae Lower checked tensor square roots on clif-jit
1fd8a2cdf1 Check byte-view indices against the view window
02982d137a refactor(radix-mir-clif): extract explicit state machines from FunctionLower
3bae05e920 Add first-class scalar complex<T> type and cf32/cf64 sugar
```

No commit in the range changes scalar float add/mul lowering itself; the
non-refactor entries above are a rename, a tensor square-root lowering
(`f6fd3b2eae`), a byte-view index check (`1fd8a2cdf1`), and a complex-scalar-type
introduction (`3bae05e920`). The only in-range commit adding per-store work for
floats is `7da2567ad2` (saturating clamps), and it is **excluded**: its new
code fires only for `FloatPolicy::Saturating` stores (the clamp arm in
`apply_float_conversion_policy`, `crates/radix-mir-clif/src/lower/store.rs:1129`,
guarded by `Num::PolicyFloat` at `:1109`), while the bench stores plain
`mut float`, which takes the unchanged path.

Remaining candidate (first by elimination — no float-path commit exists in
the range — and weak by kind, a refactor claiming neutrality):

1. `02982d137a` — the `FunctionLower` state-machine refactor. Its own diffs in
   `arith.rs` and `store.rs` are mechanical (`self.arena.expect(..)` ->
   `self.abi.arena()`, optional-read state), but per its message it also merged
   the parallel `slot`/`slot_tys` and `values`/`value_tys` tables into
   `SlotStorage<Var>`/`FunctionCfg` — the machinery every local store lowers
   through, and this loop performs two local stores per iteration. If this
   commit is the cause, the cost enters through the shared slot/frame path
   (`crates/radix-mir-clif/src/lower.rs`, `lower/frame.rs`, `lower/slots.rs`),
   not the float ops. `HEAD`: `state.rs:325` `SlotStorage<Var>`,
   `slots.rs:146` `slot`.

Shared signal: the step (+8.9-9.1%) sits next to bits-xorshift's +9.9-10.0%
(spread <= 0.1%), and both cases are tight `for inclusive` scalar loops. The
u64-carrier candidates ranked for bits-xorshift cannot reach this case
(`wide.rs` carries exact `u64` only; no float in it), so either the two steps
share one scalar-loop/slot cause (`02982d137a`) or they are two separate
causes that happen to land near 10%. Confirm by walking the two release
binaries on the timing box; if the steps move together, bisect the shared
slot/frame machinery, not the float path.

## lanes-small (+116.6% `clif-jit`, +989.4% `clif-jit@8`)

The host lane-launch path has **zero commits in the range**:

```
$ git log --oneline 1c13ad768e..7f3819d007 -- runtime/rust/src/lane_launch.rs | wc -l
0
$ git log --oneline 1c13ad768e..7f3819d007 -- crates/radix-runtime-contract/src/host_chunks.rs | wc -l
0
```

So the range contains no candidate in the launch shape this case exercises
(`runtime/rust/src/lane_launch.rs:54` `host_pool`, `:69` `run_host`, constants
`HOST_GRAIN_NS`/`HOST_FIRST_CHECKPOINT_LANES`/`HOST_CHUNKS_PER_WORKER` at
`:49-51`, mirrored by `GRAIN`/`FIRST_CHECKPOINT_LANES`/`CHUNKS_PER_WORKER` at
`crates/radix-runtime-contract/src/host_chunks.rs:7-11`). The spread is also
large (23.6% and 30.1%), and the `@8` explosion is consistent with a host
worker-pool interaction that this tree's history does not explain.

Nearest lane-related history, for a bisect to start from (not causes):
`9d227c1787` folds CPU KIR lane parameters into a constants block,
`2a8a0d4daf` constructs host partitions without step counts — both in the
KIR/device lowering path, which the `clif-jit` host lane launch does not use.
A bisect inside the follow-up issue, on the timing box, is the only way to
narrow this one.

## Optional operator walk

The attribution needs two prebuilt release binaries and a proof checkout, so it
is an operator/timing-box action, not part of this job:

```
scripta/perf-ab \
  --faber v1.27.0=<faber-v1.27.0 darwin-aarch64> \
  --faber v1.28.0=<faber-v1.28.0 darwin-aarch64> \
  --suite <proof checkout root> \
  --cases bench/bits-xorshift/main.fab,bench/closure-variable-callback/main.fab,bench/float-accum/main.fab,bench/lanes-small/main.fab \
  --out target/perf-ab
```

The checkout shape is unverified. Try the pairing above if the proof root has
`corpus.toml`; alternatively use `--suite <proof>/bench` with ids
`bits-xorshift/main.fab,closure-variable-callback/main.fab,float-accum/main.fab,lanes-small/main.fab`.
These are candidate pairings, not verified commands. Preflight requires a
`corpus.toml`, existing entries and no `case.toml` with a top-level `perf` key;
it names a rejecting manifest because scenario routing ignores `--case`.
Neither or both pairings may pass: inspect the checkout and corpus ids rather
than assuming preflight selects one. Malformed or unreadable manifests and
non-hidden directory symlinks are also refused for safety. The default
`corpus/bench` no longer exists in this tree; specify an external suite.
Phase columns for v1.27.0 print `-` because that binary predates
`--stats-file`; the v1.28.0 phases cannot attribute the step.

## Per-cause issue drafts

File after the operator walk confirms the steps. These are case-based drafts,
not established distinct causes; combine them if a bisect identifies a shared
cause. The table above contains all affected columns and spreads. Use the
release range `1c13ad768e..7f3819d007`; the proof head SHA is not its endpoint.

### clif-jit: investigate bits-xorshift slowdown

Suggested labels: `perf`, `regression`.

> `clif-jit` 30.3 → 33.3 ms (+9.9%, spread 0.1%); `clif-jit@1`
> 30.3 → 33.3 ms (+10.0%, spread 0.0%); `clif-jit@8` 30.3 → 33.3 ms
> (+9.9%, spread 0.0%).

Reproduce on the timing box using the walk above. Start investigating
`4ddca81ee0` (exact u64 carrier) and `02982d137a` (lowering refactor),
not established causes:

```
git log --oneline 1c13ad768e..7f3819d007 -- crates/radix-mir-clif/src/lower/wide.rs
git show --stat 4ddca81ee0 02982d137a
```

### clif-jit: investigate closure-variable-callback slowdown

Suggested labels: `perf`, `regression`.

> `clif-jit` 21.3 → 24.3 ms (+14.1%, spread 0.3%); `clif-jit@8`
> 21.3 → 24.3 ms (+14.2%, spread 0.1%).

Confirm with the operator walk and bisect from the release endpoints. Inspect
`02982d137a` as a hypothesis for closure/call lowering:

```
git log --oneline 1c13ad768e..7f3819d007 -- crates/radix-mir-clif/src/lower/closure.rs crates/radix-mir-clif/src/lower/call.rs
git show --stat 02982d137a
```

### clif-jit: investigate float-accum slowdown

Suggested labels: `perf`, `regression`.

> `clif-jit` 33.3 → 36.3 ms (+9.0%, spread 6.8%); `clif-jit@1`
> 33.3 → 36.4 ms (+9.1%, spread 8.3%); `clif-jit@8` 33.4 → 36.3 ms
> (+8.9%, spread 6.3%).

Each reported step exceeds its spread; do not discard as noise on these
numbers. Confirm locally and investigate shared slot/frame candidate
`02982d137a`, not a proven float-lowering cause:

```
git log --oneline 1c13ad768e..7f3819d007 -- crates/radix-mir-clif/src/lower/arith.rs crates/radix-mir-clif/src/lower/store.rs
git show --stat 02982d137a
```

### clif-jit: investigate lanes-small scaling regression

Suggested labels: `perf`, `regression`.

> `clif-jit` 105.6 → 228.7 ms (+116.6%, spread 23.6%); `clif-jit@8`
> 165.7 → 1804.9 ms (+989.4%, spread 30.1%).

Confirm and bisect on the timing box with prebuilt binaries. No commit in the
range touches either lane-launch path below; no cause is isolated:

```
git log --oneline 1c13ad768e..7f3819d007 -- runtime/rust/src/lane_launch.rs crates/radix-runtime-contract/src/host_chunks.rs
```
