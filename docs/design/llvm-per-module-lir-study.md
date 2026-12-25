# Phase 4d Study: Whole-Program `HostLirCache` vs Per-Module LIR Lowering

- **Tracking:** `#2447` (Part of `#2390`, Phase 4 of `#2385`)
- **Normative gate:** [`llvm-incremental-thinlto.md`](llvm-incremental-thinlto.md) §3.2–§3.3
- **Related studies:** [`ir-cache-per-function-experiment-u.md`](ir-cache-per-function-experiment-u.md) (`#736`), [`bfab-production-decision-o4.md`](bfab-production-decision-o4.md) (`#621`)
- **Verdict:** **`NO-GO`** on extending `crates/radix-program/src/ir_cache/host_lir.rs` to per-module LIR units ahead of higher-ROI bottlenecks.
- **BFAB v1 (§3.3) decision:** **Keep canonical text LIR (`+++ sexp lir`, `(format 1)`) as default.** Do not promote BFAB v1 prematurely.
- **Production compiler/cache changes:** **None.** This PR adds only this study and the reproducible pure-Faber harness [`emitters/llvm/tests/bench_per_module_lir.fab`](../../emitters/llvm/tests/bench_per_module_lir.fab).

---

## 1. Environment & Reproduction

| Field | Value |
| --- | --- |
| Platform / target triple | `aarch64-apple-darwin` (macOS, Apple Silicon) |
| Compiler binary | Release `faber 1.43.0` (`cargo build --locked --release -p faber --features lir`) |
| Emitter plugin binary | Compiled native `faber-emit-llvm` (`faber build --release --library-home native -t clif -o <tmp> emitters/llvm`) |
| LLVM / LLD toolchain | Homebrew Clang `23.1.5` & Homebrew LLD `23.1.5` (`ld64.lld`) |
| Optimization / ThinLTO | `[target.llvm] opt = "O3"`, `thinlto = true`, `cgu_count = 4` (single-file) / `8` (multi-module), default `balanced` partition policy |
| Note on `--release` | `faber build --release -t llvm` currently forces `llvm_effective_opt = "O2"` (`crates/faber/src/commands/emitter_plugin.rs:2770`); benchmarks omit `--release` on the workload build so `[target.llvm] opt = "O3"` is honored directly |
| Harness | [`emitters/llvm/tests/bench_per_module_lir.fab`](../../emitters/llvm/tests/bench_per_module_lir.fab) |
| Repeats | Quiet median of `5` warm 1-body-edit iterations after a cold build warms `V2Store` (`heads/lir.json`, `llvm-fragments/`, `llvm-thinlto-cache/`) |

### Reproduction Command

```sh
cargo build --locked --release -p faber --features lir
fsh --library-home native emitters/llvm/tests/bench_per_module_lir.fab \
  --faber target/release/faber \
  --runs 5 \
  --out-json bench-2447.json
```

The harness compiles `emitters/llvm` into a temporary native `faber-emit-llvm` binary, wraps both the parent `faber build -t llvm` invocation and the child `faber-emit-llvm emit` invocation with a small `CLOCK_MONOTONIC` C shim so `e2e = pre_child + child + post_child` shares one clock origin, compiles a native `decode_probe` binary importing `norma:lir/decode` and `norma:lir/validate` to measure stage (iv) directly, records `FABER_PHASE_COUNTS_PATH`, and cleans up all temporary directories via `fs.remove_tree`.

*(Because `faber build -t llvm` spawns `faber emit -t lir --internal-lir-canonical` as a subprocess while removing `FABER_PHASE_COUNTS_PATH` at `emitter_plugin.rs:453`, the harness separately runs `faber check` and `faber emit -t lir --internal-lir-canonical` with and without `--no-ir-cache` to isolate parent stages and measure `HostLirCache` miss/publish overhead.)*

---

## 2. Workloads & the Live `norma:lir` `262,144`-Node Ceiling

Before full-suite measurements ran, we encountered a **hard schema ceiling** in `native/norma/src/lir/types.fab:137-138`:

```faber
fn default_limits() → LirLimits {
    return LirLimits { wire ← sexp.Limits { bytes ← 16777216, nodes ← 262144, children ← 262144, atom_bytes ← 65536, depth ← 128 } }
}
```

Realistic `signed` helper bodies expand heavily in canonical `+++ sexp lir` because exact integer arithmetic introduces `i128` overflow checks and multi-block control flow:

| Helper Shape (1 function) | Canonical `.lir` Bytes | `(` List Nodes | Approx Total S-expr Nodes | Basic Blocks | `i128` Mentions |
| --- | ---: | ---: | ---: | ---: | ---: |
| `wrapping<i64>` 1-op (`acc ↤ acc + bias`) | 1,208 B | 88 | ~256 | 1 | 0 |
| `signed` 1-op (`return x + bias`) | 1,529 B | 109 | ~314 | 3 | 8 |
| `wrapping<i64>` 5-op chain | 3,418 B | 259 | ~747 | 1 | 0 |
| `signed` 3-line (`a`, `b`, `return b - a`) | 5,222 B | 380 | — | 9 | 35 |
| `signed` 4-iter loop + `if/else` + `%` | 10,852 B | 787 | — | 19 | 63 |

A 300-function single-file `signed` loop workload (`4,510` LOC) emitted **`3,786,888` B (~`784,172` S-expression nodes — `2.99×` the `262,144`-node limit)** from `faber emit -t lir --internal-lir-canonical` (`rc=0`), and `faber-emit-llvm` refused it fail-closed with `[schema] node limit exceeded [limit-exceeded]` (`rc=65`).

To measure real end-to-end `faber build -t llvm` + `faber-emit-llvm` + `clang -O3 -flto=thin` + `ld64.lld` **with zero compiler or limit edits**, the benchmark harness uses clean `wrapping<i64>` 1-op helper functions sized to fit within `norma:lir`'s live `262,144`-node limit across all three required workload classes:

| Workload | Class | Modules | LIR Functions | Source LOC (harness) | `K` (CGUs) | Canonical `.lir` (B) | Compact `.lir` (B) | `zlib-1` (B) | Approx Nodes | Limit Margin (`262,144`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wasm_scale` | Single-file (300-fn) | 1 | 308 | 2,411 | 4 | 783,970 | 631,881 | 64,296 | ~160,781 | 61.3% used |
| `pkg_500` | Single-file (500-fn, Exp. U scale) | 1 | 508 | 4,011 | 4 | 1,270,202 | 1,029,313 | 99,886 | ~260,981 | 99.6% used |
| `m36` | Medium multi-module | 36 | 393 | 3,301 | 8 | 879,861 | 704,312 | 41,643 | ~184,466 | 70.4% used |
| `m80` | Large multi-module | 80 | 561 | 4,909 | 8 | 1,225,281 | 982,980 | 53,299 | ~258,146 | 98.5% used |
| *`rich_wasm_scale` (emit-only)* | *Single-file `signed` loop* | *1* | *300+* | *4,510* | *—* | *3,786,888* | *—* | *—* | *~784,172* | ***REFUSED (`2.99×`)*** |

*(For reference, the real single-file `emitters/wasm/src/emit.fab` is `5,765` LOC on this branch.)*

---

## 3. Raw Median-of-5 Results

### 3.1 Real `faber build -t llvm` (`-O3` ThinLTO, Cold vs Warm 1-Body-Edit)

All warm iterations toggled one leaf constant (`1717 ↔ 1817`) without changing signatures or instruction counts, verified changed executable stdout on edit 0, and confirmed `V2Store` CGU fragment reuse (`K - 1` of `K` hits).

| Workload | Cold E2E (ms) | Warm E2E (ms) | `pre_child` (ms, %) | `child` `faber-emit-llvm` (ms, %) | `post_child` (ms, %) | `preflight_modules` / `skipped` | `prepare_subprocesses` | `llvm-fragments` Reused / Total | `lto_cache` Entries |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `wasm_scale` | 1,916.3 | **1,640.0** | 413.9 (25.2%) | 794.8 (48.5%) | 436.9 (26.6%) | 1 / 0 | 1 | **3 / 4** | 7 |
| `pkg_500` | 2,794.5 | **2,464.2** | 617.7 (25.1%) | 1,397.3 (56.7%) | 504.1 (20.5%) | 1 / 0 | 1 | **3 / 4** | 7 |
| `m36` | 2,672.6 | **2,082.0** | 767.8 (36.9%) | 743.4 (35.7%) | 602.4 (28.9%) | 36 / 0 | 1 | **7 / 8** | 11 |
| `m80` | 3,555.2 | **2,636.1** | 1,099.8 (41.7%) | 958.4 (36.4%) | 599.2 (22.7%) | 80 / 0 | 1 | **7 / 8** | 11 |

### 3.2 Stage-by-Stage Wall-Time Breakdown (Stages (i)–(vi))

All timings are median-of-5 milliseconds (`%` of that workload's warm E2E wall time):

| Stage | `wasm_scale` (`1` mod, `K=4`) | `pkg_500` (`1` mod, `K=4`) | `m36` (`36` mods, `K=8`) | `m80` (`80` mods, `K=8`) |
| --- | ---: | ---: | ---: | ---: |
| **Warm E2E (`faber build -t llvm`)** | **1,640.0 ms (100.0%)** | **2,464.2 ms (100.0%)** | **2,082.0 ms (100.0%)** | **2,636.1 ms (100.0%)** |
| **(i)** Frontend/HIR (`check --no-ir-cache`, isolated) | 91.6 ms (5.6%) | 124.6 ms (5.1%) | 237.5 ms (11.4%) | 463.8 ms (17.6%) |
| **(i-dup)** Extra parent `preflight` (`pre_child − emit_lir_warm`, `skipped=0`) | 148.5 ms (9.1%) | 158.2 ms (6.4%) | 356.6 ms (17.1%) | 465.1 ms (17.6%) |
| **(ii)+(iii)** MIR + LIR lowering + validation + canonical `.lir` serialization (`emit_lir_nocache − check_nocache`)\* | 59.6 ms (3.6%) | 110.2 ms (4.5%) | 73.7 ms (3.5%) | 10.1–72.8 ms (0.4–2.8%)† |
| **(cache-tax)** `HostLirCache` miss + publish (`emit_lir_warm − emit_lir_nocache`) | +88.7 ms (5.4%) | +138.0 ms (5.6%) | +90.2 ms (4.3%) | +98.1 ms (3.7%) |
| **(iv-a)** File read (`0.3–0.5 ms`) + extract (`4.2–7.2 ms`) | 4.6 ms (0.3%) | 7.7 ms (0.3%) | 4.8 ms (0.2%) | 5.7 ms (0.2%) |
| **(iv-b)** `norma:lir/decode` (`native` compiled probe) | 273.1 ms (16.7%) | 378.5 ms (15.4%) | 221.5 ms (10.6%) | 243.5 ms (9.2%) |
| **(iv-c)** `norma:lir/validate` (`native` compiled probe) | 76.7 ms (4.7%) | 137.0 ms (5.6%) | 13.9 ms (0.7%) | 18.5 ms (0.7%) |
| **(emit-ll)** `cgu.fab` partition + keys + `.ll` emit (`emit_ll − dec+val`) | 458.8 ms (28.0%) | 809.2 ms (32.8%) | 382.1 ms (18.4%) | 492.7 ms (18.7%) |
| **(v)** `clang -O3 -flto=thin -c` (1 dirty CGU + fresh `entry`, `emit_bc_warm − emit_ll`) | 150.0 ms (9.1%) | 79.9 ms (3.2%) | 144.0 ms (6.9%) | 132.6 ms (5.0%) |
| **(vi)** `ld64.lld` ThinLTO link (`-cache_path_lto`, direct warm link) | 408.5 ms (24.9%) | 394.9 ms (16.0%) | 574.5 ms (27.6%) | 456.2 ms (17.3%) |

*\*Standalone `faber emit -t mir` declined multi-module packages (`error[E1208]`) and single-file `wrapping<i64>` packages (`rc=65`), so (ii) and (iii) are reported combined as `emit_lir_nocache − check_nocache`.*

*†On `m80`, the standalone Python decomposition probe measured `check_nocache = 463.8 ms` and `emit_lir_nocache = 473.9 ms` (`+10.1 ms`, `0.4%`), whereas the Faber harness measured `emit_lir_nocache = 536.6 ms` (`+72.8 ms`, `2.8%`). Both bounds are reported below.*

### 3.3 Direct Cache-Miss Overhead Measurements (Warm `v2` vs `--no-ir-cache`)

| Workload | `check` Cold `--no-ir-cache` (ms) | `check` Warm Miss (ms) | Ratio | `emit -t lir` `--no-ir-cache` (ms) | `emit -t lir` Warm Miss (ms) | Ratio | `HostLirCache` Hits / Misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `wasm_scale` | 103.3 | 300.6 | **2.91×** | 176.7 | 265.4 | **1.50×** | 0 / 5 |
| `pkg_500` | 165.7 | 441.0 | **2.66×** | 321.6 | 459.5 | **1.43×** | 0 / 5 |
| `m36` | 259.1 | 487.9 | **1.88×** | 321.0 | 411.2 | **1.28×** | 0 / 5 |
| `m80` | 427.2 | 695.3 | **1.63×** | 536.6 | 634.7 | **1.18×** | 0 / 5 |

*(Because `faber check` warm misses incur substantial `v2` store overhead relative to `--no-ir-cache`, stage (ii)+(iii) above uses the apples-to-apples `--no-ir-cache` delta rather than `emit_lir_warm − check_warm`, which would understate lowering cost.)*

---

## 4. Evaluation of the §3.2 GO / NO-GO Gate

Per [`llvm-incremental-thinlto.md`](llvm-incremental-thinlto.md) §3.2, `host_lir.rs` should be extended to per-module LIR units **only if all four criteria hold**:

### Criterion 1 — Upstream LIR + validation + serialization + decode ≥ 20% on `m36` / `m80`: **FAIL**

| Accounting Basis (`(ii)+(iii) + (iv-a/b/c)`) | `m36` (`2,082.0 ms`) | `m80` (`2,636.1 ms`) | `≥ 20%`? |
| --- | ---: | ---: | :---: |
| Clean `--no-ir-cache` lowering + native read/extract/decode/validate | **313.9 ms (15.1%)** | **277.9–340.6 ms (10.5%–12.9%)** | **NO** |
| Including `HostLirCache` miss + publish overhead (`+90.2` / `+98.1 ms`) | **404.1 ms (19.4%)** | **376.0–438.7 ms (14.3%–16.6%)** | **NO** |
| Generous upper bound (`(emit_lir_warm − check_nocache) + dec+val`) | **413.9 ms (19.9%)** | **438.7 ms (16.6%)** | **NO** |

- On both multi-module workloads (`m36` and `m80`), upstream MIR/LIR lowering + validation + serialization + decode stays **below 20%** even under the most generous upper bound (`19.9%` on `m36`, `16.6%` on `m80`), and under clean `--no-ir-cache` accounting is only **`15.1%`** (`m36`) and **`10.5%–12.9%`** (`m80`).
- Only single-file workloads cross 20% (`wasm_scale`: `414.0 / 1,640.0 = 25.2%`; `pkg_500`: `633.4 / 2,464.2 = 25.7%`), and single-file packages cannot benefit from per-module LIR caching.

### Criterion 2 — Emitter-side CGU splitting alone cannot recover that cost: **MIXED (smaller than dominant bottlenecks)**

Emitter-side CGU splitting (`llvm-fragments` reusing `7/8` `.bc` files) indeed does not skip upstream lowering or `norma:lir/decode`. However, the **two largest** recoverable costs in warm 1-body-edit `m80` builds (`2,636.1 ms`) are **neither** whole-program `HostLirCache` LIR lowering **nor** `clang -O3`:

1. **Duplicate full frontend analysis (`~929 ms`, `35.2%` of `m80`):** `faber build -t llvm` runs full parent `preflight` (`465.1 ms`, `modules_skipped_frontend = 0` because `emitter_plugin.rs:2168` gates `FrontendSkip` on `is_hir_only_capabilities(&caps)`!) **and** spawns a child `faber emit -t lir` subprocess that re-analyzes all 80 modules from scratch (`463.8 ms`).
2. **Emitter-side `cgu.fab` partitioning + cache-key hashing + `.ll` emission (`492.7 ms`, `18.7%` of `m80`; `809.2 ms`, `32.8%` of `pkg_500`):** Even when `llvm-fragments` hits `7/8` CGUs, `faber-emit-llvm` spends ~half of its runtime building `.ll` text and cache keys for all `K` CGUs.

Both are substantially larger wins than splitting `HostLirCache` (`10–74 ms` of lowering on `m80`/`m36`).

### Criterion 3 — Fail-closed eligibility matching `host_mir.rs` + Experiment U §3.3: **CONDITIONAL / HIGH COMPLEXITY**

Per-module LIR reuse would have to replicate `crates/radix-program/src/ir_cache/host_mir.rs`'s strict plain-host exclusion gates — rejecting device kernels, eligible device helpers, `float_widen` dual-called helpers, `kernel_requirements` constant-argument seeding, generics, CLI programs, and unproven sidecars — and key strictly post-semantic / post-LIR to prevent both directions of Experiment U's rounding-sensitive counterexample (`host_only ↔ dual_called ↔ dev_only`). That is achievable in principle, but adds substantial soundness and maintenance surface relative to the small measured lowering slice (`10–74 ms`).

### Criterion 4 — Single-file edit regression ≤ 1.05× baseline: **FAIL (baseline already exceeds 1.05×)**

Consistent with Experiment U §2.2 (`pkg_500` Wasm `1,992.7 → 3,880.6 ms`), the live `v2` store already regresses past `1.05×` on **every** warm 1-body-edit miss:

- `wasm_scale`: `265.4 ms` vs `176.7 ms` (`--no-ir-cache`) = **`1.50×`**
- `pkg_500`: `459.5 ms` vs `321.6 ms` (`--no-ir-cache`) = **`1.43×`**
- `m36`: `411.2 ms` vs `321.0 ms` (`--no-ir-cache`) = **`1.28×`**
- `m80`: `634.7 ms` vs `536.6 ms` (`--no-ir-cache`) = **`1.18×`**

Adding per-module LIR artifact staging and publication on top of `v2` before fixing single-file miss/publish overhead would worsen Criterion 4 rather than meet it.

---

## 5. Verdict & Recommended Priority Order

**Verdict: `NO-GO`** on extending `crates/radix-program/src/ir_cache/host_lir.rs` to per-module LIR units (Criteria 1 and 4 fail; Criterion 2 shows larger bottlenecks elsewhere). No follow-up per-module `HostLirCache` implementation issue is proposed at this time.

Recommended higher-ROI engineering priorities based on measured `m80` (`2,636.1 ms`) wall time:

1. **Eliminate the duplicate frontend pass on `faber build -t llvm` (`~465–800 ms` potential on `m80`):** Pass the preflighted package (or run LIR lowering in-process instead of spawning `faber emit -t lir`) and investigate extending `FrontendSkip` eligibility from `is_hir_only_capabilities` (`emitter_plugin.rs:2168`) to plain-host LIR emitters.
2. **Optimize `faber-emit-llvm` `cgu.fab` + `norma:lir/decode` (`493 + 244 = 737 ms`, `27.9%` on `m80`; `809 + 379 = 1,188 ms`, `48.2%` on `pkg_500`):** Profile why `cgu.fab` partitioning, stable symbol naming, and `.ll` emission consume ~`51%–58%` of child time even on `7/8` fragment hits, and whether compact single-line LIR formatting reduces `norma:lir/decode` cost.
3. **Cut `v2` cache miss/publish overhead (`+89` to `+138 ms` on `HostLirCache`; `1.63×–2.91×` on `faber check`):** Directly resolves Experiment U §2.2 and Criterion 4 across both HIR and LIR routes.
4. **Address the `norma:lir` `262,144`-node ceiling (`native/norma/src/lir/types.fab:137`) and `i128` LIR expansion:** Real-world `signed` programs of even ~300 functions (`4,510` LOC, `3.79 MB` / `~784k` nodes) already hit `llvm_limit_exceeded` (`rc=65`). Raising/configuring streaming limits and checking whether `signed` arithmetic over-escalates to `i128` overflow-check blocks (`5.2 KB` / `9` blocks for a 3-line helper) will unblock larger packages on `emitters/llvm`.

---

## 6. §3.3 Assessment: Canonical Text LIR vs BFAB v1

| Metric | `wasm_scale` | `pkg_500` | `m36` | `m80` |
| --- | ---: | ---: | ---: | ---: |
| Canonical pretty `.lir` (bytes) | 783,970 | 1,270,202 | 879,861 | 1,225,281 |
| Compact single-line `.lir` (bytes, ratio vs pretty) | 631,881 (`0.81×`) | 1,029,313 (`0.81×`) | 704,312 (`0.80×`) | 982,980 (`0.80×`) |
| `zlib-1` compressed pretty `.lir` (bytes, ratio) | 64,296 (`12.2×`) | 99,886 (`12.7×`) | 41,643 (`21.1×`) | 53,299 (`23.0×`) |
| IPC file read (ms, % of E2E) | 0.35 (0.02%) | 0.50 (0.02%) | 0.31 (0.01%) | 0.39 (0.01%) |
| `+++ sexp lir` extract (ms, % of E2E) | 4.22 (0.26%) | 7.19 (0.29%) | 4.53 (0.22%) | 5.33 (0.20%) |
| `norma:lir/decode` (ms, % of E2E) | 273.1 (16.7%) | 378.5 (15.4%) | 221.5 (10.6%) | 243.5 (9.2%) |
| `norma:lir/validate` (ms, % of E2E) | 76.7 (4.7%) | 137.0 (5.6%) | 13.9 (0.7%) | 18.5 (0.7%) |

**Conclusion:**
- Transport **I/O size** is negligible on current LIR payloads (`0.3–0.5 ms` to read `0.78–1.27 MB`, `< 0.02%` of E2E). Indentation whitespace alone accounts for ~`20%` of pretty `.lir` bytes; compact single-line LIR trims that without changing wire semantics.
- **`norma:lir/decode` (`221–379 ms`, `9.2%–16.7%` of E2E)** is real CPU cost, **not** I/O cost — and in [`bfab-production-decision-o4.md`](bfab-production-decision-o4.md) (`#621`), pure-Faber BFAB v1 decoding was **slower** than compact text parsing (`1.253×` reader ratio, `1.158×` E2E wall ratio on `m80` HIR) due to writer encoding overhead, UTF-8 scanning, and lazy decoding stacks.
- Therefore, **canonical text LIR remains the default**. Revisit BFAB v1 for LIR **only after** (1) O4 re-entry gates pass on `m36`/`m80` (`E2E ≤ 0.95×`, `RSS ≤ 1.00×`, writer `≤ 1.00×`), and (2) an LIR-specific benchmark shows BFAB v1 beats compact single-line text LIR directly on `norma:lir/decode`.
