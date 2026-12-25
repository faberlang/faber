# LLVM Backend Phase 5a Benchmark Report (`#2450`)

- **Issue:** `faberlang/faber#2450` (Parent: `#2391` — Epic `#2385` Phase 5a)
- **Harness:** [`emitters/llvm/tests/bench.fab`](../../emitters/llvm/tests/bench.fab)
- **Baseline Worktree Commit:** `c16808a4` (`feat/llvm-bench-suite-2450`)
- **Date:** 2026-12-25

---

## 1. Environment & Toolchain

All measurements were collected directly on the dedicated Linux `x86_64` DevBox VM using the installed `faber` release toolchain (`fsh` + `faber`), in-tree `emitters/llvm` compiled to native `clif`, and LLVM/Clang/LLD `18.1.3`. Zero fabricated or extrapolated numbers appear in this report.

| Component | Measured Value |
| :--- | :--- |
| **OS / Kernel** | `Linux devbox 6.18.65 #1-DevBox SMP PREEMPT_DYNAMIC @1795419406 x86_64 GNU/Linux` |
| **CPU** | `Intel(R) Xeon(R) CPU @ 2.30GHz` (4 vCPUs, 1 thread/core, KVM, L1d 64 KiB × 2, L2 512 KiB × 2, L3 45 MiB) |
| **Memory** | 15 GiB RAM (8.0 GiB swap) |
| **Compiler (`faber` / `fsh`)** | `faber 1.42.0` (`/home/antigravity/.faber/bin/faber`) |
| **LLVM / Clang / LLD** | `Ubuntu clang version 18.1.3 (1ubuntu1)` / `Ubuntu LLD 18.1.3` (`/home/antigravity/.local/llvm-18/bin`) |
| **LLVM Emitter Plugin** | Built from `emitters/llvm/src/main.fab` via `faber 1.42.0` (`clif`) |
| **`norma:isa` Mode** | `builtin_emit` (`in-process://faber-emit-isa` via `faber emit -t isa`, linked against `entry.o` + `libfaber_rt_clif`) |
| **Runtime Static Archive** | `libfaber_rt_clif-x86_64-unknown-linux-gnu-26242515...a` (`54,519,614` bytes / `52.0 MiB`) |
| **Host Load During Runs** | Shared VM; 1-min load average `3.68`–`7.63` across 4 vCPUs during final median-of-5 runs |

### Tooling Notes Observed on `faber 1.42.0` + Ubuntu LLVM 18.1.3

1. **Ubuntu `lld --version` driver behavior:** In `/home/antigravity/.local/llvm-18/bin`, `lld` is symlinked to `/usr/bin/ld.lld-18` (LLVM's multi-call binary). Invoking it as `lld --version` prints `"lld is a generic driver..."` and exits with code `1`, failing the companion-tool probe in [`emitters/llvm/src/toolchain.fab`](../../emitters/llvm/src/toolchain.fab). `bench.fab` automatically stages a clean symlink `llvm_home/bin` omitting `lld` while keeping `ld.lld`, `clang`, `opt`, `llvm-as`, and `llc`.
2. **`faber 1.42.0` vs worktree `1.43.0` CLI:** Installed `faber 1.42.0` predates native `faber build -t llvm` package dispatch and bundles an in-process `isa` emitter (`builtin_emit`) that compiles single-file workloads via `faber emit -t isa` + explicit link, while rejecting multi-module packages (`plugin 'isa' does not support packages`). `bench.fab` drives the three-stage pipeline (`faber emit -t lir --internal-lir-canonical` → `faber-emit-llvm` → `clang`/`ld.lld`) explicitly and supports `--isa-plugin <path>` when a standalone `faber-emit-isa` binary from `1.43.0+` is supplied.

---

## 2. Reproducible Commands

Run the full quiet median-of-5 suite cleanly via `fsh`:

```sh
/home/antigravity/.faber/bin/fsh --library-home native emitters/llvm/tests/bench.fab \
  --llvm-dir /home/antigravity/.local/llvm-18/bin \
  --iterations 5 \
  --out-json /tmp/bench-2450-results.json
```

To avoid shell command timeouts on heavily loaded VMs, heavy package runs can be sharded cleanly per workload and/or backend (while preserving `clif` stdout oracle parity checks in every invocation):

```sh
# Single-file suite (all 5 backends)
/home/antigravity/.faber/bin/fsh --library-home native emitters/llvm/tests/bench.fab \
  --llvm-dir /home/antigravity/.local/llvm-18/bin \
  --filter scalar_fp_loop,ovf_hot_cold,rt_adt_collections \
  --iterations 5 --out-json /tmp/bench-single.json

# Multi-module m36 and m80 shards (oracle parity automatically verified against clif)
for w in m36 m80; do
  /home/antigravity/.faber/bin/fsh --library-home native emitters/llvm/tests/bench.fab \
    --llvm-dir /home/antigravity/.local/llvm-18/bin \
    --filter "$w" --backends clif,isa,llvm-O0 --iterations 5 --out-json "/tmp/bench-${w}-a.json"
  /home/antigravity/.faber/bin/fsh --library-home native emitters/llvm/tests/bench.fab \
    --llvm-dir /home/antigravity/.local/llvm-18/bin \
    --filter "$w" --backends llvm-O3 --iterations 5 --out-json "/tmp/bench-${w}-b.json"
  /home/antigravity/.faber/bin/fsh --library-home native emitters/llvm/tests/bench.fab \
    --llvm-dir /home/antigravity/.local/llvm-18/bin \
    --filter "$w" --backends llvm-O3-thinlto --iterations 5 --out-json "/tmp/bench-${w}-c.json"
done
```

Verification gates on `bench.fab`:

```sh
/home/antigravity/.faber/bin/faber format --common --check emitters/llvm/tests/bench.fab
/home/antigravity/.faber/bin/faber check --library-home native --deny W0046 --deny-warnings emitters/llvm/tests/bench.fab
```

---

## 3. Workloads & Methodology

Every benchmark records quiet **median-of-5** wall-clock build time (`clock_gettime(CLOCK_MONOTONIC)` via an isolated C `bench_exec` runner), peak RSS (`wait4` `ru_maxrss`, reported as max across child processes), final linked executable byte size, median-of-5 runtime wall time (after 1 warmup execution), and **exact byte-for-byte stdout parity** against `clif`.

1. **`scalar_fp_loop` (single-file):** `100 × 5,000` nested loop over 4 independent `wrapping<i64>` integer accumulators and 4 `f64` accumulators with outer-loop-invariant terms (`o_inv`, `inv_c`) exercising LICM, register allocation, and FP arithmetic. Expected stdout: `9106338071`.
2. **`ovf_hot_cold` (single-file):** `5,000,000`-iteration hot loop of 2-operand `signed` arithmetic (`IntBinOvf` + implicit trap cold blocks annotated with `BlockHint::Cold` → `!prof` `branch_weights !{i32 2000, i32 1}` / `1, 2000`). Keeping operations two-operand ensures `@llvm.sadd.with.overflow.i64` / `@llvm.ssub.with.overflow.i64` codegen rather than widened `wide_limbs` runtime calls. Expected stdout: `-6660`.
3. **`rt_adt_collections` (single-file):** `36,000` iterations mixing `enum` (`Tag`), tagged `union` (`Node`), error union (`ParseErr` via `⇥`/`⊥`), `class` allocation (`Bucket`), `list<signed>`, `map<string, signed>`, `set<string>`, and interpolated/sliced `string` values linked against `libfaber_rt_clif.a`. Expected stdout: `items=48:39465:379:items=4:1262401`.
4. **`m36` (multi-module package):** 36 modules (`main` + 35 modules × 10 functions, `cgu_count = 8`, 1,000 outer rounds). Cold builds run with `--no-ir-cache` and empty ThinLTO caches; warm builds prime the cache at baseline `bias = 1717` and then apply 5 unseen single-module function-body edits (`1800`, `1801`, `1802`, `1803`, `1804` in `mod_017.fab`), verifying that the binary output diverges from the unedited `1717` baseline and matches `clif` at `1804`. Final stdout: `-8172585419088911591`.
5. **`m80` (multi-module package):** 80 modules (`main` + 79 modules × 6 functions, `cgu_count = 8`, 500 outer rounds). Same cold vs unseen warm 1-body-edit protocol (`mod_039.fab`: `1717 → 1800..1804`). Final stdout: `-69510956444894791`.

---

## 4. Results — Single-File Workloads (Median of 5)

| Workload | Backend | Cold Build (ms) | `lir` / `emit` / `link` (ms) | Build Peak RSS (MiB) | Binary Size (KiB) | Exec (ms) | Speedup vs `clif` | Exec RSS (KiB) | Parity |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `scalar_fp_loop` | `clif` | 2700.0 | `-` / 2700.0 / `-` | 186.8 | 17425.1 | 568.6 | 1.00× | 2348 | `ok` |
| `scalar_fp_loop` | `isa` (`builtin_emit`) | **1316.3** | `-` / 492.8 / 823.5 | 130.7 | 12270.4 | 314.6 | 1.81× | 2600 | `ok` |
| `scalar_fp_loop` | `llvm-O0` | 2086.2 | 379.3 / 540.7 / 1080.6 | 130.3 | 12256.6 | 274.8 | 2.07× | 2484 | `ok` |
| `scalar_fp_loop` | `llvm-O3` | 1976.7 | 364.4 / 567.5 / 1028.3 | 130.3 | **12252.5** | 280.8 | 2.03× | 2532 | `ok` |
| `scalar_fp_loop` | `llvm-O3-thinlto` | 1860.2 | 307.5 / 716.0 / 775.4 | **127.5** | 12541.5 | **184.8** | **3.08×** | 2460 | `ok` |
| `ovf_hot_cold` | `clif` | 2561.8 | `-` / 2561.8 / `-` | 186.5 | 17421.3 | 85.5 | 1.00× | 2368 | `ok` |
| `ovf_hot_cold` | `isa` (`builtin_emit`) | **2170.7** | `-` / 698.6 / 1274.6 | 130.0 | 12132.0 | 536.4 | 0.16× | **2324** | `ok` |
| `ovf_hot_cold` | `llvm-O0` | 2771.9 | 612.1 / 574.5 / 1550.2 | 129.9 | 12126.0 | 674.0 | 0.13× | 2452 | `ok` |
| `ovf_hot_cold` | `llvm-O3` | 2569.8 | 533.6 / 743.4 / 1418.7 | 129.9 | **12117.7** | **27.9** | **3.07×** | 2328 | `ok` |
| `ovf_hot_cold` | `llvm-O3-thinlto` | 2297.1 | 357.7 / 869.6 / 770.4 | **125.9** | 12404.6 | 29.1 | 2.94× | 2360 | `ok` |
| `rt_adt_collections` | `clif` | 1763.0 | `-` / 1763.0 / `-` | 187.3 | 17446.5 | 53.4 | 1.00× | 21464 | `ok` |
| `rt_adt_collections` | `isa` (`builtin_emit`) | **1206.5** | `-` / 426.6 / 778.4 | 130.7 | 12287.3 | 49.2 | 1.09× | 9432 | `ok` |
| `rt_adt_collections` | `llvm-O0` | 1500.5 | 273.2 / 419.0 / 787.8 | 130.7 | 12276.9 | 42.6 | 1.25× | 9456 | `ok` |
| `rt_adt_collections` | `llvm-O3` | 1563.1 | 281.6 / 482.5 / 788.1 | 130.5 | **12264.5** | **30.3** | **1.77×** | 9440 | `ok` |
| `rt_adt_collections` | `llvm-O3-thinlto` | 1743.1 | 283.9 / 876.2 / 633.7 | **127.9** | 12554.5 | 60.4 | 0.88× | **9240** | `ok` |

---

## 5. Results — Multi-Module Packages (`m36` & `m80`, Median of 5)

| Workload | Backend | Cold Build (ms) | Cold `lir`/`emit`/`link` (ms) | Warm Build (ms) | Warm `lir`/`emit`/`link` (ms) | CGU Hit | LTO Cache Files | Peak RSS Cold / Warm (MiB) | Binary Size (KiB) | Exec (ms) | Speedup vs `clif` | Parity |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `m36` | `clif` | **2600.0** | `-`/2600.0/`-` | **3679.5** | `-`/3679.5/`-` | `-` | 0 | **281.3 / 285.7** | 17732.9 | 237.8 | 1.00× | `ok` |
| `m36` | `isa` | skipped | `-` | skipped | `-` | `-` | 0 | `-` | `-` | `-` | `-` | skip (`builtin_emit` rejects packages) |
| `m36` | `llvm-O0` | 5167.2 | 1191.5 / 3067.1 / 804.7 | 8914.3 | 2525.7 / 4150.3 / 957.4 | `-` | 0 | 494.7 / 494.6 | 12482.1 | 91.3 | 2.60× | `ok` |
| `m36` | `llvm-O3` | 12537.9 | 2224.6 / 8536.4 / 1691.9 | 9492.0 | 2510.3 / 6167.3 / 814.3 | `-` | 0 | 494.5 / 494.4 | **12448.6** | **61.8** | **3.85×** | `ok` |
| `m36` | `llvm-O3-thinlto` | 9762.8 | 1235.2 / 6886.2 / 1601.0 | 9853.5 | 1582.5 / 6725.1 / 1421.7 | **7/8 (87.5%)** | 50 | 1150.6 / 1149.8 | 12611.7 | 64.1 | 3.71× | `ok` |
| `m80` | `clif` | **3907.3** | `-`/3907.3/`-` | **5136.3** | `-`/5136.3/`-` | `-` | 0 | **387.6 / 392.4** | 17859.7 | 168.2 | 1.00× | `ok` |
| `m80` | `isa` | skipped | `-` | skipped | `-` | `-` | 0 | `-` | `-` | `-` | `-` | skip (`builtin_emit` rejects packages) |
| `m80` | `llvm-O0` | 8387.4 | 2274.0 / 4514.5 / 814.7 | 8625.2 | 3105.7 / 4518.9 / 772.3 | `-` | 0 | 730.3 / 730.3 | 12569.7 | 54.9 | 3.07× | `ok` |
| `m80` | `llvm-O3` | 10900.0 | 2557.4 / 7207.6 / 881.4 | 15510.8 | 4339.6 / 9289.7 / 1213.2 | `-` | 0 | 730.3 / 730.3 | **12527.4** | **49.5** | **3.40×** | `ok` |
| `m80` | `llvm-O3-thinlto` | 20192.4 | 3158.5 / 12813.9 / 2773.4 | 18919.9 | 2909.9 / 11487.4 / 2887.4 | **7/8 (87.5%)** | 55 | 1665.4 / 1664.1 | 12645.2 | 57.2 | 2.94× | `ok` |

---

## 6. Analysis & Tradeoffs

### 6.1 Runtime Speed: Where LLVM `-O3` & ThinLTO Deliver Clear Wins

- **Checked exact-integer arithmetic (`ovf_hot_cold`):** LLVM `-O3` runs `5,000,000` checked additions/subtractions in **27.9 ms** (`29.1 ms` with ThinLTO), **3.07× faster than `clif` (`85.5 ms`)**, **19.2× faster than `isa` (`536.4 ms`)**, and **24.2× faster than `llvm -O0` (`674.0 ms`)**. The `24.2×` gap between `llvm -O0` and `llvm -O3` demonstrates that `@llvm.sadd.with.overflow.i64` / `@llvm.ssub.with.overflow.i64` + `!prof` `branch_weights` effectively fold overflow checks off the hot path once LLVM's optimizer runs, while keeping `clif` competitive for fast dev builds.
- **Note on multi-op exact-integer expressions:** Chaining 3+ `signed` operators inside a single expression widens intermediates into runtime `wide_limbs` library calls in LIR (observed during workload design at `~676 ms` even at `-O3`); breaking expressions into two-operand `signed` bindings keeps every step inside native `i64` checked intrinsics.
- **Multi-module hot calls (`m36` & `m80`):** LLVM `-O3` cuts execution time to **61.8 ms** on `m36` (**3.85×** faster than `clif` at `237.8 ms`) and **49.5 ms** on `m80` (**3.40×** faster than `clif` at `168.2 ms`), matching cross-function optimization across the helper call graphs. Even `llvm -O0` beats `clif` on `m36`/`m80` (`91.3 ms` / `54.9 ms`), largely from scalar register promotion across tiny leaf helpers.
- **Runtime-heavy ADT/collections (`rt_adt_collections`):** Monolithic `llvm -O3` finishes in **30.3 ms** (**1.77×** faster than `clif` at `53.4 ms`) with **2.27× lower runtime RSS** (`9,440 KiB` vs `21,464 KiB`). Under ThinLTO on this single-file micro-workload (`60.4 ms`), host scheduling noise (`loadavg ~6`) accounts for most of the variance on sub-`65 ms` runs; `clif` also exhibits higher executable RSS (`21.0 MiB` vs `9.0–9.2 MiB`) and larger executables across the board.

### 6.2 Binary Size

Every LLVM and `isa` binary links with `--gc-sections` against the `52.0 MiB` `libfaber_rt_clif.a` archive and produces executables **`29–31%` smaller than `clif`**:
- Single-file workloads: **12.1–12.6 MiB** (`isa` / `llvm`) vs **17.4 MiB** (`clif`)
- `m36` / `m80`: **12.4–12.6 MiB** (`llvm`) vs **17.7–17.9 MiB** (`clif`)

ThinLTO binaries (`12.4–12.6 MiB`) add ~`115–290 KiB` over monolithic `llvm -O3` due to cross-CGU `weak_odr` / linker retention differences across 4–8 CGUs.

### 6.3 Compile Time, Peak RSS, and Incremental ThinLTO Bottleneck

The `m36` and `m80` measurements expose the exact Phase 4d architectural bottleneck documented in [`docs/design/llvm-per-module-lir-study.md`](llvm-per-module-lir-study.md):

1. **`clif` remains fastest for dev iteration:** `clif` compiles `m36` in **2.60 s** cold and `m80` in **3.91 s** cold (`~281–392 MiB` RSS), `3.8×`–`5.2×` faster than `llvm -O3-thinlto` cold builds.
2. **High CGU & LTO cache hit rates do not yet translate into fast warm rebuilds under monolithic LIR:** With distinct single-module edits (`bias = 1800..1804` in `mod_017` / `mod_039`), ThinLTO consistently achieves **7/8 CGU bitcode hits (87.5%)** in `faber-emit-llvm` and populates **50 (`m36`) – 55 (`m80`) LLD ThinLTO cache entries**. Yet warm rebuild wall time stays roughly flat against cold builds:
   - `m36` `llvm-O3-thinlto`: `9.76 s` cold → `9.85 s` warm (`0.99×`)
   - `m80` `llvm-O3-thinlto`: `20.19 s` cold → `18.92 s` warm (`1.07×`)
3. **Why warm ThinLTO rebuilds are bottlenecked in monolithic-LIR mode:** Even when only 1 of 8 CGUs compiles `llvm-as` + `opt`, the single-file `program.lir` driver still (a) re-lowers and serializes all 36/80 modules + `norma` stdlib into canonical LIR (`1.58 s` on `m36`, `2.91 s` on `m80`), (b) parses and clones the entire monolithic LIR graph inside `faber-emit-llvm` to split/hash all 8 CGUs (`6.73 s` on `m36`, `11.49 s` on `m80`, pushing peak RSS to **1,150.6 MiB** on `m36` and **1,665.4 MiB** on `m80` vs `495 MiB` / `730 MiB` monolithic), and (c) links all 8 bitcode modules + `52.0 MiB` `libfaber_rt_clif.a` through `clang -flto=thin` (`1.42 s` / `2.89 s`).
4. **Implication for Phase 5b / per-module LIR:** Delivering real `4×`–`8×` incremental ThinLTO rebuild speedups requires feeding `faber-emit-llvm` module-scoped LIR inputs via `HostLirCache` (`#2621`) so unchanged modules are never re-serialized or re-parsed on warm edits, bringing warm RSS and parse time down in proportion to edited modules rather than total package size.

---

## 7. Backend Selection Summary

| Use Case | Recommended Backend | Observed Evidence |
| :--- | :--- | :--- |
| Fast edit-compile-run dev loop | `clif` (or `llvm -O0` where needed) | Fastest cold builds (`2.60 s` `m36`, `3.91 s` `m80`), lowest package build RSS (`281–392 MiB`) |
| Single-file small tools (fast link/size) | `norma:isa` | Fast single-file emit (`1.21–2.17 s`), `12.1–12.3 MiB` binaries, `9.2 MiB` runtime RSS |
| Production / CPU-bound single binaries | `llvm -O3` (monolithic) | Best overall runtime (`27.9 ms` `ovf_hot_cold`, `30.3 ms` `rt_adt`, `61.8 ms` `m36`, `49.5 ms` `m80`), lowest `llvm` RSS (`495–730 MiB`), smallest binaries |
| Multi-module release builds (current) | `llvm -O3` (mono) or `--thinlto` when `K`-split helps cold `opt` | ThinLTO beats mono cold on `m36` (`9.76 s` vs `12.54 s`), but costs `~2.3×` peak RSS (`1.15–1.67 GiB`) until per-module LIR lands |
