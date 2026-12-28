# Matched Optimized Four-Target Corpus Benchmark Report

Matched verification benchmark for `#3007` under Epic `#2979` (*Run a unified multi-target corpus pass with bounded resident workers*), comparing four independent `faber corpus -t <target>` commands against the opt-in unified multi-target coordinator (`faber corpus --unified --targets isa,clif-jit,c,go`) using experimental baselines `#2975` and `#2977` as references.

No default `faber corpus` behavior, target oracle, or CI policy is changed by this report.

## 1. Environment, Build, Toolchains & Controls

- **Revision:** `6700c3945d754d5e7a547a776385f8c8d75562f5` (`main`)
- **Identical compiler binary:** `target/release/faber-full` (`faber 1.45.0`, `214,387,296` bytes, compiled with `--release --locked --bin faber-full --features all-emitters,prebuilt-clif-runtime`, carrying in-process `faber-emit-c`, `faber-emit-go`, `faber-gen-isa`, embedded `libfaber_rt_clif.a`, and `clif-jit`)
- **Target toolchains:**
  - C compiler & `libclang`: `Homebrew clang version 23.1.5`
  - Go compiler & `go/types`: `go version go1.27.3 darwin/arm64`
- **Host:** macOS `27.2.1` (`aarch64-apple-darwin`), `Apple M5 Max` (`18` logical CPUs), unloaded during all timed passes
- **Resource & timing instrumentation:** Every paired timing command is wrapped in `/usr/bin/time -l` (capturing real wall time, user/sys CPU, and single-command `ru_maxrss` — on macOS, the max of the parent or largest single waited child, **not** simultaneous aggregate RSS across concurrent subprocesses). To measure true **time-aligned aggregate peak RSS** across all concurrently resident processes (coordinator/parent, workers, child `faber-full` invocations, `clang`, `ld`, `go`, Go `link`, and target executables), a separate live process-tree sampler polls `ps -axo pid,ppid,rss,comm` across each command's full descendant tree (`25 ms` cadence in Cohort A, `10 ms` in Cohort B; note that sub-cadence transient spikes can be missed). Streaming stdout timestamps record first/last JSON row emission alongside internal phase timings from schema-1 JSONL output.
- **Comparison commands:**
  - Independent (4 sequential invocations, identical binary, `FABER_CORPUS_WORKERS ∈ {1, 4}`):
    ```sh
    for t in isa clif-jit c go; do
      target/release/faber-full corpus "$SUITE_DIR" -t "$t"
    done
    ```
  - Unified coordinator (single invocation, identical binary, `FABER_CORPUS_WORKERS ∈ {1, 4}`):
    ```sh
    target/release/faber-full corpus "$SUITE_DIR" --unified --targets isa,clif-jit,c,go
    ```
  - Warm incremental reuse (`#3006`): same commands with `--library-home "$LIBHOME"` and `--cache-dir "$CACHE_DIR"` on the unified path.
  - Early static checks (`#2975` reference harness): `target/services/bin/probe {c,go} {api,cli} {40,800} pair`.

## 2. Executive Summary

| Dimension | Independent (`4` commands) | Unified (`--unified`) | Key Finding |
| --- | --- | --- | --- |
| **Matched single-stream (`workers=1`, steady-state wall)** | `24.05–24.88 s` | **`19.56–20.60 s`** (`-17%` to `-19%`) | Single frontend (`36` vs `~144`) + shared MIR (`32` vs `~64`) wins wall time and CPU at matched single-stream concurrency; `pair1` cold Go cache spike (`41.87 s`) documented below (`#3541`) |
| **Bounded pool (`workers=4`, wall)** | **`6.42–6.61 s`** | `15.15–15.48 s` (`2.3x` slower) | Independent fans out `4` worker threads across cases (`3.8x` scaling); unified serializes cases on the main thread (`sum_prep ≈ 10.8–11.1 s`) and only parallelizes per-case executables inside `ResidentSupervisor` (`#3540`) |
| **Total CPU (`user + sys`, steady-state)** | `25.77–27.51 s` | **`22.32–24.56 s`** (`-11%` to `-18%`) | Unified does less total CPU work across both `w1` and `w4` (note omitted-work caveat below) |
| **Memory (time-aligned live process-tree peak RSS)** | `w1` seq: **`297.8 MiB`**; `w4` seq: `955.8 MiB`; `4×w1` conc: `782.5 MiB` | `w1`: `339.1 MiB` (`+13.9%` vs `w1` seq); `w4`: **`342.9 MiB`** (`-64.1%` vs `w4` seq, `-56.2%` vs `4×w1` conc) | Single-process `ru_maxrss`: `170–171 MiB` steady unified vs `81–156 MiB` per independent command. At `w1`, unified's resident tree peak is `+13.9%` higher; lower `w4` tree peak (`342.9` vs `955.8 MiB`) is directly coupled to serializing builds on 1 thread (`#3540`) |
| **Worker loss** | **`0`** | **`0`** | Zero crashed, timed-out, or replaced workers across all 8 Cohort A pairs and all Cohort B rounds |
| **Verified warm reuse (`#3006`, Cohort B)** | `559–600 ms` (`480 ms` CPU; tree peak `198.4 MiB` seq / `398.6 MiB` conc) | **`207–258 ms`** warm (`0` analyses) / **`251–260 ms`** 1-leaf edit (`1` leaf analysis); tree peak **`180.6 MiB`** | **`2.3–2.7x` faster wall**, `-57%` CPU, `-9.0%` tree peak vs sequential independent (`-54.7%` vs concurrent `4×w1`), **`0` frontend analyses** on unchanged & add-target warm runs, **`1` leaf analysis** on body-only edit, **`verdicts_reused = false`** throughout |
| **Early static checks (`libclang` + `go/types`, Cohort C)** | CLI `clang` + `go`: `1.32 s + 1.43 s = 2.75 s` (`n=40`) | API `libclang` + `go/types`: **`55.2 ms + 5.4 ms = 60.6 ms`** (`n=40`), **`789.0 ms`** (`n=800`) | In-process static checks cost **`0.99 ms/case`** at `n=800` (`57.8 MiB` C / `43.7 MiB` Go peak RSS) and catch **`129` doomed builds (`8` C + `121` Go)** before spawning `clang`/`go build` |
| **Parity & omitted-work audit** | `160/160` oracle verdicts clean, order-independent | **2 blocking coordinator bugs caught by order & oracle controls** | `#3538` (order-dependent `clif-jit` refusal after kernel thread-pool init: `5` fwd / `28` rev) and `#3539` (missing `check_only` exit-`70` fallback: `22` false fails across `isa`+`c`) must be fixed before considering any default change |

## 3. Cohort A: Matched 40-Case Stratified `corpus/reference` Comparison

### 3.1 Cohort Composition & Input-Order Controls

To avoid legacy C reject-pin noise and exercise every verdict class, Cohort A stages `40` fixtures directly from `corpus/reference` alongside `corpus/reference/corpus.toml` in two explicit input orders — **forward** (`c00_...` through `c39_...`) and **reversed** (`c39_...` through `c00_...`) — yielding `160` `(fixture, target)` runs per pass:

- **24 four-target runnable/check-only pass cases:** all four targets (`isa`, `clif-jit`, `c`, `go`) pass under independent `faber corpus` (`13` executable `main` cases + `11` declaration-only `[case.expect] check_only = true` library cases).
- **8 partial capability-refusal cases:** mixed real `not-yet` and `never` refusals across `isa` (`3`), `c` (`8`), and `go` (`2`) while remaining targets execute and pass (`concept/vocatio`, `endpoint/ad/sermo-recovery-region`, `feature/await-name-hole`, `kernel/optional-tensor-generic-class`, `keyword/discerne/family-record-struct`, `keyword/itera/apud-proven-index`, `operator-group/conversion/conversio-lista-bits-signed`, `operator-group/middle-dot/glyph-matmul`).
- **4 designed reject-oracle cases:** compile-time rejections (`reject/-/arith-string-reject.fab`, `reject/ad/ad-handler-multiple-routes-reject.fab`, `reject/ad/ad-handler-not-top-level-reject.fab`, `reject/ad/ad-route-duplicate-reject.fab`) judged `refused (designed)` across all 4 targets.
- **4 CPU `not-applicable` cases:** `no_expected = "needs-device"` kernel proof fixtures (`kernel/circled-dot/glyph-elementwise-proof.fab`, `kernel/transpose/glyph-transpose-proof.fab`, `kernel/middle-dot/glyph-matmul-proof.fab`, `kernel/silu/silu-proof.fab`), judged `not-applicable` across all 4 CPU targets.

Each concurrency setting (`FABER_CORPUS_WORKERS=1` and `FABER_CORPUS_WORKERS=4`) runs 4 alternating paired rounds:
1. `pair1`: forward, Independent then Unified
2. `pair2`: forward, Unified then Independent
3. `pair3`: reversed, Unified then Independent
4. `pair4`: reversed, Independent then Unified

### 3.2 Paired Timings, First/Last Completion, Single-Command `ru_maxrss` & Worker Loss (`FABER_CORPUS_WORKERS=1`)

| Pair (Order, Sequence) | Mode | Wall (ms) | First Stdout (ms) | Last Stdout (ms) | Internal `case_0` (ms) | CPU `user+sys` (ms) | Max Single-Cmd `ru_maxrss` (MiB) | Worker Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair1` (fwd, Ind → Uni) | Independent (4 seq cmds) | 26,389.88 | 7,688.60 | 26,388.72 | 207.85 | 25,840 | 151.4 | 0 |
| `pair1` (fwd, Ind → Uni) | Unified (`--unified`) | 41,867.79* | 41,864.92 | 41,865.48 | 587.01 | 29,740* | 209.4* | 0 |
| `pair2` (fwd, Uni → Ind) | Independent (4 seq cmds) | 24,792.70 | 7,659.14 | 24,791.47 | 175.46 | 25,770 | 150.1 | 0 |
| `pair2` (fwd, Uni → Ind) | Unified (`--unified`) | **20,340.70** | 20,337.61 | 20,338.26 | 567.41 | **23,970** | 170.8 | 0 |
| `pair3` (rev, Uni → Ind) | Independent (4 seq cmds) | 24,879.95 | 7,486.74 | 24,864.70 | 1.85† | 26,760 | 155.4 | 0 |
| `pair3` (rev, Uni → Ind) | Unified (`--unified`) | **20,603.28** | 20,597.71 | 20,598.57 | 0.00† | **24,560** | 171.1 | 0 |
| `pair4` (rev, Ind → Uni) | Independent (4 seq cmds) | 24,046.71 | 7,386.11 | 24,045.36 | 1.32† | 25,790 | 152.2 | 0 |
| `pair4` (rev, Ind → Uni) | Unified (`--unified`) | **19,555.68** | 19,549.99 | 19,550.84 | 0.00† | **22,810** | 170.4 | 0 |

\* `pair1` Unified was the first invocation to compile Go against `FABER_GO_RUNTIME_DIR` (`emitters-rs/go/runtime`) rather than `faber-emit-go`'s content-hashed cache path (`~/.cache/faber/go-runtime/<digest>`), incurring a one-time cold `GOCACHE` build (`sum_prep = 31,162.7 ms` vs steady-state `10,998–12,988 ms`; tracked in `#3541`).  
† In reversed order, `case_0` is a CPU `not-applicable` `needs-device` fixture (`0.00 ms` unified, `1.22–1.85 ms` independent).  
Note: `ru_maxrss` is reported per command here; see Section 3.5 for true time-aligned live process-tree aggregate peak RSS including concurrent workers and compiler subprocesses.

### 3.3 Paired Timings, First/Last Completion, Single-Command `ru_maxrss` & Worker Loss (`FABER_CORPUS_WORKERS=4`)

| Pair (Order, Sequence) | Mode | Wall (ms) | First Stdout (ms) | Last Stdout (ms) | Internal `case_0` (ms) | CPU `user+sys` (ms) | Max Single-Cmd `ru_maxrss` (MiB) | Worker Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair1` (fwd, Ind → Uni) | Independent (4 seq cmds) | **6,423.65** | 1,881.84 | 6,422.03 | 259.44 | 26,800 | 156.3 | 0 |
| `pair1` (fwd, Ind → Uni) | Unified (`--unified`) | 15,478.29 | 15,475.25 | 15,475.93 | 431.44 | **22,560** | 170.3 | 0 |
| `pair2` (fwd, Uni → Ind) | Independent (4 seq cmds) | **6,580.73** | 1,879.26 | 6,579.42 | 197.30 | 27,030 | 152.7 | 0 |
| `pair2` (fwd, Uni → Ind) | Unified (`--unified`) | 15,163.96 | 15,160.97 | 15,161.61 | 450.16 | **22,320** | 170.4 | 0 |
| `pair3` (rev, Uni → Ind) | Independent (4 seq cmds) | **6,608.27** | 1,843.16 | 6,607.07 | 1.68† | 26,860 | 154.6 | 0 |
| `pair3` (rev, Uni → Ind) | Unified (`--unified`) | 15,375.74 | 15,372.60 | 15,373.32 | 0.00† | **22,630** | 170.6 | 0 |
| `pair4` (rev, Ind → Uni) | Independent (4 seq cmds) | **6,612.61** | 2,014.80 | 6,611.03 | 1.22† | 27,510 | 154.2 | 0 |
| `pair4` (rev, Ind → Uni) | Unified (`--unified`) | 15,150.28 | 15,147.18 | 15,147.83 | 0.00† | **22,490** | 170.2 | 0 |

**First & last completion behavior:** Both `corpus.rs` (`external.rs` / `clif_jit.rs`) and `unified.rs` buffer JSONL rows until all cases in a command finish so stdout stays in deterministic input order. For four sequential independent commands, the first stdout rows arrive as soon as the first target command (`isa`) completes (`1.84–2.01 s` at `w4`, `7.39–7.69 s` at `w1`), while the last rows arrive at `go` completion (`6.42–6.61 s` at `w4`, `24.05–26.39 s` at `w1`). For unified mode, internal `case_0` completes in `431–450 ms` (`w4`) / `567–587 ms` (`w1`) on forward runnable input, but stdout emission is held until all `40` cases finish (`15.15–15.48 s` at `w4`; tracked in `#3540`).

### 3.4 Phase & Per-Process Breakdown (Representative Steady-State Forward Pair: `pair2`)

#### Independent (`4` separate processes, `pair2`)

| Target | `w1` Wall (ms) | `w4` Wall (ms) | Discover (ms) | Sum Emit/Build (ms) | Sum Run (ms) | Sum Compare/Lower (ms) | Command `ru_maxrss` (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `isa` | 7,661.1 | 1,881.8 | 1.6 | 3,716.1 | 2,626.8 | 743.3‡ | 145.7 |
| `clif-jit` | 1,818.4 | 505.0 | 1.4 | 0.0 (fused in `run`) | 1,446.7 | 0.1 | 92.2 |
| `c` | 5,548.0 | 1,404.6 | 1.1 | 2,707.1 | 1,962.1 | 772.0‡ | 81.3 |
| `go` | 9,764.9 | 2,789.0 | 1.3 | 7,317.7 | 2,451.5 | 0.1 | 152.7 |
| **Total / Max (`4` seq cmds)** | **24,792.7** | **6,580.7** | **5.4** | **13,740.9** | **8,487.1** | **1,515.5** | **152.7 max single cmd** |

‡ Independent `isa` and `c` `compare` time (`743 ms` + `772 ms` = `1,515 ms`) consists almost entirely of spawning `faber check --lower --target interpreter` on the `11` `check_only = true` declaration-only library fixtures after their binaries exit `70` (`no entry function in MIR program`).

#### Unified (`1` resident process, `pair2`)

| Metric / Phase | `w1` (`pair2` fwd) | `w4` (`pair2` fwd) | Notes |
| --- | ---: | ---: | --- |
| Discovery + manifest load (`wall - sum_case_total`) | 16.1 ms | 15.7 ms | Single walk + single `CaseManifestSet` load across all 4 targets |
| Cold frontend analyses | **36** (`0` dispatched reanalyses) | **36** (`0` dispatched reanalyses) | Exactly `1` portable HIR analysis per non-`not-applicable` fixture (`4` `needs-device` skipped before analysis) |
| Shared native MIR lowerings | **32** | **32** | Shared across `isa` and `clif-jit`; `4` compile-reject cases stop before MIR |
| `sum_prep` (frontend + C/Go emit & build + shared MIR + ISA link + `clif-jit` fork) | 12,242.2 ms | 11,065.0 ms | **Serialized on main thread** — virtually identical at `w1` and `w4` (`#3540`) |
| Supervised target execution (`sum_case_total - sum_prep`) | 8,082.4 ms | **4,083.2 ms** | **`1.98x` faster at `w4`**: `ResidentSupervisor` overlaps each case's `isa`, `c`, and `go` executables |
| Per-target `sum_target` (`isa` / `clif-jit` / `c` / `go`) | `2,453.7 / 262.0 / 1,555.9 / 4,086.4 ms` | `2,677.0 / 258.0 / 1,594.6 / 3,967.0 ms` | Note `clif-jit` drops to `70–72 ms` in reversed order (`pair3`/`pair4`) due to `#3538` omitted executions |
| Single-command `ru_maxrss` | 170.8 MiB | 170.4 MiB | Parent/coordinator `ru_maxrss`; see Section 3.5 for live tree peak including `go`/`link`/`clang`/`ld` children |

### 3.5 Time-Aligned Live Process-Tree Aggregate Peak RSS (Including Workers & Compiler Subprocesses)

To report true concurrent memory footprint rather than summing sequential single-command peaks, the live process tree rooted at each run (parent, workers, child `faber-full` build/run processes, `clang`, `ld`, `go`, Go `link`, and target executables) was sampled every `25 ms` on the forward 40-case suite (`suite-fwd`):

| Execution Configuration | Live Tree Peak RSS (MiB) | Peak Simultaneous Procs | Breakdown at Peak Instant (MiB) |
| --- | ---: | ---: | --- |
| Independent seq `w1` — `isa` | 297.8 | 4 | child `faber-full` `141.6`, `ld` `95.6`, parent `faber-full` `44.0`, `clang` `16.6` |
| Independent seq `w1` — `clif-jit` | 108.9 | 2 | child `faber-full` `65.6`, parent `faber-full` `43.3` |
| Independent seq `w1` — `c` | 175.6 | 4 | child `faber-full` `71.6`, `ld` `43.8`, parent `faber-full` `43.6`, `clang` `16.6` |
| Independent seq `w1` — `go` | 289.6 | 4 | Go `link` `133.0`, `faber-full` `121.1`, `go` `35.5` |
| **Independent seq `w1` overall peak** | **297.8** | **4** | Max across sequential `isa`/`clif-jit`/`c`/`go` commands |
| **Unified `w1`** | **339.1** (`+13.9%` vs seq `w1`) | **3** | resident `faber-full` `168.8`, Go `link` `134.0`, `go` `36.3` |
| Independent seq `w4` — `isa` | 955.8 | 13 | child `faber-full` `501.9`, `ld` `344.2`, `clang` `66.4`, parent `faber-full` `43.3` |
| Independent seq `w4` — `clif-jit` | 274.0 | 5 | child `faber-full` `230.3`, parent `faber-full` `43.7` |
| Independent seq `w4` — `c` | 342.9 | 10 | `faber-full` `262.5`, `ld` `44.0`, `clang` `36.5` |
| Independent seq `w4` — `go` | 838.8 | 12 | Go `link` `363.9`, `faber-full` `328.2`, `go` `146.8` |
| **Independent seq `w4` overall peak** | **955.8** | **13** | 4 concurrent `faber build -t isa` + `ld`/`clang` subtrees |
| **Independent concurrent `4×w1` (`9.54 s` wall)** | **782.5** | **14** | 4 target commands simultaneously: `faber-full` `506.6`, Go `link` `96.1`, `ld` `90.6`, `clang` `52.4`, `go` `36.7` |
| **Unified `w4`** | **342.9** | **3** | resident `faber-full` `156.9`, Go `link` `149.0`, `go` `37.0` |

**Memory interpretation:**
- At matched single-stream concurrency (`w1`), Unified's time-aligned tree peak (`339.1 MiB`) is **`+13.9%` higher** than sequential Independent `w1` (`297.8 MiB`) because the resident coordinator retains ~`169 MiB` in memory while invoking `go build`/`link`, whereas Independent's parent stays ~`44 MiB` and releases each child `faber-full` between cases.
- At `w4`, Unified's tree peak (`342.9 MiB`) is **`-64.1%` below sequential Independent `w4` (`955.8 MiB`)** and **`-56.2%` below concurrent Independent `4×w1` (`782.5 MiB`)**, **directly because Unified currently serializes per-case external builds (`clang`/`go`/`ld`) on one thread (`#3540`)** rather than overlapping 4 compiler subtrees concurrently. Once `#3540` parallelizes per-case prep across `N` workers, Unified's live tree peak will scale with active worker count and should be re-measured against `955.8 MiB` (`w4`) / `782.5 MiB` (`4×w1`).

### 3.6 Per-Target Verdicts, Refusals & Explicit Omitted-Work Accounting (`160` Target Runs/Pass)

| Target | Mode (Order) | Pass | Refused (`designed`) | Refused (`not-yet`) | Refused (`never`) | Not-Applicable | Fail | Parity vs Independent |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `isa` | Independent (fwd & rev) | 29 | 4 | 3 | 0 | 4 | 0 | Baseline (`40/40`) |
| `isa` | Unified (fwd & rev) | 18 | 4 | 3 | 0 | 4 | **11** | `29/40` match; `11` `check_only` library cases fail with exit `70` (`#3539`) |
| `clif-jit` | Independent (fwd & rev) | 32 | 4 | 0 | 0 | 4 | 0 | Baseline (`40/40`) |
| `clif-jit` | Unified (**forward**) | 27 | 4 | 0 | **5** | 4 | 0 | `35/40` match; `5` cases poisoned after first kernel case (`#3538`) |
| `clif-jit` | Unified (**reversed**) | **4** | 4 | 0 | **28** | 4 | 0 | **`12/40` match; `28` cases poisoned** because kernel cases run near start (`#3538`) |
| `c` | Independent (fwd & rev) | 24 | 4 | 8 | 0 | 4 | 0 | Baseline (`40/40`) |
| `c` | Unified (fwd & rev) | 13 | 4 | 8 | 0 | 4 | **11** | `29/40` match; exact same `11` `check_only` library cases fail with exit `70` (`#3539`) |
| `go` | Independent (fwd & rev) | 30 | 4 | 1 | 1 | 4 | 0 | Baseline (`40/40`) |
| `go` | Unified (fwd & rev) | **30** | **4** | **1** | **1** | **4** | **0** | **`40/40` exact status + refusal-class parity across all 8 rounds** |

#### Mandatory Separate Accounting of Omitted / Divergent Work

Per `#3007` (*"Account for every skipped or refused case. An improvement that omits work must be reported separately."*):

1. **Order-dependent `clif-jit` work omission (`#3538`):** In `unified_targets.rs::prepare_clif_jit_inner`, cases with reachable kernels call `dev::open_case_cpu_session(...)`, which initializes persistent CPU worker threads in the coordinator process. Immediately afterward — and for every remaining case in the run — `is_single_threaded()` returns `false`, refusing in-process `clif-jit` execution as `refused (never)` (`5` omitted executions in forward order, `28` omitted executions in reversed order). This omitted work artificially reduces `clif-jit` time by `~190 ms` in reversed order (`70–72 ms` vs `258–262 ms` forward).
2. **Missing `check_only` library fallback (`#3539`):** On the `11` declaration-only `[case.expect] check_only = true` fixtures (`concept/generics/prae.fab`, `concept/scalaria/scalaria.fab`, `keyword/fragilis/fragilis.fab`, `keyword/futurum/futurum.fab`, `keyword/immutata/immutata-la.fab`, `keyword/immutata/immutata.fab`, `keyword/metior/metior.fab`, `keyword/numquam/numquam.fab`, `keyword/omitte/omitte.fab`, `keyword/repete/repete.fab`, `type/vector/infer.fab`), `isa` and `c` binaries exit `70` (`error: no entry function in MIR program`). Independent `external.rs` runs a `faber check --lower --target interpreter` fallback (`~1,515 ms` combined across `isa` + `c` in `compare`), whereas `unified_targets.rs` marks them `fail` immediately without running the fallback. Subtracting this `~1.5 s` omitted fallback from the `w1` delta leaves a **true steady-state `w1` speedup of `~2.7–3.0 s` (`~11–12%`)** on identical work.
3. **`test_only` fixture gap (`#3539`):** Verified separately against `corpus/reference/case/sections/test-only-file.fab` and `corpus/reference/concept/range-head-sugar-en/invalid-carried-aligned-length.fab`: both match `not-applicable` on `isa`/`c`/`go`, while independent `clif-jit` runs `faber test` and passes and unified `clif-jit` fails with `E1740`/`E0925` because `unified.rs` does not yet route `+++ faber test` sections.
4. **C PCH & Go runtime cache divergence (`#3541`):** Independent `faber build -t c` compiles against the content-hashed precompiled header in `emitters-rs/c/src/build.rs` (`~/.cache/faber/c-runtime`), whereas `unified_targets.rs::build_c_executable` invokes `clang -O0 -pthread -I <runtime_dir>` directly without PCH reuse. Similarly, `faber build -t go` writes `replace faber/rt => <cache>/go-runtime/<digest>`, whereas `unified_targets.rs::build_go_executable` points at `FABER_GO_RUNTIME_DIR`, explaining the cold `pair1` `+18.9 s` Go build spike.
5. **No silent CPU fallback or backend redirection:** Every `not-yet` and `never` refusal in `isa`, `c`, and `go` preserved its exact refusal class and diagnostic code without redirecting to another backend.

## 4. Cohort B: Verified Warm Incremental Reuse (`#3006`)

Measured on the verified eligible multi-module package shape (`2` local modules `src/main.fab` + `src/helper.fab` plus `1` external library provider `ext` via `--library-home`) across two alternating order rounds (`round1_ind_first` and `round2_uni_first`), testing cold single-target analysis, add-target warm reuse (`clif-jit` → `isa,clif-jit,c,go`), repeated full warm reuse, and a pure one-leaf implementation edit (`src/helper.fab` body changed from `+ 1` to `+ (3 - 2)` with `src/main.fab` untouched):

| Step | Round 1 Wall (ms) | Round 2 Wall (ms) | Prep (ms) | CPU `u+s` (ms) | Single-Cmd `ru_maxrss` (MiB) | Frontend Analyses | Cache Status (`hit`/`partial`/`miss`) | Reanalyzed / Skipped Modules | `verdicts_reused` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Independent cold (`isa`+`clif-jit`+`c`+`go` seq) | 559.44 | 565.72 | — | 480 | 132.2 max | 4 cmds × full | n/a | n/a | n/a |
| Unified cold (`--targets clif-jit`) | 126.08 | 121.75 | 110.7–113.8 | 40 | 81.5–81.7 | **2** | `miss (cold)` (`0/0/1`) | `2 / 0` | `false` |
| Unified **add-target warm** (`isa,clif-jit,c,go`) | **209.10** | **232.17** | 110.9–112.2 | **200** | 142.3–142.7 | **0** | **`hit`** (`1/0/0`) | **`0 / 2`** | **`false`** |
| Unified **full warm repeat** (`isa,clif-jit,c,go`) | **207.11** | **257.92** | 113.0–114.3 | **200–210** | 142.4–142.5 | **0** | **`hit`** (`1/0/0`) | **`0 / 2`** | **`false`** |
| Unified **one-leaf edit** (`src/helper.fab` only) | **260.45** | **251.49** | 142.4–143.9 | **200–210** | 147.6 | **1** | **`partial-hit`** (`0/1/0`) | **`1 / 1`** (`["src/helper.fab"]`) | **`false`** |
| Independent after edit (`isa`+`clif-jit`+`c`+`go` seq) | 583.88 | 600.25 | — | 480 | 132.3 max | 4 cmds × full | n/a | n/a | n/a |

**Cohort B time-aligned live process-tree peak RSS (`10 ms` cadence):**
- Independent sequential (`isa` / `clif-jit` / `c` / `go`): `198.4` / `79.6` / `74.7` / `95.4 MiB` (overall sequential peak **`198.4 MiB`**, `4` live procs during `isa` link: `faber-full` `175.1` + `clang` `23.3`).
- Independent concurrent `4×w1` (`365.3 ms` wall): **`398.6 MiB`** (`8` simultaneous `faber-full` processes).
- Unified warm (`243.7 ms` wall): **`180.6 MiB`** (`3` live procs: `faber-full` `139.1`, `ld` `25.0`, `clang` `16.5`) — **`-9.0%` vs sequential independent peak (`198.4 MiB`) and `-54.7%` vs concurrent `4×w1` independent peak (`398.6 MiB`)**.

**Cohort B verdict & work accounting:**
- `isa`: `pass` on both Independent (`289.6–337.8 ms`) and Unified (`94.2 ms` target time).
- `clif-jit`: `pass` on both Independent (`78.5–82.1 ms`) and Unified (`10.3 ms` target time).
- `c`: `refused` on both Independent (`68.6–69.9 ms`, `never`) and Unified (`0.53 ms`, `not-yet`).
- `go`: Independent reports `fail` (`115.0–117.5 ms`, `[hir_codec] Go carried external library provider assembly is not yet implemented`), whereas Unified single-unit HIR emission reports `refused (not-yet)` (`0.23 ms`, `go_standalone_import_unsupported`; tracked in `#3541`).
- Every warm hit and partial hit executed all requested backends fresh (`verdicts_reused == false`) with `0` frontend analyses on warm/add-target runs and exact `1`-module reanalysis (`src/helper.fab`) on the leaf edit (`+30 ms` prep delta over full warm hit).

## 5. Cohort C: Cost of Adding Early Static Checks (`libclang` & `go/types`)

Measured via `target/services/bin/probe` (from `#2975`) under `/usr/bin/time -l` on the same host and toolchains (`clang 23.1.5`, `go 1.27.3`), comparing in-process library API checkers (with prebuilt `faber.pch` / Go `imports` archive) against per-case CLI checker spawns:

| Checker | Mode | Cases (`n`) | Rejected | Inner Wall | Proc Wall | First (µs) | Median (µs) | p95 (µs) | CPU `u+s` (ms) | Peak RSS (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C (`libclang` + PCH) | **In-process API** | 40 | 1 | **55.23 ms** | 133.01 ms | 4,668 | **858** | 3,981 | 120 | 54.7 |
| C (`clang -fsyntax-only`) | Per-case CLI | 40 | 1 | 1,321.09 ms | 1,601.20 ms | 34,943 | 32,748 | 36,096 | 1,540 | 51.5 |
| Go (`go/types` + archive) | **In-process API** | 40 | 6 | **5.41 ms** | 51.92 ms | 1,804 | **55** | 276 | 40 | 35.7 |
| Go (`go` CLI) | Per-case CLI | 40 | 6 | 1,434.33 ms | 2,070.57 ms | 134,185 | 10,892 | 138,220 | 9,500 | 165.9 |
| C (`libclang` + PCH) | **In-process API** | 800 | 8 | **731.64 ms** | 833.86 ms | 4,469 | **705** | 1,951 | 830 | 57.8 |
| Go (`go/types` + archive) | **In-process API** | 800 | 121 | **57.37 ms** | 133.45 ms | 2,016 | **46** | 193 | 140 | 43.7 |

**Cost vs. savings analysis:**
- At matched cohort scale (`n=40`), adding both in-process static checks costs **`60.6 ms` inner wall (`184.9 ms` sequential process wall, `160 ms` CPU, `54.7 MiB` C / `35.7 MiB` Go per-checker peak RSS)** — **`23.9x` faster for C** and **`265x` faster for Go** than spawning CLI checkers — and rejects `1` C + `6` Go doomed builds upfront (saving `~6 × 120 ms ≈ 720 ms` of doomed `go build` work, net positive even at `n=40`).
- At full paired reference corpus scale (`n=800`), combined in-process static checks cost **`789.0 ms` inner wall (`0.99 ms/case`, `970 ms` CPU, `57.8 MiB` C / `43.7 MiB` Go per-checker peak RSS)** and reject **`129` doomed builds (`8` C + `121` Go)** before invoking `clang` or `go build` (avoiding `~15+ s` of doomed external compiler work while retaining `100%` error-presence agreement with CLI checks as established in `#2975` / `#3008`).

## 6. Mixed-Duration Metal Scheduling Context (`#3005`)

Complementing the four-target CPU coordinator above, `#3005` landed the production mixed-duration Metal scheduler (`crates/faber/src/commands/corpus/metal_scheduler.rs`) addressing `#2975`'s pure-LPT delayed first-result trade-off (`16.54 s` static shards → `11.45 s` pure cost-descending on `291` Metal fixtures) via `PriorityGuardConfig` (`fast_head_count = 1` for fast first completion, `max_deferrals = 4` anti-starvation aging, and `UnknownCostPlacement::FifoFallback` for cold entries) with per-case `CaseLaunchReceipt` attribution, `retained_buffers_after == 0`, and `SupervisorCostDispatch` integration into `ResidentSupervisor`.

## 7. Follow-Up Issues Blocking Default Promotion

Before `faber corpus --unified` can be considered as a replacement for independent `faber corpus` passes in CI, four concrete issues uncovered by this matched benchmark must be resolved:

- **`#3538`** — `corpus --unified`: order-dependent `clif-jit` refusal after kernel case spawns persistent threads (`5` fwd / `28` rev poisoned cases).
- **`#3539`** — `corpus --unified`: add `check_only` no-entry library fallback (`22` false fails across `isa` + `c`) and `test_only` (`+++ faber test`) dispatch parity.
- **`#3540`** — `corpus --unified`: parallelize per-case prep/emit across bounded workers (closing the `w4` `15.2 s` vs `6.5 s` wall gap) and stream ordered JSONL rows as prefixes finish.
- **`#3541`** — `corpus --unified`: reuse cached C PCH (`c-runtime`) and content-hashed Go runtime (`go-runtime`) in `unified_targets.rs`, and align multi-module Go refusal classification.
