# Cold-Build Ablation Study B6: B2–B5 Separately and Together

- **Tracking**: #321 (part of #303, root #297)
- **Status**: Empirical evidence study (no default compiler, artifact, plugin, or refusal behavior changed)
- **Verdict**: **KEEP** all four cold-build optimizations (**B2** `#317`, **B3** `#318`, **B4** `#319`, **B5** `#320`).
  - Combined (`all_combined`, current production default) cuts median end-to-end `faber build --target wasm` cold time by **45.8–53.1%** across every measured target (`m8`, `m12`, `m36`, `m80`, and `corpus/product/const-list-membership-across-modules`).
  - `m80` compact transport size is **59,147,209 B (59.15 MB)** — **PASS** against the `≤ 65 MB` target (−68.9% vs pretty text).
  - `m80` combined concurrent process-group peak RSS is **3,659.1 MiB median / 3,721.8 MiB max (3.63 GiB)** — well below the **7 GiB** cap, with **+0.0 MiB** swap growth across all 150 timed runs.
  - All 6 modes produce **byte-identical `.wasm` SHA-256 digests**, matching Node runtime outputs (`host.mjs` + `browser.mjs`), and identical rational (`E1765`, exit `65`) and schema-mismatch (`E1933`, exit `70`) refusals.

---

## 1. Context & Objective

Earlier standalone emitter numbers (`21.87 s → 17.00 s` median on `m80`) excluded compiler-side work. Issue #321 asks whether each cold-build optimization earns its cost end-to-end under the **same** reduced local provider carriage baseline (`package_omit_local_providers: true`) and a **fixed** `#290` reader strategy:

| ID | Optimization | Issue | Toggle Mechanism |
| --- | --- | --- | --- |
| **B2** | Compact single-line package HIR printing | #317 | Plugin capabilities shim (`package_compact_hir`) |
| **B3** | Bounded streaming HIR-only staging | #318 | `FABER_INTERNAL_DISABLE_STREAM_STAGING=1` (opt-out) |
| **B4** | Shared preflight package analysis reuse | #319 | `FABER_INTERNAL_DISABLE_PREFLIGHT_REUSE=1` (opt-out) |
| **B5** | Typed in-memory `HirArtifact` rational validation | #320 | `FABER_INTERNAL_DISABLE_TYPED_RATIONAL=1` (opt-out) |

Using one matched release `faber` binary and one matched in-tree `faber-emit-wasm` binary eliminates unrelated commit drift and keeps the `#290` reader strategy 100% constant across every comparison. All three Rust environment toggles are strictly **opt-out-only**: default production behavior is untouched whenever they are unset (or not `"1"`).

---

## 2. Methodology & Environment

| Field | Value |
| --- | --- |
| Base git revision | `91ff4afe` (plus strictly opt-out B3/B4/B5 ablation toggles) |
| HIR schema version | `168` (`crates/radix-hir-fhir/src/artifact.rs`) |
| Compiler binary | `target/release/faber` (`release` profile, SHA-256 `368cb56eff15…`) |
| Plugin binary | In-tree `emitters/wasm` built with the matched release `faber` (SHA-256 `eee5b31f991b…`) |
| Host | `macOS-27.2.1-arm64-arm-64bit-Mach-O`, `arm64` |
| Python / Node | Python `3.13.18` (stdlib only), Node `v24.22.1` |
| Carriage policy | Fixed reduced carriage (`package_omit_local_providers: true`) across all 6 modes |
| Repeat schedule | **5 interleaved repeats** per mode, round-robin shifted by `repeat % 6` |
| Memory watchdog | `ps` PGID polling every `15 ms`; abort caps `7.0 GiB` concurrent RSS, `256.0 MiB` swap Δ |
| Instrumentation | `FABER_PHASE_COUNTS_PATH` recorded on every repeat; verified by strict contract checks |

### Evaluated Modes

1. `baseline`: B2=off, B3=off, B4=off, B5=off (pretty HIR, buffered staging, duplicate preflight+prepare analysis, text `decode_sexp` rational check).
2. `b2_compact`: B2=on, B3/B4/B5=off.
3. `b3_streaming`: B3=on, B2/B4/B5=off.
4. `b4_preflight`: B4=on, B2/B3/B5=off.
5. `b5_rational`: B5=on, B2/B3/B4=off.
6. `all_combined`: B2=on, B3=on, B4=on, B5=on (zero disable env vars — current production default).

### Reproduction Commands

```sh
# 1. Build matched release compiler and in-tree wasm plugin outside the repo
cargo build --release --locked -p faber
TMP_PLUGIN="$(mktemp -d)"
target/release/faber build --release emitters/wasm --out-dir "$TMP_PLUGIN"

# 2. Run harness unit tests
python3 -B -m unittest -v emitters/wasm/tests/test_bench_cold_ablation.py

# 3. Run full 5-repeat interleaved ablation matrix
python3 -B emitters/wasm/tests/bench_cold_ablation.py \
  --faber target/release/faber \
  --plugin "$TMP_PLUGIN/faber-emit-wasm" \
  --profiles m8,m12,m36,m80 \
  --package corpus/product/const-list-membership-across-modules \
  --repeats 5 \
  --max-rss-gib 7.0 \
  --max-swap-delta-mib 256.0 \
  --json-out /tmp/faber-b6-full.json \
  --markdown-out /tmp/faber-b6-full.md
```

Transport sizes are captured separately using a capabilities shim so timed invocations never pay capture-copy or provider-scan overhead. Note on transient host contention: during the `m36` repeat 4 and `m80` segments, background host load rose (`load avg` `12–24`), introducing outliers (notably `m80` `b3_streaming` `r2=40.088s` and `b5_rational` `r1=29.624s, r2=28.358s`). Raw repeats, medians, **and** minimums are reported explicitly below rather than dropping any sample.

---

## 3. Transport Size Measurements

| Target | Modules | Pretty Total (B) | Compact Total (B) | Compact / Pretty | Docs Pretty → Compact (B) | `package.json` (B) | Largest Doc Pretty → Compact (B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m8-x2-b535` | 8 | 17,569,635 | 5,341,975 | 30.4% | 17,566,357 → 5,338,697 | 3,278 | 2,379,045 → 743,239 |
| `m12-x4-b535` | 12 | 27,008,734 | 8,273,556 | 30.6% | 27,003,648 → 8,268,470 | 5,086 | 2,422,265 → 753,419 |
| `m36-x4-b535` | 36 | 84,152,082 | 26,046,632 | 31.0% | 84,135,022 → 26,029,572 | 17,060 | 2,462,396 → 771,848 |
| `m80-x5-b535` | 80 | 190,112,953 | 59,147,209 | 31.1% | 190,071,779 → 59,106,035 | 41,174 | 2,528,402 → 800,268 |
| `const-list-membership-across-modules` | 3 | 1,200,252 | 264,950 | 22.1% | 1,199,221 → 263,919 | 1,031 | 1,170,073 → 245,623 |

- **`m80` compact ≤ 65 MB target**: **PASS** (`59.15 MB`, **5.85 MB** below target, **−68.9%** vs pretty text).
- `largest_doc` matches `peak_pending_document_bytes` (+72 B `.fab` header) whenever B3 streaming is enabled.

---

## 4. End-to-End Cold-Build Ablation Results

Every table reports all 5 interleaved raw wall times, median wall time (and delta vs `baseline`), median parent/child/concurrent PGID peak RSS, maximum observed swap delta, and verified phase counts (`preflight/prepare` analyses, `hir_document_decodes/hir_artifact_validations`, `peak_pending_document_bytes`, and `transport_bytes_written`). All runs recorded `plugin.capability_probes = 1`, `plugin.launches = 1`, and `transport.manifest_writes = 1`.

### 4.1 `m8-x2-b535` (8 modules, `rat_tt = 18`, `.wasm` `sha256: 5bc9e46d9875…`)

| Mode | Raw wall (s) | Median (s) | Min (s) | Δ vs base | Parent RSS (MiB) | Child RSS (MiB) | Conc RSS (MiB) | Max Conc (MiB) | Max swap Δ (MiB) | Analyses (pre/prep) | Decodes / Val | Peak pending (B) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `baseline (all off)` | 1.318, 1.225, 1.355, 1.227, 1.225 | 1.227 | 1.225 | — | 196.3 | 206.8 | 403.1 | 536.6 | +0.0 | 1/1 | 8/0 | 17,566,933 |
| `+B2 compact (#317)` | 1.132, 0.981, 1.096, 0.990, 0.970 | 0.990 | 0.970 | -0.237s (-19.3%) | 176.5 | 182.8 | 361.1 | 482.2 | +0.0 | 1/1 | 8/0 | 5,339,273 |
| `+B3 streaming (#318)` | 1.361, 1.206, 1.246, 1.269, 1.217 | 1.246 | 1.206 | +0.018s (+1.5%) | 185.8 | 204.9 | 389.3 | 512.0 | +0.0 | 1/1 | 8/0 | 2,379,117 |
| `+B4 preflight (#319)` | 0.989, 0.868, 0.908, 0.882, 0.881 | 0.882 | 0.868 | -0.345s (-28.1%) | 191.2 | 208.8 | 402.8 | 526.1 | +0.0 | 1/0 | 8/0 | 17,566,933 |
| `+B5 rational (#320)` | 1.262, 1.155, 1.193, 1.214, 1.248 | 1.214 | 1.155 | -0.013s (-1.1%) | 189.3 | 211.8 | 404.3 | 516.4 | +0.0 | 1/1 | 0/8 | 17,566,933 |
| `all (B2+B3+B4+B5)` | 0.682, 0.617, 0.643, 0.626, 0.638 | 0.638 | 0.617 | **-0.589s (-48.0%)** | 162.9 | 180.7 | 354.9 | 470.5 | +0.0 | 1/0 | 0/8 | 743,311 |

### 4.2 `m12-x4-b535` (12 modules, `rat_tt = 24`, `.wasm` `sha256: 3b56ca4ebd14…`)

| Mode | Raw wall (s) | Median (s) | Min (s) | Δ vs base | Parent RSS (MiB) | Child RSS (MiB) | Conc RSS (MiB) | Max Conc (MiB) | Max swap Δ (MiB) | Analyses (pre/prep) | Decodes / Val | Peak pending (B) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `baseline (all off)` | 1.929, 1.818, 1.784, 1.831, 1.834 | 1.831 | 1.784 | — | 259.3 | 369.4 | 633.9 | 758.9 | +0.0 | 1/1 | 12/0 | 27,004,512 |
| `+B2 compact (#317)` | 1.608, 1.433, 1.460, 1.449, 1.435 | 1.449 | 1.433 | -0.381s (-20.8%) | 229.1 | 285.9 | 518.0 | 634.2 | +0.0 | 1/1 | 12/0 | 8,269,334 |
| `+B3 streaming (#318)` | 1.893, 1.802, 1.825, 1.775, 1.800 | 1.802 | 1.775 | -0.028s (-1.6%) | 245.3 | 322.7 | 553.8 | 679.4 | +0.0 | 1/1 | 12/0 | 2,422,337 |
| `+B4 preflight (#319)` | 1.385, 1.307, 1.325, 1.359, 1.357 | 1.357 | 1.307 | -0.474s (-25.9%) | 255.5 | 320.3 | 578.5 | 729.0 | +0.0 | 1/0 | 12/0 | 27,004,512 |
| `+B5 rational (#320)` | 1.924, 1.694, 1.710, 1.743, 1.757 | 1.743 | 1.694 | -0.088s (-4.8%) | 252.6 | 324.6 | 578.3 | 815.8 | +0.0 | 1/1 | 0/12 | 27,004,512 |
| `all (B2+B3+B4+B5)` | 1.024, 0.919, 0.907, 0.915, 0.902 | 0.915 | 0.902 | **-0.915s (-50.0%)** | 216.2 | 283.0 | 523.6 | 627.8 | +0.0 | 1/0 | 0/12 | 753,491 |

### 4.3 `m36-x4-b535` (36 modules, `rat_tt = 60`, `.wasm` `sha256: d4d5c939edcc…`)

| Mode | Raw wall (s) | Median (s) | Min (s) | Δ vs base | Parent RSS (MiB) | Child RSS (MiB) | Conc RSS (MiB) | Max Conc (MiB) | Max swap Δ (MiB) | Analyses (pre/prep) | Decodes / Val | Peak pending (B) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `baseline (all off)` | 5.587, 5.420, 5.744, 5.475, 9.352 | 5.587 | 5.420 | — | 676.9 | 1,062.8 | 1,849.0 | 1,944.7 | +0.0 | 1/1 | 36/0 | 84,137,614 |
| `+B2 compact (#317)` | 4.403, 4.248, 4.311, 5.323, 8.929 | 4.403 | 4.248 | -1.184s (-21.2%) | 586.4 | 1,131.7 | 1,755.1 | 1,873.8 | +0.0 | 1/1 | 36/0 | 26,032,164 |
| `+B3 streaming (#318)` | 5.506, 5.408, 5.559, 7.070, 11.928 | 5.559 | 5.408 | -0.028s (-0.5%) | 624.9 | 1,244.8 | 1,828.3 | 1,981.9 | +0.0 | 1/1 | 36/0 | 2,462,468 |
| `+B4 preflight (#319)` | 4.104, 3.999, 4.075, 3.963, 7.967 | 4.075 | 3.963 | -1.512s (-27.1%) | 633.8 | 1,135.2 | 1,771.8 | 1,898.7 | +0.0 | 1/0 | 36/0 | 84,137,614 |
| `+B5 rational (#320)` | 5.197, 5.155, 5.476, 5.183, 7.337 | 5.197 | 5.155 | -0.390s (-7.0%) | 652.6 | 1,193.9 | 1,935.2 | 1,973.3 | +0.0 | 1/1 | 0/36 | 84,137,614 |
| `all (B2+B3+B4+B5)` | 2.783, 2.670, 2.829, 2.698, 4.163 | 2.783 | 2.670 | **-2.804s (-50.2%)** | 543.1 | 991.1 | 1,570.3 | 1,660.1 | +0.0 | 1/0 | 0/36 | 771,920 |

### 4.4 `m80-x5-b535` (80 modules, `rat_tt = 126`, `.wasm` `sha256: d563b869f1a4…`)

| Mode | Raw wall (s) | Median (s) | Min (s) | Δ vs base (med / min) | Parent RSS (MiB) | Child RSS (MiB) | Conc RSS (MiB) | Max Conc (MiB) | Max swap Δ (MiB) | Analyses (pre/prep) | Decodes / Val | Peak pending (B) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `baseline (all off)` | 23.680, 24.108, 14.598, 17.584, 17.179 | 17.584 | 14.598 | — | 1,478.0 | 2,695.7 | 4,136.6 | 4,385.4 | +0.0 | 1/1 | 80/0 | 190,077,539 |
| `+B2 compact (#317)` | 26.814, 15.807, 11.623, 11.728, 16.223 | 15.807 | 11.623 | -10.1% / -20.4% | 1,241.4 | 2,537.2 | 3,780.7 | 3,989.4 | +0.0 | 1/1 | 80/0 | 59,111,795 |
| `+B3 streaming (#318)` | 23.302, 22.163, 40.088, 20.430, 14.357 | 22.163 | 14.357 | +26.0%* / -1.7% | 1,319.2 | 2,753.4 | 3,992.6 | 4,214.9 | +0.0 | 1/1 | 80/0 | 2,528,474 |
| `+B4 preflight (#319)` | 12.008, 18.271, 16.436, 18.152, 13.220 | 16.436 | 12.008 | -6.5% / -17.7% | 1,337.6 | 2,820.4 | 4,176.8 | 4,248.4 | +0.0 | 1/0 | 80/0 | 190,077,539 |
| `+B5 rational (#320)` | 16.954, 29.624, 28.358, 16.093, 18.002 | 18.002 | 16.093 | +2.4%* / +10.2%* | 1,473.2 | 2,780.1 | 4,248.5 | 4,324.8 | +0.0 | 1/1 | 0/80 | 190,077,539 |
| `all (B2+B3+B4+B5)` | 11.183, 19.566, 6.394, 7.208, 8.241 | 8.241 | 6.394 | **-53.1% / -56.2%** | 1,147.4 | 2,459.2 | 3,659.1 | 3,721.8 | +0.0 | 1/0 | 0/80 | 800,340 |

\* Contention note: `m80` ran under active background host load (`load avg` `12–24`), spiking `b3_streaming` (`r2=40.088s`) and `b5_rational` (`r1=29.624s, r2=28.358s`). Across the uncontended `m8`/`m12`/`m36` runs, B3 is neutral (`−1.6%` to `+1.5%`) and B5 improves monotonically (`−1.1% → −4.8% → −7.0%`). Even with contention included, `all_combined` still beats `baseline` by **−9.343 s (−53.1%)** median and peaks at **3.63 GiB** concurrent RSS (vs 7.0 GiB cap).

### 4.5 Real Public Package: `corpus/product/const-list-membership-across-modules` (3 modules, `rat_tt = 9`, `.wasm` `sha256: 2750f5532db7…`)

| Mode | Raw wall (s) | Median (s) | Min (s) | Δ vs base | Parent RSS (MiB) | Child RSS (MiB)† | Conc RSS (MiB) | Max Conc (MiB) | Max swap Δ (MiB) | Analyses (pre/prep) | Decodes / Val | Peak pending (B) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `baseline (all off)` | 0.573, 0.216, 0.191, 0.190, 0.196 | 0.196 | 0.190 | — | 71.2 | 0.0 | 71.2 | 195.9 | +0.0 | 1/1 | 3/0 | 1,199,437 |
| `+B2 compact (#317)` | 0.264, 0.198, 0.185, 0.188, 0.187 | 0.188 | 0.185 | -0.008s (-3.9%) | 73.4 | 0.0 | 74.6 | 196.3 | +0.0 | 1/1 | 3/0 | 264,135 |
| `+B3 streaming (#318)` | 0.373, 0.196, 0.206, 0.190, 0.194 | 0.196 | 0.190 | -0.000s (-0.1%) | 72.8 | 0.0 | 72.8 | 199.5 | +0.0 | 1/1 | 3/0 | 1,170,145 |
| `+B4 preflight (#319)` | 0.463, 0.141, 0.139, 0.135, 0.142 | 0.141 | 0.135 | -0.055s (-27.9%) | 76.2 | 10.3 | 86.5 | 200.4 | +0.0 | 1/0 | 3/0 | 1,199,437 |
| `+B5 rational (#320)` | 0.599, 0.204, 0.187, 0.187, 0.191 | 0.191 | 0.187 | -0.005s (-2.7%) | 71.5 | 0.0 | 71.5 | 202.2 | +0.0 | 1/1 | 0/3 | 1,199,437 |
| `all (B2+B3+B4+B5)` | 0.424, 0.141, 0.106, 0.104, 0.104 | 0.106 | 0.104 | **-0.090s (-45.8%)** | 66.7 | 0.0 | 66.7 | 195.0 | +0.0 | 1/0 | 0/3 | 245,695 |

† On this 3-module package the plugin finishes faster than the `15 ms` `ps` sampling interval on most repeats, so sampled `child_peak_rss_mib` is `0.0`.

---

## 5. Semantic & Refusal Parity (Separate from Performance)

- **Output determinism & cross-mode equality**: Every `(target, mode)` produced the exact same `.wasm` SHA-256 across all 5 repeats, and all 6 modes agreed byte-for-byte on every target:
  - `m8-x2-b535`: `5bc9e46d9875dbcb02141764710a49eed17b921e439a36f079448995ebd1432f`
  - `m12-x4-b535`: `3b56ca4ebd14983304a861e8997d6d8be7dd0787b6850dc21cbaaf8f607907f4`
  - `m36-x4-b535`: `d4d5c939edcc17f4e3694e04bb3c8f130cf8d6062275184079496b2396752465`
  - `m80-x5-b535`: `d563b869f1a4aefaafd5ebca0f777e0fa6bf1abcd401c8ec43d944b7c33eed0f`
  - `const-list-membership-across-modules`: `2750f5532db7fc4c020a75f4c6d0293b00d7872eaa2442563f57ea307a7e963e`
- **Runtime parity**: All four diamond profiles passed `host.mjs` and `browser.mjs` execution (checksum, `@ answer` routes, and missing-route error parity). `corpus/product/const-list-membership-across-modules` executed under `host.mjs` and emitted the exact four oracle booleans (`true`, `false`, `true`, `false`).
- **Refusal parity (identical across all 6 modes)**:
  - **Rational package (`supports_rational: false`)**: exit code `65`, `error: error[E1765]: code generation failed: rational is not supported on the wasm target`.
  - **Schema mismatch (`hir: 167` vs host `168`)**: exit code `70`, `error: error[E1933] target=wasm tier=hir plugin_schema=167 host_schema=168 route=single-input: plugin expects hir schema version 167, this faber emits 168 on the single-input route`.

---

## 6. Per-Optimization Keep / Reject Verdicts

| Optimization | Measured Effect | Verdict | Rationale |
| --- | --- | :---: | --- |
| **B2 compact HIR (`#317`)** | **−68.9% to −77.9%** transport bytes (`m80`: **59.15 MB ≤ 65 MB PASS**); **−19.3% to −21.2%** uncontended wall time (`m80`: −10.1% med / −20.4% min); **−5.1% to −18.3%** concurrent RSS (`m80`: −355.9 MiB). | **KEEP** | Largest transport & memory reduction plus strong wall-time win; hits the m80 ≤65 MB target with 5.85 MB margin. |
| **B3 streaming staging (`#318`)** | **−86.5% to −98.7%** peak pending staging bytes alone (`m80` combined: **−99.6%**, `800 KB` vs `190.1 MB`); parent RSS **−10.5 to −158.8 MiB**; neutral wall time on uncontended runs (`−1.6%` to `+1.5%`, `m80` min `−1.7%`). | **KEEP** | Eliminates `O(total)` buffered staging memory for near-zero runtime cost; `m80` median outlier (`r2=40.1s`) reflects host load, not staging overhead. |
| **B4 shared preflight reuse (`#319`)** | **−25.9% to −28.1%** wall time across every uncontended target (`m8`, `m12`, `m36`, real package); `prepare.analyses: 1 → 0`. | **KEEP** | Largest single wall-time win; removes an entire redundant full-package analysis pass on every build. |
| **B5 typed rational validation (`#320`)** | **−1.1% (`m8`) → −4.8% (`m12`) → −7.0% (`m36`)** wall time; eliminates **100%** of redundant `decode_sexp` HIR round-trips (`80 → 0` on `m80`) with identical refusal semantics. | **KEEP** | Clean, scaling wall-time win that removes dead parse work; `m80` median (`+2.4%`) was skewed by two contention spikes (`r1=29.6s, r2=28.4s`). |
| **Combined `B2+B3+B4+B5`** | **−45.8% to −53.1%** median wall time (`m80`: **17.584 s → 8.241 s**, min **6.394 s**); `m80` concurrent peak RSS **3.57 GiB med / 3.63 GiB max** (≪ 7 GiB); **+0.0 MiB** swap Δ; **59.15 MB** transport. | **KEEP ALL** | Gains are nearly linearly additive because the four changes hit disjoint cost centers (analysis, wire volume, staging buffers, and rational decoding). |

---

## 7. Follow-Up Notes

- Downstream BFAB H2 / binary-wire proposals should benchmark against the **`all_combined`** compact baseline (**59.15 MB**, **8.241 s med / 6.394 s min**, **3.57 GiB** concurrent RSS on `m80`), not the historical pretty/full-carriage numbers.
- If a quiet-host re-run of `m80` alone is desired to tighten the confidence interval on B3/B5 medians, re-run the reproduction command in §2 with `--profiles m80`.
- The three `FABER_INTERNAL_DISABLE_*` toggles remain strictly opt-out-only for reproducible ablation testing; they may be removed once no longer needed by evidence suites.
