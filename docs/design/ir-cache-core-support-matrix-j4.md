# IR Cache J4: Core Opt-In Support Matrix & Performance Evidence

- **Tracking**: #365 (Epic J, root #297)
- **Status**: Published core opt-in support matrix (no compiler, artifact, plugin, or cache default behavior changed)
- **Default behavior**: **Unchanged.** The v1 local IR cache is strictly **opt-in** via `FABER_IR_CACHE=1` (accepted truthy values: `1`, `true`, `yes`, `on`, trimmed ASCII case-insensitive). When `FABER_IR_CACHE` is unset or falsy, zero `target/faber/ir/v1` cache state is read or created.
- **Core independence**: This support decision is **independent of BFAB**, wider Epic G body-level reuse cases, and optional IR tiers (Epic I). Per the BFAB v1 production decision study (`H6`, #355; [bfab-production-decision-h6.md](bfab-production-decision-h6.md)), BFAB recorded **`REVISE`** and remains experimental (`FABER_EXPERIMENTAL_BFAB=1`); **compact single-line HIR text (`package_compact_hir`, #317)** remains the production wire and cache format.

---

## 1. Executive Summary

With cold-build optimizations (`B6`, #321), exact no-op persistence (`D5`, #332), and mixed-module incremental builds (`F1` #338 + `F2` #339 + `F6` #344) landed on `main` (`67b312b1`), the opt-in core v1 IR cache supports **whole-package `build` and `emit` targeting `wasm`** through a reduced HIR-only emitter plugin (`package_omit_local_providers: true`, HIR schema `168`):

| Mode | Work Actually Skipped (8–36 Module Diamonds) | Compiler Parent RSS Impact (`m36`) |
| --- | --- | --- |
| **Warm no-op (`D5`)** | `0` analyzed, `0` encoded, `0` decodes, `0` blob writes/rewrites; stages isolated transport view & invokes plugin | `548.3 → 58.2 MiB` (**9.4× lower**) |
| **Local leaf body edit (`F2`)** | `1/N` analyzed, `(N-1)/N` summary-skipped, `0` lazily reloaded, `0` HIR decodes, `1/N` encoded, `(N-1)/N` transport-reused | `548.3 → 194.5 MiB` (**2.8× lower**) |
| **Mid-tier helper edit (`F6`)** | `1/N` analyzed, `1/N` lazily reloaded (`leaf.fab`), `(N-2)/N` summary-skipped, `1/N` encoded, `(N-1)/N` transport-reused | `548.3 → 200.5 MiB` (**2.7× lower**) |
| **Root edit (`F6`)** | `1/N` analyzed, `(N-1)/N` lazily reloaded, `0` skipped, `1/N` encoded, `(N-1)/N` transport-reused | `548.3 → 277.9 MiB` (**2.0× lower**) |
| **External library edit (`F1`)** | `N/N` analyzed, `0` skipped, `0` reloaded, **partial transport reuse** on unaffected modules (`E=N/2`, `R=N/2` in diamonds) | Unchanged (`563.3 MiB`) |
| **Interface / signature edit** | Fails closed before skipping/reloading; exact clean diagnostic parity | Refused early (`152.5 MiB`, exit `65`) |

All other CLI commands (`check`, `test`), non-`wasm` targets (`clif`, native, etc.), standalone single-file builds/emits, full-carriage old plugins (`package_omit_local_providers: false`), warning-bearing builds, and stdin/`--library`/`--cache` routes are **intentionally unsupported or ineligible** in v1 and fall back cleanly with zero cache store created.

---

## 2. Explicit Command × Tier Support Matrix

Measured with `emitters/wasm/tests/verify_core_support_matrix_j4.py` (`probes=17/17 PASS`, zero source mutations, `+0.0 MiB` swap delta across all runs):

| Command | Target / Profile | `FABER_IR_CACHE` | Support Status | Exact Hit | Store Created | Exit | Observed Behavior & Parity |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| `build` | `wasm` package (reduced HIR-only) | unset | **Opt-in only** | No | No | `0` | Default behavior unchanged; no `target/faber/ir/v1` created. |
| `build` | `wasm` package (reduced HIR-only) | `1` | **Supported** | Yes | Yes | `0` | Exact hit (`D5`), transport reuse (`F1`), summary skip (`F2`), lazy reload (`F6`); byte-exact `.wasm`. |
| `build` | `wasm` package (reduced HIR-only) | `1` + `BYPASS=1` | **Bypass** | No | Retained (no write) | `0` | `last_miss_reason="bypassed"`, `exact_hits=0`, `generations_published=0`; byte-exact `.wasm`. |
| `emit` | `wasm` package (reduced HIR-only) | `1` | **Supported** | Yes | Yes | `0` | Same `D5`/`F1`/`F2`/`F6` pipeline as `build`; byte-exact `.wasm` output parity. |
| `build` | `wasm` standalone single-file | `1` | **Unsupported** | No | No | `0` | `is_v1_route_candidate` returns `false`; no store created; byte-exact `.wasm` vs clean. |
| `emit` | `wasm` standalone single-file | `1` | **Unsupported** | No | No | `0` | No store created; byte-exact `.wasm` vs clean. |
| `build` | `wasm` package (old plugin, `package_omit_local_providers: false`) | `1` | **Ineligible** | No | No | `0` | `last_miss_reason="full provider carriage is not eligible for v1 reuse"`; byte-exact `.wasm`. |
| `build` | `wasm` package (schema mismatch, `hir` `167` vs host `168`) | `1` | **Refused** | No | No | `70` | `error[E1933]` before plugin launch (`plugin.launches=0`); empty store. |
| `build` | `wasm` package (bit-flipped cached blob) | `1` | **Fail-open heal** | No | Healed | `0` | Corrupt blob rejected safely (`exact_hits=0`), clean rebuild republished, byte-exact `.wasm`. |
| `build` | `wasm` package (warning-bearing, e.g. `W0046`) | `1` | **Ineligible** | No | No | `0` | Refuses v1 publication (`generations_published=0`, empty store); byte-exact `.wasm`. |
| `build` | `wasm` package (`+++ signature` trailer) | `1` | **Unregistered / refused** | No | No | `65` | Live frontmatter scanner does not yet register `+++ signature`; bytes/SHA-256 unchanged, empty store (see §5.2). |
| `build` | `clif` package | `1` | **Unsupported** | No | No | `0` | Clif path ignores `FABER_IR_CACHE`; no `target/faber/ir/v1` created. |
| `build` | `clif` standalone single-file | `1` | **Unsupported** | No | No | `0` | Clif path ignores `FABER_IR_CACHE`; no `target/faber/ir/v1` created. |
| `check` | package | `1` | **Unsupported** | No | No | `0` | No IR cache hooks in `check`; identical stdout/stderr/exit vs clean; no store created. |
| `check` | standalone single-file | `1` | **Unsupported** | No | No | `0` | No IR cache hooks in `check`; identical stdout/stderr/exit vs clean; no store created. |
| `test` | package (`+++ faber test`) | `1` | **Unsupported** | No | No | `0` | No IR cache hooks in `test`; no store created; passes with identical exit status. |
| `test` | standalone single-file (`+++ faber test`) | `1` | **Unsupported** | No | No | `0` | No IR cache hooks in `test`; no store created; passes with identical exit status. |
| `build`/`emit` | `wasm` `--library`, `--cache`, or stdin | `1` | **Unsupported (code-verified)** | No | No | — | Excluded by `is_v1_route_candidate` (`crates/faber/src/commands/ir_cache_driver.rs:102-110`). |
| `build`/`emit` | `wasm` + `FABER_EXPERIMENTAL_BFAB=1` | `1` | **Unmeasured / bypassed for F2/F6** | — | — | — | Frontend skip is disabled when `experimental_bfab_enabled()` (`emitter_plugin.rs:1166`); `H6` #355 verdict is `REVISE`. |

---

## 3. Environment & Reproduction Commands

| Field | Value |
| --- | --- |
| Git revision | `67b312b1` (`feat(ir-cache): integrate validated lazy body reload for mixed package builds (#344) (#527)`) |
| Compiler binary | `target/release/faber` (`faber 1.40.0`, SHA-256 prefix `9a956987f2fc`) |
| Wasm emitter plugin | In-tree `emitters/wasm` built with matched release `faber` outside repo (SHA-256 prefix `0fbdc4a8edb0`) |
| Negotiated capabilities | `protocol_version: 1`, `target: "wasm"`, `input_tiers: ["hir"]`, `schema_versions: {"hir": 168}`, `package_omit_local_providers: true`, `package_compact_hir: true`, `supports_package: true`, `supports_build: true` |
| Host | `Darwin 27.2.0`, `arm64`, Apple M5 Max, 18 cores, `128.0 GiB` RAM |
| Runtimes | Python `3.13.18` (stdlib only), Node `v24.22.1` |
| Isolation | Isolated temporary `HOME` per run (`<HOME>/.faber/emitters/faber-emit-wasm`); user `~/.faber/` never read or modified |

```sh
# 1. Build matched release compiler and in-tree Wasm emitter plugin outside the repo
cargo build --release --locked -p faber
TMP_PLUGIN="$(mktemp -d)"
./target/release/faber build -t clif -o "$TMP_PLUGIN" emitters/wasm

# 2. Run harness unit tests
python3 -B -m unittest -v emitters/wasm/tests/test_verify_core_support_matrix_j4.py

# 3. Full 3-repeat matrix (m8-x2-b16, m8, m12, m36 + real package + probes + #298/#299 fixtures)
python3 -B emitters/wasm/tests/verify_core_support_matrix_j4.py \
  --faber ./target/release/faber \
  --plugin "$TMP_PLUGIN/faber-emit-wasm" \
  --profiles 2:2:16,m8,m12,m36 \
  --package corpus/product/const-list-membership-across-modules \
  --complexity-budget 1000 \
  --repeats 3 \
  --max-rss-gib 8.0 \
  --max-swap-delta-mib 256.0 \
  --timeout-s 240 \
  --json-out <REPORT_JSON> \
  --markdown-out <REPORT_MD>

# 4. Fast smoke verification (1 repeat, probes + m8-x2-b16 + real package + #298/#299 fixtures)
python3 -B emitters/wasm/tests/verify_core_support_matrix_j4.py \
  --faber ./target/release/faber \
  --plugin "$TMP_PLUGIN/faber-emit-wasm" \
  --profiles 2:2:16 \
  --package corpus/product/const-list-membership-across-modules \
  --repeats 1 \
  --json-out <VERIFY_JSON> \
  --markdown-out <VERIFY_MD>
```

---

## 4. Matched Empirical Benchmark Results (3 Repeats Each)

Every valid scenario passed Node runtime verification (`host.mjs` + `browser.mjs` checksum and `@ answer` routes for baseline diamonds; exact stdout parity against isolated clean builds for mutated diamonds and real packages), recorded **byte-identical `.wasm` SHA-256 across all repeats**, maintained **`+0.0 MiB` swap delta**, and left **`0` lingering pins** and **unchanged authored `.fab` SHA-256 digests**.

> **Host contention note:** Concurrent background load was present during parts of the 3-repeat `m8`/`m12`/`m36` sweep, widening wall-time spread (especially on `m36`). All raw repeat values and medians are reported transparently below rather than dropping outliers. Phase counters and parent compiler RSS remain deterministic across every repeat. For quiet-host baseline speedups of the individual landed milestones, see `B6` (`#321`: `m80` cold `17.584 s → 8.241 s`, −53.1%) and `D5` (`#332`: `m80` warm `3.701 s` vs clean `8.753 s`, `2.37×`; parent RSS `1.119 → 0.085 GiB`).

Column legend: `A` = `modules_analyzed`, `S` = `modules_skipped_frontend`, `L` = `modules_reloaded_lazy`, `E` = `hir_snapshots_encoded`, `D` = `hir_document_decodes`, `R` = `transport_modules_reused`, `H` = `exact_hits`, `BW/BD` = `blobs_written / blobs_deduped`. Every run reported `lazy_reload_fallbacks = 0`.

### 4.1 `m8-x2-b16` (8 modules, natively warning-free)

| Scenario | Median (s) | Raw Repeats (s) | Peak RSS (MiB) | Parent / Child (MiB) | Swap Δ (MiB) | `A / S / L` | `E / D / R` | `H / BW / BD` | Store (B) | Exit | `.wasm` SHA-256 |
| --- | ---: | --- | ---: | :---: | ---: | :---: | :---: | :---: | ---: | :---: | --- |
| `clean` | 0.351 | `0.351, 0.308, 0.487` | 120.8 | `93.6 / 0.0` | +0.0 | `8 / 0 / 0` | `8 / 0 / 0` | `0 / 0 / 0` | 0 | `0` | `df5ca9d7adf0` |
| `cold` | 0.433 | `0.415, 0.433, 0.657` | 112.9 | `94.7 / 18.7` | +0.0 | `8 / 0 / 0` | `8 / 0 / 0` | `0 / 9 / 0` | 701,342 | `0` | `df5ca9d7adf0` |
| `warm_noop` | **0.116** | `0.109, 0.116, 0.136` | **19.3** | **`19.3 / 0.0`** | +0.0 | **`0 / 0 / 0`** | **`0 / 0 / 0`** | **`1 / 0 / 0`** | 701,342 | `0` | `df5ca9d7adf0` |
| `leaf_body_edit` (`F2`) | 0.240 | `0.233, 0.240, 0.329` | 78.2 | `59.9 / 18.4` | +0.0 | **`1 / 7 / 0`** | **`1 / 0 / 7`** | `0 / 2 / 7` | 879,390 | `0` | `c5a9ef3792a2` |
| `mid_helper_edit` (`F6`) | 0.249 | `0.230, 0.249, 0.412` | 74.3 | `60.5 / 14.2` | +0.0 | **`1 / 6 / 1`** | **`1 / 1 / 7`** | `0 / 2 / 7` | 879,774 | `0` | `2adc5092bee3` |
| `root_edit` (`F6`) | 0.448 | `0.288, 0.448, 0.888` | 79.5 | `79.5 / 0.0` | +0.0 | **`1 / 0 / 7`** | **`1 / 7 / 7`** | `0 / 2 / 7` | 1,115,442 | `0` | `2595dd182697` |
| `interface_signature_edit` | 0.135 | `0.068, 0.173, 0.135` | 9.8 | `9.8 / 0.0` | +0.0 | `0 / 0 / 0`* | `0 / 0 / 0` | `0 / 0 / 0` | 703,702 | `65` | (refused) |
| `external_edit` (`F1`) | 0.563 | `0.447, 0.563, 1.215` | 114.2 | `98.0 / 16.2` | +0.0 | `8 / 0 / 0` | **`4 / 0 / 4`** | `0 / 5 / 4` | 1,274,647 | `0` | `83eef0071494` |

### 4.2 `m8` (`2:2:535`, 8 modules, ephemeral `[check] complexity-budget = 1000`)

| Scenario | Median (s) | Raw Repeats (s) | Peak RSS (MiB) | Parent / Child (MiB) | Swap Δ (MiB) | `A / S / L` | `E / D / R` | `H / BW / BD` | Store (B) | Exit | `.wasm` SHA-256 |
| --- | ---: | --- | ---: | :---: | ---: | :---: | :---: | :---: | ---: | :---: | --- |
| `clean` | 2.965 | `2.862, 3.874, 2.965` | 372.8 | `168.1 / 191.0` | +0.0 | `8 / 0 / 0` | `8 / 0 / 0` | `0 / 0 / 0` | 0 | `0` | `e39e402189bc` |
| `cold` | 3.776 | `3.776, 4.350, 2.827` | 360.3 | `168.0 / 193.2` | +0.0 | `8 / 0 / 0` | `8 / 0 / 0` | `0 / 9 / 0` | 5,481,098 | `0` | `e39e402189bc` |
| `warm_noop` | **1.236** | `1.236, 2.316, 0.654` | **228.6** | **`29.8 / 198.8`** | +0.0 | **`0 / 0 / 0`** | **`0 / 0 / 0`** | **`1 / 0 / 0`** | 5,481,098 | `0` | `e39e402189bc` |
| `leaf_body_edit` (`F2`) | 1.770 | `1.770, 2.676, 0.816` | 277.8 | `88.4 / 191.8` | +0.0 | **`1 / 7 / 0`** | **`1 / 0 / 7`** | `0 / 2 / 7` | 6,340,633 | `0` | `646cbf20fbd8` |
| `mid_helper_edit` (`F6`) | 2.090 | `2.090, 2.830, 0.810` | 288.5 | `95.7 / 191.3` | +0.0 | **`1 / 6 / 1`** | **`1 / 1 / 7`** | `0 / 2 / 7` | 6,341,131 | `0` | `b31e56c1a8be` |
| `root_edit` (`F6`) | 2.004 | `3.221, 2.004, 1.151` | 305.0 | `116.2 / 188.9` | +0.0 | **`1 / 0 / 7`** | **`1 / 7 / 7`** | `0 / 2 / 7` | 5,894,170 | `0` | `e053f312029a` |
| `interface_signature_edit` | 0.221 | `0.303, 0.221, 0.182` | 50.1 | `50.1 / 0.0` | +0.0 | `0 / 0 / 0`* | `0 / 0 / 0` | `0 / 0 / 0` | 5,483,458 | `65` | (refused) |
| `external_edit` (`F1`) | 3.375 | `4.483, 3.375, 1.735` | 361.7 | `170.5 / 191.2` | +0.0 | `8 / 0 / 0` | **`4 / 0 / 4`** | `0 / 5 / 4` | 8,103,770 | `0` | `c0c7c51cf795` |

### 4.3 `m12` (`4:4:535`, 12 modules, ephemeral `[check] complexity-budget = 1000`)

| Scenario | Median (s) | Raw Repeats (s) | Peak RSS (MiB) | Parent / Child (MiB) | Swap Δ (MiB) | `A / S / L` | `E / D / R` | `H / BW / BD` | Store (B) | Exit | `.wasm` SHA-256 |
| --- | ---: | --- | ---: | :---: | ---: | :---: | :---: | :---: | ---: | :---: | --- |
| `clean` | 5.184 | `2.082, 5.184, 5.821` | 591.4 | `223.2 / 319.1` | +0.0 | `12 / 0 / 0` | `12 / 0 / 0` | `0 / 0 / 0` | 0 | `0` | `183d9eb0f1e0` |
| `cold` | 4.114 | `2.241, 4.114, 7.379` | 620.3 | `221.2 / 399.1` | +0.0 | `12 / 0 / 0` | `12 / 0 / 0` | `0 / 13 / 0` | 8,492,628 | `0` | `183d9eb0f1e0` |
| `warm_noop` | **1.794** | `0.868, 1.794, 3.137` | **324.4** | **`34.5 / 289.9`** | +0.0 | **`0 / 0 / 0`** | **`0 / 0 / 0`** | **`1 / 0 / 0`** | 8,492,628 | `0` | `183d9eb0f1e0` |
| `leaf_body_edit` (`F2`) | 1.327 | `1.327, 1.278, 3.184` | 485.5 | `105.0 / 380.4` | +0.0 | **`1 / 11 / 0`** | **`1 / 0 / 11`** | `0 / 2 / 11` | 9,435,580 | `0` | `fbd74c9c9494` |
| `mid_helper_edit` (`F6`) | 2.457 | `2.457, 1.158, 3.512` | 407.2 | `108.6 / 298.6` | +0.0 | **`1 / 10 / 1`** | **`1 / 1 / 11`** | `0 / 2 / 11` | 9,436,252 | `0` | `bc4ab5fb0504` |
| `root_edit` (`F6`) | 1.613 | `3.914, 1.613, 1.369` | 514.1 | `137.7 / 374.8` | +0.0 | **`1 / 0 / 11`** | **`1 / 11 / 11`** | `0 / 2 / 11` | 8,993,031 | `0` | `70983400b831` |
| `interface_signature_edit` | 0.208 | `0.421, 0.208, 0.201` | 42.5 | `42.5 / 0.0` | +0.0 | `0 / 0 / 0`* | `0 / 0 / 0` | `0 / 0 / 0` | 8,496,828 | `65` | (refused) |
| `external_edit` (`F1`) | 4.416 | `6.308, 4.416, 1.973` | 527.8 | `224.3 / 300.3` | +0.0 | `12 / 0 / 0` | **`6 / 0 / 6`** | `0 / 7 / 6` | 12,698,112 | `0` | `85f31e375fef` |

### 4.4 `m36` (`16:4:535`, 36 modules, ephemeral `[check] complexity-budget = 1000`)

| Scenario | Median (s) | Raw Repeats (s) | Peak RSS (MiB) | Parent / Child (MiB) | Swap Δ (MiB) | `A / S / L` | `E / D / R` | `H / BW / BD` | Store (B) | Exit | `.wasm` SHA-256 |
| --- | ---: | --- | ---: | :---: | ---: | :---: | :---: | :---: | ---: | :---: | --- |
| `clean` | 9.744 | `6.042, 24.399, 9.744` | 1,692.8 | `548.3 / 1,027.9` | +0.0 | `36 / 0 / 0` | `36 / 0 / 0` | `0 / 0 / 0` | 0 | `0` | `6cf6944ee82c` |
| `cold` | 9.104 | `6.476, 9.104, 13.064` | 1,653.8 | `546.5 / 1,107.5` | +0.0 | `36 / 0 / 0` | `36 / 0 / 0` | `0 / 37 / 0` | 26,886,201 | `0` | `6cf6944ee82c` |
| `warm_noop` | **5.279** | `2.961, 5.279, 5.792` | **1,192.1** | **`58.2 / 1,134.2`** | +0.0 | **`0 / 0 / 0`** | **`0 / 0 / 0`** | **`1 / 0 / 0`** | 26,886,201 | `0` | `6cf6944ee82c` |
| `leaf_body_edit` (`F2`) | 9.785 | `3.443, 9.785, 10.936` | 1,366.0 | `194.5 / 1,174.7` | +0.0 | **`1 / 35 / 0`** | **`1 / 0 / 35`** | `0 / 2 / 35` | 28,477,320 | `0` | `5986c0d47167` |
| `mid_helper_edit` (`F6`) | 4.965 | `6.098, 4.965, 4.408` | 1,302.7 | `200.5 / 1,099.0` | +0.0 | **`1 / 34 / 1`** | **`1 / 1 / 35`** | `0 / 2 / 35` | 28,479,744 | `0` | `099e13cce5d2` |
| `root_edit` (`F6`) | 7.247 | `16.491, 7.247, 4.490` | 1,436.0 | `277.9 / 1,157.8` | +0.0 | **`1 / 0 / 35`** | **`1 / 35 / 35`** | `0 / 2 / 35` | 28,054,492 | `0` | `11238da076c3` |
| `interface_signature_edit` | 0.979 | `0.659, 1.094, 0.979` | 152.5 | `152.5 / 0.0` | +0.0 | `0 / 0 / 0`* | `0 / 0 / 0` | `0 / 0 / 0` | 26,910,201 | `65` | (refused) |
| `external_edit` (`F1`) | 21.528 | `23.230, 21.528, 9.565` | 1,737.1 | `563.3 / 1,173.8` | +0.0 | `36 / 0 / 0` | **`18 / 0 / 18`** | `0 / 19 / 18` | 40,920,818 | `0` | `68bc4860fd1b` |

\* On `interface_signature_edit`, `try_analyze_with_frontend_skip` returns the type-error diagnostics directly (`Err(...)`, exit `65`) before absorbing `preflight.modules_analyzed` counters. Normalized diagnostics match the clean build identically across every profile.

### 4.5 Real Public Package: `corpus/product/const-list-membership-across-modules` (3 modules)

| Mode | Median (s) | Raw Repeats (s) | Peak RSS (MiB) | Parent / Child (MiB) | Swap Δ (MiB) | `A / E` | `H / BW` | Transport (B) | Store (B) | `.wasm` SHA-256 |
| --- | ---: | --- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | --- |
| `clean` | 0.356 | `0.461, 0.356, 0.325` | 69.0 | `69.0 / 0.0` | +0.0 | `3 / 3` | `0 / 0` | 264,950 | 0 | `2245ba0b8cec` |
| `cold` | 0.451 | `0.518, 0.451, 0.419` | 74.4 | `74.4 / 0.0` | +0.0 | `3 / 3` | `0 / 4` | 264,950 | 281,332 | `2245ba0b8cec` |
| `warm_noop` | **0.117** | `0.117, 0.129, 0.107` | **19.3** | **`19.3 / 0.0`** | +0.0 | **`0 / 0`** | **`1 / 0`** | 264,950 | 281,332 | `2245ba0b8cec` |
| `bypass` | 0.430 | `0.430, 0.439, 0.305` | 69.8 | `69.8 / 0.0` | +0.0 | `3 / 3` | `0 / 0` | 264,950 | 281,332 | `2245ba0b8cec` |

Note on `external_edit`: On diamond topologies, `extlib:badge` is imported by `alt/util`, all `node.fab`, and `main.fab` (`N/2` modules), while `leaf`, `core/util`, and all `helper.fab` (`N/2` modules) do not depend on `extlib:badge`. Even though the frontend falls back to full analysis (`A=N, S=0, L=0`), `F1` per-module transport reuse (`transport_reuse.rs`) still verifies and reuses those unaffected `N/2` cached HIR blobs (`E=N/2, R=N/2`).

---

## 5. Correctness, Safety & Feature Parity Receipts

### 5.1 Source Immutability & Old-Plugin Compatibility

- **Source immutability**: `verify_core_support_matrix_j4.py` hashes every `.fab` file under package and external library roots (excluding `target/`) before and after every invocation. **100% of probes, incremental runs, real packages, and feature fixtures left authored `.fab` bytes and SHA-256 digests unchanged.**
- **Old-plugin compatibility**: Shimming `package_omit_local_providers: false` cleanly refuses cache reuse and publication (`last_miss_reason="full provider carriage is not eligible for v1 reuse"`, `generations_published=0`, `0` store bytes) and produces byte-exact clean `.wasm`.
- **Clean output & diagnostics**: All `warm_noop`, `leaf_body_edit`, `mid_helper_edit`, `root_edit`, and `external_edit` outputs match isolated clean builds byte-for-byte (`.wasm` SHA-256 + Node stdout); `interface_signature_edit` matches clean exit status (`65`) and normalized diagnostics; schema mismatch matches `E1933` (exit `70`) before launching the plugin.

### 5.2 Signed Input Preservation (`docs/design/document-signing-v1.md`)

- **Live CLI probe (`build_wasm_signed_input`)**: A package containing a terminal `+++ signature ed25519 sha256:<hex>` trailer exits `65` identically with or without `FABER_IR_CACHE=1` (because the `radix-module` frontmatter scanner does not yet register `+++ signature`), preserves the exact signed `.fab` bytes and SHA-256 digest, and creates zero `target/faber/ir/v1` store state.
- **Library-layer signing guarantees**: `crates/radix-program/src/ir_cache/projection.rs` enforces `SignedInputPolicy::Refuse` by default and `AllowUnsignedOutOfPlaceCopy` (never carrying an old signature onto modified bytes), and `crates/radix-program/src/ir_cache/standalone_export.rs` refuses to overwrite existing files carrying a `+++ signature` trailer (covered by `projection_test.rs`, `dual_export_test.rs`, and `standalone_export_test.rs`).

### 5.3 `#298` Closures & `#299` Wide Integers Verification Receipts (`9/9 PASS`)

Each fixture was tested both standalone (unmodified) and wrapped into a warning-free 2-module package (`src/main.fab` importing `src/leaf.fab` and calling `leaf.marker()`), verifying cold, warm exact hit, and leaf body edit (`11 → 12`), with byte-exact `.wasm` SHA-256 parity and Node `host.mjs` stdout parity:

| Fixture | Source | Mode | Exit | `A / S / E / H / R` | Store (B) | `.wasm` SHA-256 | Parity / Runtime |
| --- | --- | --- | :---: | :---: | ---: | --- | :---: |
| **`closures_298`** | `emitters/wasm/tests/fixtures/closures.fab` | `standalone` | `0` | `1 / 0 / 0 / 0 / 0` | 0 | `dc76c57c2b1991f0…` | PASS / PASS |
| **`closures_298`** | (2-module package) | `package_warm` | `0` | **`0 / 0 / 0 / 1 / 0`** | 377,579 | `93b93646767d3266…` | PASS / PASS |
| **`closures_298`** | (2-module package, leaf `11→12`) | `package_leaf_edit` | `0` | **`1 / 1 / 1 / 0 / 1`** | 420,397 | `6449729e09f499fc…` | PASS / PASS |
| **`wide_299`** | `emitters/wasm/tests/fixtures/wide.fab` (`i128`/`i256`/`i512`) | `standalone` | `0` | `1 / 0 / 0 / 0 / 0` | 0 | `1f69abc3c97b2ff4…` | PASS / PASS |
| **`wide_299`** | (2-module package) | `package_warm` | `0` | **`0 / 0 / 0 / 1 / 0`** | 291,204 | `86ffcd553a36fc8f…` | PASS / PASS |
| **`wide_299`** | (2-module package, leaf `11→12`) | `package_leaf_edit` | `0` | **`1 / 1 / 1 / 0 / 1`** | 333,890 | `732c1e39b47e1499…` | PASS / PASS |
| **`wide_when_join_299`** | `emitters/wasm/tests/fixtures/wide_when_join.fab` (`i128` `when` joins) | `standalone` | `0` | `1 / 0 / 0 / 0 / 0` | 0 | `9b4d082950f8d488…` | PASS / PASS |
| **`wide_when_join_299`** | (2-module package) | `package_warm` | `0` | **`0 / 0 / 0 / 1 / 0`** | 298,226 | `e97b6380457de0be…` | PASS / PASS |
| **`wide_when_join_299`** | (2-module package, leaf `11→12`) | `package_leaf_edit` | `0` | **`1 / 1 / 1 / 0 / 1`** | 341,242 | `42d0aa9faa30886d…` | PASS / PASS |

---

## 6. Operational Reference: Eligibility, Miss Reasons, Controls & Cleanup

### 6.1 Eligibility Rules (All Required)

1. Explicit opt-in: `FABER_IR_CACHE` set to `"1"`, `"true"`, `"yes"`, or `"on"` (trimmed, ASCII case-insensitive), and `FABER_IR_CACHE_BYPASS` not truthy.
2. Route: `faber build --target wasm --package` or `faber emit --target wasm --package`, with no stdin, no `--library`, and no `--cache`.
3. Capabilities: plugin requests HIR tier only (`input_tiers` non-empty and all `Hir`) with exact matching `hir` schema version (`168`), and advertises reduced local-provider carriage (`package_omit_local_providers: true`).
4. Build outcome (for publication): exit status `0`, `error_count == 0`, `warning_count == 0`, `hir_validated == true`, no untracked reads, and zero input/policy drift between pre-prepare snapshot and commit.

### 6.2 Exact Miss, Disable & Fallback Reasons

Structured reasons recorded by the core cache layers (`crates/radix-program/src/ir_cache/` and `crates/faber/src/commands/ir_cache_driver.rs`):

- **Driver pre-check strings** (`ir_cache.last_miss_reason` in `FABER_PHASE_COUNTS_PATH`):
  - `"bypassed"` (`FABER_IR_CACHE_BYPASS` truthy)
  - `"unsupported v1 target or route"`
  - `"full provider carriage is not eligible for v1 reuse"`
  - `"non-HIR or empty requested tier set is not eligible for v1 reuse"`
  - `"no cached generation"`
  - `"package discovery failed: <issue>"`, `"library resolver setup failed (<n> diagnostic(s))"`, `"exact hit mismatch"`
- **Exact whole-package (`WholePackageMissReason`, `exact_hit.rs`)**: `CacheDisabled`, `UnsupportedTargetOrRoute`, `UnsupportedTier`, `FullCarriageNotEligible`, `CapabilityMismatch`, `PolicyReuseDisabled`, `PolicyDigestMismatch`, `IncompleteInputInventory`, `InputInventoryMismatch`, `InputRevalidationFailed`, `ExactKeyMismatch`, `SchemaVersionMismatch`, `InvalidGenerationId`, `BuildFailed`, `WarningBearingBuildNotEligible`, `UntrackedDependenciesObserved`, `InputDriftDuringPreparation`, `PolicyDriftDuringPreparation`.
- **Policy fail-closed (`PolicyDisableReason`, `policy_fingerprint.rs`)**: `UnknownProducerBuildIdentity`, `UntrackedInputsObserved`, `MissingRequiredField`, `UnsupportedSchemaVersion`, `InvalidField`.
- **Frontend skip (`FrontendSkipMissReason`, `frontend_skip.rs`)**: `WarningBearingBuild`, `NoCachedEntry`, `MissingEvidence`, `MissingLibraryFacts`, `InvalidEvidence`, `EvidenceDigestMismatch`, `LibraryFactsDigestMismatch`, `SourceChanged`, `ModuleSetChanged`, `ExternalInputsChanged`, `PolicyMismatch`, `DeviceKernelPresent`, `NucleumMetadataPresent`, `ComptimeConstructPresent`, `GenericOrDefaultPresent` (plus additional conservative declaration checks).
- **Lazy body reload (`LazyReloadFailure`, `lazy_reload.rs`)**: `Fallback { source, detail }` (missing/corrupt/stale/ineligible blob → clean fallback with zero leaked partial arenas) vs `Diagnostics(Vec<Diagnostic>)` (genuine source/target diagnostics preserved verbatim).
- **Degraded storage (`CacheDegradationReason`, `maintenance.rs`)**: `Bypassed`, `BudgetExceeded`, `ReadOnly`, `StorageExhausted`, `IoFailure`.

### 6.3 Environment Controls, Storage Budget, GC & Cleanup

| Control / API | Location | Behavior |
| --- | --- | --- |
| `FABER_IR_CACHE=1` | CLI env | Opts in to v1 IR cache (`1`/`true`/`yes`/`on`). Default: disabled. |
| `FABER_IR_CACHE_BYPASS=1` | CLI env | Disables both cache reads and writes for one invocation (`last_miss_reason="bypassed"`). |
| `FABER_PHASE_COUNTS_PATH=<file>` | CLI env | Writes schema-v1 JSON phase counters (including `ir_cache`, `preflight`, `prepare`, `decodes`, `transport`). |
| Cache store root | `<pkg>/target/faber/ir/v1/` | Holds `head.json`, `generations/`, `blobs/<shard>/`, `pins/`, `tmp/`, and `commit.lock`. |
| Default storage budget | `StorageBudget::default()` (`maintenance.rs:43-46`) | `max_bytes = 256 MiB`, `stale_tmp_age = 1 hour`. Checked fail-open before publish; exceeding budget skips publication without failing the build. |
| Garbage collection | `ir_cache::collect_garbage` (`maintenance.rs:869`) | Library API evicting unreferenced, unpinned generations/blobs and abandoned `tmp/` files past `stale_tmp_age`; preserves `head.json` and all active `pins/*.json` leases (reporting `over_budget_due_to_pins`). |
| Operator clean | `ir_cache::clean_store` (`maintenance.rs:1045`) | Library API reclaiming all unpinned generations, blobs, `head.json`, and stale `tmp/` files while preserving active reader pins and `commit.lock`. **Note:** no dedicated `faber` CLI subcommand is wired to `clean_store` or `collect_garbage` yet; operators remove `<pkg>/target/faber/ir/v1/` when no build is active. **Superseded (GC/clean):** [`faber cache clean` and `faber cache gc`](../../crates/faber/src/commands/cache.rs) are now available. `clean` uses the v1 `clean_store` family; `gc` collects the v2 store, while v1 `collect_garbage` runs automatically on publication when over budget. |
| Fail-open behavior | `StoreFaultPolicy::FailOpen` | Read-only directories, `ENOSPC`/budget exhaustion, corrupt blobs, dangling `tmp/` files, and malformed `head.json` never abort a valid build; reads fail closed to cold analysis and writes degrade gracefully. |

---

## 7. Known Limitations & Non-Goals

1. **Opt-in Wasm package scope only**: `check`, `test`, `run`, `clif`, native builds, standalone single-file builds/emits, stdin, `--library`, and `--cache` do not use the v1 IR cache.
2. **Emitter-side time dominates warm/incremental builds**: Because v1 still invokes `faber-emit-wasm` over compact text HIR on every build (`m80` child peak ~`2.3 GiB` / ~`3.7 s` in `D5`), warm no-op eliminates compiler-side analysis/encoding/parent RSS while emitter parse/emit work remains.
3. **Warning-bearing builds are ineligible**: Any diagnostic warning (for example `W0046` complexity budget on unmodified `b535` synthetic diamonds) refuses cache publication and keeps the store empty.
4. **`HOME` sensitivity**: Changing `HOME` changes the resolved input inventory key (producing a conservative miss while still deduplicating unchanged module blobs); keep `HOME` stable across runs for exact hits.
5. **No automatic GC / CLI clean verb yet**: Publication enforces the `256 MiB` ceiling fail-open, but `collect_garbage` and `clean_store` are currently library APIs (`radix-program`) rather than wired CLI commands. **Superseded (GC/clean):** [`faber cache clean` and `faber cache gc`](../../crates/faber/src/commands/cache.rs) are now available. `clean` uses the v1 `clean_store` family; `gc` collects the v2 store, while v1 `collect_garbage` runs automatically on publication when over budget.
6. **BFAB, Epic G, and Epic I remain separate**: Compact single-line HIR text remains production pending any future BFAB reader optimization (`H6` #355 `REVISE`).
