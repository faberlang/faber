# BFAB v1 Production Decision Study (H6)

- **Tracking**: #355 (part of #309, root #297)
- **Status**: Empirical decision study (no compiler, plugin, artifact, or cache behavior changed)
- **Verdict**: **REVISE** — **do NOT promote BFAB v1 to a production route yet.**
- **H7 (#356) implication**: **H7 (#356) is NOT needed yet.** Keep BFAB v1 experimental and opt-in (`FABER_EXPERIMENTAL_BFAB=1`), and keep compact single-line package text (`package_compact_hir`, #317) as the production IPC and cache format.

### Headline Findings

1. **Disk/transport win is real and beats H1 projections**: BFAB v1 shrinks transport bytes by **62.6–71.6%** vs compact text (`m80`: **16.81 MB vs 59.15 MB**, **`0.284×`**; `const-list-membership-across-modules`: **99.0 KB vs 265.0 KB**, **`0.374×`**).
2. **Rust writer cost is modest and memory-neutral**: On the parent compiler side, BFAB v1 adds only **+2.2% to +10.4%** writer wall time (`m80`: **3.998 s vs 3.781 s**, `+0.217 s`) and **essentially zero extra parent RSS** (`m80`: **1,139.5 MiB vs 1,142.2 MiB**).
3. **The Faber Wasm plugin reader loses severely on both wall time and memory**:
   - End-to-end cold wall time regresses **1.31×–2.09×** across all five targets (`m80`: **11.399 s vs 6.774 s**, **`1.683×`**, `+4.625 s`; `m36`: **6.056 s vs 2.904 s**, **`2.085×`**).
   - Standalone plugin reader/emitter wall time regresses **2.55×–2.96×** on `m8–m80` (`m80`: **7.483 s vs 2.526 s**, **`2.962×`**).
   - Plugin child peak RSS explodes **3.46×–4.09×** on `m8–m80` (`m80`: **8,752.8 MiB vs 2,531.8 MiB**; concurrent PGID peak RSS **9,889.3 MiB vs 3,675.8 MiB**, **`2.690×`**, **`+6.2 GiB` worse**).
4. **Root cause is NOT pure-Faber SHA-256 alone**: An isolated `m8` sub-phase probe shows **two** compounding reader bottlenecks:
   - Pure-Faber `open_section` (payload SHA-256 + RFC 3629 UTF-8 scan) costs **`107.7 ms`** (~`14.2 MB/s`), and double-pass `validate_section` adds **`47.2 ms`** — so BFAB (`163.3 ms`) is already slower than the entire compact text parse (`160.8 ms`) *before constructing a single AST node*.
   - Full-tree `decode_bfab_hir_tree` in `emitters/wasm/src/package.fab` dominates both regressions: **`+375.6 ms` (70% of total BFAB read time)** and **`+678.9 MiB` RSS (93% of total BFAB peak RSS, 4.43× compact text parse RSS)**.
5. **Correctness & determinism pass 100%**: All 5 targets produce **byte-identical `.wasm` SHA-256** across compact text, BFAB v1, and standalone plugin replays, pass Node runtime parity on every timed trial (`50/50` E2E + `4/4` cache lifecycle), and maintain **`+0.0 MiB`** swap delta across all 200 timed runs.

---

## 1. Context & Decision Criteria

Issue #354 landed opt-in BFAB v1 negotiation (`FABER_EXPERIMENTAL_BFAB=1`) for the HIR-only Wasm package route. Issue #355 asks whether BFAB v1 earns a production route once **both** production (Rust writer) and consumption (Faber Wasm plugin reader) costs are measured against the shipped `package_compact_hir` baseline (#317) under identical carriage, schema, staging, and `#290` reader strategy.

Decision rule encoded in `emitters/wasm/tests/bench_bfab_vs_compact_h6.py` (`evaluate_decision`):

- **SHIP**: 100% parity (`.wasm` SHA-256 + Node runtime) **AND** either:
  - BFAB median E2E wall time `≤ 0.95×` compact on all scale targets (`m36`, `m80`), **OR**
  - BFAB median concurrent peak RSS `≤ 0.95×` compact on all scale targets with E2E wall time `≤ 1.05×` compact.
- **REVISE**: 100% parity **AND** BFAB total transport bytes `≤ 0.50×` compact on all targets, but misses both wall-time and peak-RSS gates due to remediable implementation bottlenecks.
- **STOP**: Parity failure, or misses wall-time, peak-RSS, and strong disk-size (`≤ 0.50×`) gates.

---

## 2. Methodology & Environment

| Field | Value |
| --- | --- |
| Tested git revision | `8f6fdf67` |
| HIR schema version | `168` (`crates/radix-hir-fhir/src/artifact.rs`) |
| Compiler binary | `target/release/faber` (`release` profile, SHA-256 `788e8b5fc321…`) |
| Plugin binary | In-tree `emitters/wasm` built with matched release `faber` into a temp directory outside the repo (SHA-256 `6d8a55a55c17…`) |
| Host | `macOS-27.2.1-arm64-arm-64bit-Mach-O`, `arm64`, 128 GiB RAM |
| Python / Node | Python `3.13.18` (stdlib only), Node `v24.22.1` |
| Carriage & staging | Fixed `package_omit_local_providers: true`, `package_compact_hir: true`, `package_bfab_versions: [1]`, default streaming staging (zero disable env vars) |
| Toggle isolated | `FABER_EXPERIMENTAL_BFAB=1` only (`compact` leaves it unset); both modes use identical `caps.json` and minimal `#!/bin/sh` `exec` shim |
| Repeat schedule | **5 interleaved E2E repeats** + **5 interleaved writer/reader breakdown repeats**, rotated `repeat % 2` |
| Memory watchdog | `ps` PGID polling every `15 ms`; abort cap `8.0 GiB` (`m8/m12/m36/real pkg`) / `13.0 GiB` (`m80`), swap Δ cap `256.0 MiB` |
| Instrumentation | `FABER_PHASE_COUNTS_PATH` recorded and contract-verified on every E2E repeat |

### Reproduction Commands

```sh
# 1. Build matched release compiler and in-tree wasm plugin outside the repo
cargo build --release --locked -p faber
TMP_PLUGIN="$(mktemp -d)"
target/release/faber build --release emitters/wasm --out-dir "$TMP_PLUGIN"

# 2. Run H6 harness unit tests
python3 -B -m unittest -v emitters/wasm/tests/test_bench_bfab_vs_compact_h6.py

# 3. Run m8, m12, m36, real public package, and m12 compact cache lifecycle
python3 -B emitters/wasm/tests/bench_bfab_vs_compact_h6.py \
  --faber target/release/faber \
  --plugin "$TMP_PLUGIN/faber-emit-wasm" \
  --profiles m8,m12,m36 \
  --package corpus/product/const-list-membership-across-modules \
  --cache-profile m12 \
  --repeats 5 \
  --breakdown-repeats 5 \
  --max-rss-gib 8.0 \
  --max-swap-delta-mib 256.0 \
  --json-out /tmp/faber-h6-part1.json \
  --markdown-out /tmp/faber-h6-part1.md

# 4. Run m80 separately with elevated RSS cap (BFAB child RSS reaches ~8.8 GiB)
python3 -B emitters/wasm/tests/bench_bfab_vs_compact_h6.py \
  --faber target/release/faber \
  --plugin "$TMP_PLUGIN/faber-emit-wasm" \
  --profiles m80 \
  --repeats 5 \
  --breakdown-repeats 5 \
  --skip-cache \
  --max-rss-gib 13.0 \
  --max-swap-delta-mib 256.0 \
  --json-out /tmp/faber-h6-m80.json \
  --markdown-out /tmp/faber-h6-m80.md
```

**Breakdown methodology:** To avoid perturbing clean E2E numbers, writer-only and reader/emitter-only timings run in a separate interleaved pass:
- **`writer_only`**: a minimal `/bin/sh` shim responds immediately with `\0asm\1\0\0\0` (no copy, no plugin launch), isolating Rust analysis, encoding, streaming staging, and `package.json` emission.
- **`reader`**: invokes the matched `faber-emit-wasm emit <captured_transport_dir>` directly in its own process and verifies exact `.wasm` SHA-256 parity with the E2E build.

---

## 3. Transport Size Comparison

| Target | Modules | Compact Total (B) | BFAB v1 Total (B) | BFAB / Compact | Docs Compact → BFAB (B) | `package.json` Compact → BFAB (B) | Largest Doc Compact → BFAB (B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m8-x2-b535` | 8 | 5,341,975 | 1,530,566 | **0.287×** (−71.3%) | 5,338,697 → 1,527,237 | 3,278 → 3,329 | 743,239 → 212,084 |
| `m12-x4-b535` | 12 | 8,273,556 | 2,364,934 | **0.286×** (−71.4%) | 8,268,470 → 2,359,793 | 5,086 → 5,141 | 753,419 → 214,178 |
| `m36-x4-b535` | 36 | 26,046,632 | 7,411,892 | **0.285×** (−71.5%) | 26,029,572 → 7,394,753 | 17,060 → 17,139 | 771,848 → 218,718 |
| `m80-x5-b535` | 80 | 59,147,209 | 16,808,081 | **0.284×** (−71.6%) | 59,106,035 → 16,766,784 | 41,174 → 41,297 | 800,268 → 226,348 |
| `const-list-membership-across-modules` | 3 | 264,950 | 99,015 | **0.374×** (−62.6%) | 263,919 → 97,938 | 1,031 → 1,077 | 245,623 → 80,135 |

All BFAB captures passed manifest and magic verification (`hir_encoding = "bfab"`, `hir_bfab_version = 1`, `.bfab` extension, `BFAB` magic bytes). All compact captures omitted `hir_encoding`/`hir_bfab_version`, used `.fab`, and never started with `BFAB`. On `m80`, the inline `uint14` opcode brings BFAB v1 (**16.81 MB**) below the H1 prototype estimate (`19.14 MB`).

---

## 4. Summary Matrix (End-to-End & Writer/Reader Breakdown)

| Target | Modules | Size Ratio | Compact E2E Med (s) | BFAB E2E Med (s) | Wall Ratio | Compact Writer / Reader (s) | BFAB Writer / Reader (s) | Writer Ratio | Reader Ratio | Compact Conc RSS (MiB) | BFAB Conc RSS (MiB) | RSS Ratio | Max Swap Δ (MiB) | Parity |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `m8-x2-b535` | 8 | 0.287× | 0.642 | 1.090 | **1.698×** | 0.393 / 0.286 | 0.431 / 0.730 | 1.097× | **2.552×** | 354.1 | 969.8 | **2.739×** | +0.0 | PASS |
| `m12-x4-b535` | 12 | 0.286× | 0.951 | 1.595 | **1.677×** | 0.707 / 0.484 | 0.743 / 1.332 | 1.051× | **2.752×** | 554.7 | 1,385.7 | **2.498×** | +0.0 | PASS |
| `m36-x4-b535` | 36 | 0.285× | 2.904 | 6.056 | **2.085×** | 1.775 / 1.363 | 1.959 / 3.856 | 1.104× | **2.829×** | 1,571.9 | 4,363.9 | **2.776×** | +0.0 | PASS |
| `m80-x5-b535` | 80 | 0.284× | 6.774 | 11.399 | **1.683×** | 3.781 / 2.526 | 3.998 / 7.483 | 1.057× | **2.962×** | 3,675.8 | 9,889.3 | **2.690×** | +0.0 | PASS |
| `const-list-membership-across-modules` | 3 | 0.374× | 0.101 | 0.132 | **1.307×** | 0.092 / 0.084 | 0.094 / 0.089 | 1.022× | 1.060× | 67.1 | 92.8 | **1.383×** | +0.0 | PASS |

### Key Observations

- **End-to-end scaling is cleanly dominated by the plugin reader.** On `m80`, BFAB adds `+4.625 s` end-to-end; standalone writer overhead is only `+0.217 s` (`+5.7%`), while standalone reader overhead is **`+4.957 s` (`+196%`)**.
- **Parent compiler RSS is identical between formats:**
  - `m8`: `162.7` vs `162.8 MiB`
  - `m12`: `217.6` vs `216.7 MiB`
  - `m36`: `543.4` vs `543.1 MiB`
  - `m80`: `1,144.6` vs `1,144.7 MiB`
- **Child plugin RSS regresses dramatically and consistently at scale:**
  - `m8`: `190.8` → **`780.0 MiB` (`4.09×`)**
  - `m12`: `288.1` → **`1,169.1 MiB` (`4.06×`)**
  - `m36`: `962.4` → **`3,822.0 MiB` (`3.97×`)**
  - `m80`: `2,531.8` → **`8,752.8 MiB` (`3.46×`)**
- Note on `r0` cold launch: Repeat 0 on every target maps `target/release/faber` pages for the first time after the prior target/build, raising `r0` parent RSS by `~125 MiB` identically for both modes (`m80`: `par=1,272.0` vs `1,271.5 MiB` on `r0`, then `~1,144 MiB` on `r1–r4`). Medians are unaffected, and all raw repeats are reported below.
- Note on `const-list-membership-across-modules` (3 modules, 99 KB BFAB): the compact plugin finishes faster than the `15 ms` `ps` sampling interval (reporting `0.0 MiB` sampled child RSS), while BFAB stays resident long enough to sample `9.6–39.3 MiB`.

---

## 5. Raw Interleaved Repeats

Every E2E repeat verified: `preflight.analyses = 1`, `prepare.analyses = 0`, `hir_snapshots_encoded = N`, `hir_document_decodes = 0`, `hir_artifact_validations = N`, `plugin.capability_probes = 1`, `plugin.launches = 1`, `transport.manifest_writes = 1`.

On `m80`, both modes recorded identical structural counts (`hir_provider_snapshots_encoded = 46`, `hir_omitted_local_edges = 409`, `document_writes = 80`), differing only in wire bytes (`transport_bytes_written`: `59,147,209` vs `16,808,081`; `peak_pending_document_bytes`: `800,340` vs `226,348`).

### 5.1 `m8-x2-b535` (8 modules, `.wasm` `sha256: cbdd21c0587a…`)

| Phase / Mode | Raw wall (s) | Median (s) | Parent RSS med (MiB) | Child RSS med (MiB) | Conc RSS med (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| E2E `compact` | 0.753, 0.629, 0.648, 0.642, 0.636 | 0.642 | 162.7 | 190.8 | 354.1 |
| E2E `bfab_v1` | 1.183, 1.101, 1.090, 1.084, 1.076 | 1.090 | 162.8 | 780.0 | 969.8 |
| Writer-only `compact` | 0.488, 0.388, 0.393, 0.385, 0.426 | 0.393 | 161.8 | — | — |
| Writer-only `bfab_v1` | 0.532, 0.431, 0.427, 0.430, 0.437 | 0.431 | 162.2 | — | — |
| Reader `compact` | 0.298, 0.286, 0.282, 0.277, 0.292 | 0.286 | — | 186.4 | — |
| Reader `bfab_v1` | 0.769, 0.730, 0.712, 0.687, 0.748 | 0.730 | — | 758.0 | — |

### 5.2 `m12-x4-b535` (12 modules, `.wasm` `sha256: ae610a0e6fef…`)

| Phase / Mode | Raw wall (s) | Median (s) | Parent RSS med (MiB) | Child RSS med (MiB) | Conc RSS med (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| E2E `compact` | 1.190, 0.924, 0.912, 0.951, 0.991 | 0.951 | 217.6 | 288.1 | 554.7 |
| E2E `bfab_v1` | 1.720, 1.595, 1.595, 1.594, 1.644 | 1.595 | 216.7 | 1,169.1 | 1,385.7 |
| Writer-only `compact` | 0.689, 0.707, 0.625, 0.735, 0.772 | 0.707 | 219.2 | — | — |
| Writer-only `bfab_v1` | 0.743, 0.790, 0.760, 0.705, 0.717 | 0.743 | 217.8 | — | — |
| Reader `compact` | 0.436, 0.457, 0.562, 0.514, 0.484 | 0.484 | — | 286.7 | — |
| Reader `bfab_v1` | 1.373, 1.407, 1.332, 1.331, 1.269 | 1.332 | — | 1,167.3 | — |

### 5.3 `m36-x4-b535` (36 modules, `.wasm` `sha256: d65b6d242d5c…`)

| Phase / Mode | Raw wall (s) | Median (s) | Parent RSS med (MiB) | Child RSS med (MiB) | Conc RSS med (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| E2E `compact` | 3.706, 2.844, 2.904, 4.617, 2.799 | 2.904 | 543.4 | 962.4 | 1,571.9 |
| E2E `bfab_v1` | 6.615, 5.770, 6.067, 6.056, 5.191 | 6.056 | 543.1 | 3,822.0 | 4,363.9 |
| Writer-only `compact` | 1.775, 2.136, 2.200, 1.709, 1.665 | 1.775 | 545.4 | — | — |
| Writer-only `bfab_v1` | 1.921, 1.790, 2.250, 1.959, 2.118 | 1.959 | 542.7 | — | — |
| Reader `compact` | 1.152, 1.435, 1.363, 1.126, 1.382 | 1.363 | — | 1,062.4 | — |
| Reader `bfab_v1` | 3.856, 3.447, 3.912, 3.895, 3.701 | 3.856 | — | 3,845.3 | — |

### 5.4 `m80-x5-b535` (80 modules, `.wasm` `sha256: 6758f05649c62acc227f301ab8f2f8ae20f75f7c797268f666088ab881019a26`)

| Phase / Mode | Raw wall (s) | Median (s) | Parent RSS med (MiB) | Child RSS med (MiB) | Conc RSS med (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| E2E `compact` | 7.178, 6.806, 6.774, 6.300, 6.169 | 6.774 | 1,144.6 | 2,531.8 | 3,675.8 |
| E2E `bfab_v1` | 14.361, 11.314, 11.468, 11.399, 11.259 | 11.399 | 1,144.7 | 8,752.8 | 9,889.3 |
| Writer-only `compact` | 3.743, 3.631, 3.781, 4.106, 4.415 | 3.781 | 1,142.2 | — | — |
| Writer-only `bfab_v1` | 3.998, 3.862, 4.117, 4.113, 3.994 | 3.998 | 1,139.5 | — | — |
| Reader `compact` | 2.446, 2.526, 2.497, 2.558, 2.733 | 2.526 | — | 2,499.2 | — |
| Reader `bfab_v1` | 7.483, 7.427, 7.422, 7.864, 7.604 | 7.483 | — | 8,753.9 | — |

### 5.5 `corpus/product/const-list-membership-across-modules` (3 modules, `.wasm` `sha256: 8a060b11cdbd…`)

| Phase / Mode | Raw wall (s) | Median (s) | Parent RSS med (MiB) | Child RSS med (MiB) | Conc RSS med (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| E2E `compact` | 0.183, 0.099, 0.129, 0.101, 0.101 | 0.101 | 67.1 | 0.0 | 67.1 |
| E2E `bfab_v1` | 0.223, 0.132, 0.130, 0.127, 0.150 | 0.132 | 71.9 | 21.2 | 92.8 |
| Writer-only `compact` | 0.191, 0.090, 0.090, 0.092, 0.097 | 0.092 | 67.2 | — | — |
| Writer-only `bfab_v1` | 0.187, 0.092, 0.092, 0.094, 0.094 | 0.094 | 67.1 | — | — |
| Reader `compact` | 0.084, 0.134, 0.079, 0.084, 0.132 | 0.084 | — | 0.0 | — |
| Reader `bfab_v1` | 0.093, 0.088, 0.089, 0.089, 0.083 | 0.089 | — | 0.0 | — |

---

## 6. Sub-Phase Root-Cause Attribution (`m8`, Out-of-Tree Probe)

To pinpoint where the BFAB reader spends its extra wall time and `4.09×` child RSS, an isolated probe compiled with the exact same `target/release/faber` and `emitters/wasm/src/{bfab,package,hir_parse}.fab` modules measured cumulative wall time (median of 3 runs) and exact `/usr/bin/time -l` peak RSS across all 8 `m8` documents (`5.34 MB` compact text vs `1.53 MB` BFAB v1; `743,203` retained non-span AST nodes):

| Cumulative Stage (8 `m8` documents) | Med Wall (ms) | Δ Step (ms) | Peak RSS (MiB) | Δ Step RSS (MiB) | Cause |
| --- | ---: | ---: | ---: | ---: | --- |
| `text_read` (`fs.read_file<string>`) | 7.9 | +7.9 | 18.5 | +18.5 | Compact UTF-8 strings (`5.34 MB`) |
| **`text_parse` (`hir_parse.parse_hir_tree`)** | **160.8** | **+152.9** | **165.4** | **+146.9** | Shipped baseline (uses `string.bytes()` + static symbol interning) |
| `bfab_read` (`fs.read_bytes`) | 8.1 | +8.1 | 42.5 | +42.5 | `1.53 MB` file inflated to `~24 MB` `list<b8>` (16 B/element in CLIF) |
| `bfab_open_container` (header + TOC SHA-256) | 8.4 | +0.3 | 42.6 | +0.1 | Negligible |
| **`bfab_open_section` (payload SHA-256 + UTF-8)** | **116.1** | **+107.7** | **42.7** | **+0.1** | Pure-Faber SHA-256 (`~14.2 MB/s`) + per-entry RFC 3629 scan = **67% of entire `text_parse` time** |
| **`bfab_validate` (full token-stream + index scan)** | **163.3** | **+47.2** | **54.2** | **+11.5** | Already slower than `text_parse` (`163.3 > 160.8 ms`) before building any AST node |
| **`bfab_full_decode` (`decode_bfab_hir_tree`)** | **538.9** | **+375.6** | **733.1** | **+678.9** | **70% of BFAB read time and 93% of BFAB peak RSS (4.43× compact text parse RSS)** |

Specific allocation/CPU hotspots in `emitters/wasm/src/package.fab` and `emitters/wasm/src/bfab.fab`:

1. **Unnecessary full-DOM materialization with high per-node overhead (`+375.6 ms`, `+678.9 MiB` on `m8`):**
   - `decode_bfab_hir_tree` calls `bfab.peek_node()` on every token (`1.12M` calls on `m8`), returning a boxed `BfabAtom` union.
   - `is_bfab_span_list()` calls `bfab.peek_node()` a second time on every list node.
   - `bfab.skip_node()` allocates a fresh `mut list<int> stack ← []` on every `(span lo hi)` form (`95,199` times on `m8`).
   - `BfabHirDecoder` lacks `hir_parse.fab`'s static symbol interning (`make_common_syms()`), and allocates `quoted_symbols` as a `map<int, bool>` on every document.
2. **Double-pass token validation (`+47.2 ms`, `+11.5 MiB` on `m8`):** `validate_section` walks the entire token stream and `ITEM_INDEX` before `decode_bfab_hir_tree` walks it a second time.
3. **Pure-Faber payload SHA-256 + UTF-8 check (`+107.7 ms` on `m8`):** Running FIPS 180-4 SHA-256 in pure Faber consumes `67%` of the entire compact text parse budget by itself.
4. **`list<b8>` expansion under CLIF (`+42.5 MiB` vs `+18.5 MiB` on `m8`):** Reading `1.53 MB` of binary bytes via `fs.read_bytes()` allocates `2.3×` more RSS than reading `5.34 MB` of UTF-8 text via `fs.read_file<string>()`.

---

## 7. Warm, Body-Edit, and Broad-Invalidation Modes

Measured on `m12-x4-b535` with ephemeral `[check] complexity-budget = 1000` (matching D5 `#332` so warning-free eligibility allows cache publication).

### 7.1 Available: Compact Text (`FABER_IR_CACHE=1`)

| Scenario | Wall (s) | Parent RSS (MiB) | Child RSS (MiB) | Conc RSS (MiB) | Preflight | Encoded | Hit | Miss | Published | Miss Reason |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `cold_publish` | 1.201 | 346.3 | 286.4 | 630.9 | 1 | 12 | 0 | 1 | 1 | `no cached generation` |
| `warm_noop` | **0.428** | **30.6** | 281.3 | **311.8** | **0** | **0** | **1** | 0 | 0 | `null` |
| `body_edit_full_rebuild` | 1.009 | 223.5 | 386.2 | 608.1 | 1 | 12 | 0 | 1 | 1 | `input inventory mismatch (1 change(s))` |
| `broad_invalidation_full_rebuild` | 1.035 | 222.6 | 281.1 | 502.1 | 1 | 12 | 0 | 1 | 1 | `input inventory mismatch (2 change(s))` |

All four steps produced byte-identical `.wasm` (`sha256: ae610a0e6fef…`) and passed Node runtime parity.

### 7.2 Unavailable Modes (Recorded Explicitly — Not Fabricated)

| Mode | Scenario | Status | Reason |
| --- | --- | :---: | --- |
| `bfab_v1` | `warm_noop_persistent_cache` | **Unavailable** | Gated on **H7 (#356)**. `crates/faber/src/commands/emitter_plugin.rs` explicitly guards `pending_capture` with `bfab_version.is_none()`, so BFAB v1 never publishes to the v1 exact-hit IR cache. (Caveat: `try_serve_exact_hit` runs earlier and only serves compact text blobs if a prior non-BFAB run populated the store.) |
| `compact` | `body_edit_incremental` | **Unavailable** | Per-module incremental transport is in progress under **F1 (#338)**; any body edit misses the exact-hit key and runs full-package analysis and re-encoding. |
| `bfab_v1` | `body_edit_incremental` | **Unavailable** | Gated on both **F1 (#338)** and **H7 (#356)**. |
| `compact` | `broad_invalidation_incremental` | **Unavailable** | Per-module incremental transport is in progress under **F1 (#338)**; editing a shared leaf triggers full-package rebuild. |
| `bfab_v1` | `broad_invalidation_incremental` | **Unavailable** | Gated on both **F1 (#338)** and **H7 (#356)**. |

---

## 8. Final Verdict & Re-Entry Gates

| Criterion | Compact Text (#317) | BFAB v1 (#354) | Result |
| --- | --- | --- | :---: |
| `.wasm` SHA-256 & Node parity (all 5 targets) | PASS | PASS | PASS |
| Transport disk bytes (`m80`) | `59.15 MB` | **`16.81 MB` (`0.284×`)** | BFAB wins |
| Rust writer wall time (`m80`) | `3.781 s` | `3.998 s` (`1.057×`) | Near parity |
| Plugin reader wall time (`m80`) | **`2.526 s`** | `7.483 s` (`2.962×`) | Compact wins |
| End-to-end cold wall time (`m80`) | **`6.774 s`** | `11.399 s` (`1.683×`) | Compact wins |
| Concurrent peak RSS (`m80`) | **`3,675.8 MiB`** | `9,889.3 MiB` (`2.690×`) | Compact wins |
| Swap growth (all 200 timed runs) | `+0.0 MiB` | `+0.0 MiB` | PASS |
| Persistent warm no-op exact hit | Available (`0.428 s` on `m12`) | Unavailable (H7 #356) | Compact wins |

### Verdict: **REVISE**

- **Do NOT ship BFAB v1 as a production route.** Keep it experimental/opt-in behind `FABER_EXPERIMENTAL_BFAB=1`.
- **H7 (#356) is NOT needed yet.** Do not build persistent BFAB cache storage until BFAB v1 passes a re-run of H6.
- **Concrete prerequisites to revise and re-test BFAB v1:**
  1. **Eliminate `decode_bfab_hir_tree`'s boxed-allocation storm** (read directly into `sexp.Tree` or via a cursor without allocating `BfabAtom` per token, double `peek_node` on lists, or per-span `list<int>` stacks in `skip_node`; add static symbol interning matching `hir_parse.fab`).
  2. **Remove pure-Faber SHA-256 and double-pass bottlenecks** (host/intrinsic-accelerated SHA-256 and/or single-pass verified decode instead of separate `validate_section` + `decode_bfab_hir_tree` passes).
  3. **Avoid 16 B/element `list<b8>` inflation under CLIF** (packed byte buffer view or zero-copy slice).
  4. **Re-run `emitters/wasm/tests/bench_bfab_vs_compact_h6.py`** against matched release binaries; require `all_parity_ok`, **end-to-end wall time `≤ 0.95×` compact** on `m36` and `m80`, **AND** **concurrent peak RSS `≤ 1.00×` compact** (no `+6.2 GiB` child-RSS regression).
