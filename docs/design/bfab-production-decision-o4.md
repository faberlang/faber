# BFAB v1 Production Decision Study Addendum (O4)

- **Tracking**: #621 (Epic O #598, root #593; follow-up to H6 #355 and J5 #366)
- **Tested revision**: `7d8aa938a1022fd37d57a34fd9378f528899a3b0` (includes O1 #1046, O2 #1056, and O3 #1058)
- **Status**: Empirical re-entry gate decision study (benchmark harness updated to pass `--no-ir-cache` on cold runs; no compiler, plugin, artifact, or cache default behavior changed)
- **Verdict**: **NO-GO / REVISE** — **do NOT promote BFAB v1 to a production route yet.**
- **H7 (#356) decision**: **`H7` (#356) remains deferred.** Keep `FABER_EXPERIMENTAL_BFAB=1` strictly opt-in, and keep compact single-line package HIR text (`package_compact_hir`, #317) as the production IPC and cache format.

### Headline Findings

1. **O1–O3 completely eliminated the BFAB memory regression**:
   - Concurrent PGID peak RSS is now **`0.958×`–`0.990×` compact** across every target — actually *lower* than compact text on all five targets (`m80`: **3,122.1 MiB vs 3,154.0 MiB**, **`0.990×`**; `m36`: **1,346.9 MiB vs 1,361.5 MiB**, **`0.989×`**).
   - Standalone/child plugin peak RSS on `m80` fell **4.2×** from **8,752.8 MiB** (`3.46×` compact in H6) to **2,080.2 MiB** (`0.98×`–`1.01×` compact).
   - All five targets pass the O4 concurrent peak RSS bar (**`≤ 1.00×` compact**).
2. **Transport byte savings remain strong (`62.9%`–`71.6%` smaller)**:
   - `m80`: **16,806,705 B vs 59,148,293 B** (**`0.284×`**); `m36`: **7,410,934 B vs 26,047,166 B** (**`0.285×`**); `const-list-membership-across-modules`: **98,395 B vs 265,024 B** (**`0.371×`**).
3. **End-to-end wall time improved dramatically, but still misses the `≤ 0.95×` gate on both `m36` and `m80`**:
   - `m36`: **2.256 s vs 1.949 s** (**`1.157×`**, `+0.307 s`) — improved from `2.085×` in H6, but still **`+0.404 s` above** the `0.95×` target (`1.852 s`).
   - `m80`: **5.189 s vs 4.481 s** (**`1.158×`**, `+0.708 s`) — improved from `1.683×` in H6, but still **`+0.932 s` above** the `0.95×` target (`4.257 s`).
   - The `bench_bfab_vs_compact_h6.py` automated evaluator (`evaluate_decision`) independently returns **`REVISE`** (`wall_win = false`, `rss_win = false`, `size_win = true`).
4. **Both writer and reader contribute to the remaining `1.158×` gap**:
   - On `m80`, the parent Rust writer adds **`+0.210 s`** (`2.495 s vs 2.285 s`, **`1.092×`**), while the Faber Wasm plugin reader adds **`+0.578 s`** (`2.865 s vs 2.287 s`, **`1.253×`**).
   - Crossing `≤ 0.95×` E2E on `m80` requires saving **`≥ 0.932 s`** — meaning even eliminating 100% of the standalone `0.578 s` reader gap would leave `m80` at **`~1.03×`** (`4.611 s vs 4.481 s`, or `~1.05×` from the `+0.210 s` writer delta alone). **Both** parent BFAB encoding overhead and plugin decode/UTF-8 validation time must drop substantially.
5. **Correctness, determinism, and harness verification pass 100%**:
   - All five targets produce **byte-identical `.wasm` SHA-256** across compact text, BFAB v1, and standalone plugin replays.
   - Node `runtime/host.mjs` parity passes on **50/50** E2E trials and **4/4** cache lifecycle trials.
   - Swap delta is **`+0.0 MiB`** across all timed runs.
   - `bfab_v1_faber_test.py` passes **5/5** suites (`63/63` golden vectors) and `test_bench_bfab_vs_compact_h6.py` passes **7/7** unit tests.

---

## 1. Acceptance Bar (H6 / O4 Gate)

BFAB v1 earns production adoption and unlocks **`H7` (#356)** persisted binary cache variants **only if all three** hold:

1. `all_parity_ok == true` across `m8`–`m80` (byte-identical `.wasm` SHA-256 and Node runtime execution parity), **AND**
2. Interleaved E2E median wall time **`≤ 0.95×` compact** on **both** `m36` and `m80`, **AND**
3. Concurrent PGID median peak RSS **`≤ 1.00×` compact** on **both** `m36` and `m80`.

| Gate Criterion | Required | `m36-x4-b535` | `m80-x5-b535` | Result |
| --- | :---: | :---: | :---: | :---: |
| `.wasm` SHA-256 & Node parity (`m8`–`m80`) | `PASS` | `PASS` (`10/10`) | `PASS` (`10/10`) | **PASS** |
| Concurrent PGID peak RSS ratio | `≤ 1.00×` | **`0.989×`** | **`0.990×`** | **PASS** |
| Interleaved E2E wall-time ratio | `≤ 0.95×` | **`1.157×`** | **`1.158×`** | **FAIL** |
| Automated `evaluate_decision` verdict | `SHIP` | — | — | **`REVISE`** |

*(The harness's secondary `SHIP` branch — RSS `≤ 0.95×` with wall `≤ 1.05×` — is also not satisfied on either `m36` or `m80`.)*

---

## 2. Methodology, Environment & Harness Fix

| Field | Value |
| --- | --- |
| Tested git revision | `7d8aa938a1022fd37d57a34fd9378f528899a3b0` |
| HIR schema version | `169` (`emitters/wasm/src/package.fab`) |
| Compiler binary | `target/release/faber` (`release` profile, SHA-256 `845a0bd1b7d5b55285cb4a8a8a7e42bb4eec4e7bf768eb27531fd2282dd1d332`) |
| Plugin binary | In-tree `emitters/wasm` built with matched release `faber` outside the repo (SHA-256 `bf3fdea1dd486831329a32a6f21be72597358040396ba7cb2b71c99311b0f8ce`) |
| Host | `Darwin`, `arm64` |
| Python / Node | Python `3.13.18` (stdlib only), Node `v24.22.1` |
| Repeat schedule | **5 interleaved E2E repeats** + **5 interleaved writer/reader breakdown repeats**, rotated `repeat % 2` |
| Memory watchdog | `ps` PGID polling every `15 ms`; abort cap `8.0 GiB` (`m8`/`m12`/`m36`/real pkg) / `13.0 GiB` (`m80`), swap Δ cap `256.0 MiB` |
| Toggle isolated | `FABER_EXPERIMENTAL_BFAB=1` only (`compact` leaves it unset); both modes pass `--no-ir-cache` on cold capture, E2E, and writer-only runs |

### Harness Fix for Default-On IR Cache

Under default-on `v2` IR caching, `emitters/wasm/tests/bench_bfab_vs_compact_h6.py` previously invoked `faber emit` and `faber build` without `--no-ir-cache` in `_capture_transport_dir`, E2E cold runs, and writer-only runs. This PR adds `--no-ir-cache` to those three cold-benchmark command paths so `compact` cannot populate `target/faber/ir/v2/` and interfere with interleaved cold measurements (while keeping `_run_cache_lifecycle` on default-on IR caching to exercise the live cache lifecycle).

### Reproduction Commands

```sh
# 1. Build matched release compiler and in-tree wasm plugin outside the repo
cargo build --locked --release -p faber
TMP_PLUGIN="$(mktemp -d)"
./target/release/faber build --release -t clif --no-ir-cache --out-dir "$TMP_PLUGIN" emitters/wasm

# 2. Verify harness unit tests and BFAB v1 golden vectors (63/63)
python3 -B -m py_compile emitters/wasm/tests/bench_bfab_vs_compact_h6.py
python3 -B -m unittest -v emitters/wasm/tests/test_bench_bfab_vs_compact_h6.py
FABER=./target/release/faber python3 -B -m unittest -v emitters/wasm/tests/bfab_v1_faber_test.py

# 3. Run m8, m12, m36, real public package, and m12 compact cache lifecycle
python3 -B emitters/wasm/tests/bench_bfab_vs_compact_h6.py \
  --faber ./target/release/faber \
  --plugin "$TMP_PLUGIN/faber-emit-wasm" \
  --profiles m8,m12,m36 \
  --package corpus/product/const-list-membership-across-modules \
  --cache-profile m12 \
  --repeats 5 \
  --breakdown-repeats 5 \
  --max-rss-gib 8.0 \
  --max-swap-delta-mib 256.0 \
  --json-out /tmp/faber-o4-part1.json \
  --markdown-out /tmp/faber-o4-part1.md

# 4. Run m80 separately
python3 -B emitters/wasm/tests/bench_bfab_vs_compact_h6.py \
  --faber ./target/release/faber \
  --plugin "$TMP_PLUGIN/faber-emit-wasm" \
  --profiles m80 \
  --repeats 5 \
  --breakdown-repeats 5 \
  --skip-cache \
  --max-rss-gib 13.0 \
  --max-swap-delta-mib 256.0 \
  --json-out /tmp/faber-o4-m80.json \
  --markdown-out /tmp/faber-o4-m80.md

# 5. Clean up temporary plugin directory
trash "$TMP_PLUGIN"
```

---

## 3. H6 (`8f6fdf67`) vs O4 (`7d8aa938`) Progression

| Target | H6 Wall Ratio | O4 Wall Ratio | Wall Δ | H6 BFAB Child RSS | O4 BFAB Child RSS | H6 Conc RSS Ratio | O4 Conc RSS Ratio | H6 Reader Ratio | O4 Reader Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m8-x2-b535` | `1.698×` | **`1.093×`** | `−0.605×` | 780.0 MiB | **182.6 MiB** (`4.27×↓`) | `2.739×` | **`0.958×`** | `2.552×` | **`1.039×`** |
| `m12-x4-b535` | `1.677×` | **`1.239×`** | `−0.438×` | 1,169.1 MiB | **273.2 MiB** (`4.28×↓`) | `2.498×` | **`0.990×`** | `2.752×` | **`1.252×`** |
| `m36-x4-b535` | `2.085×` | **`1.157×`** | `−0.928×` | 3,822.0 MiB | **881.0 MiB** (`4.34×↓`) | `2.776×` | **`0.989×`** | `2.829×` | **`1.202×`** |
| `m80-x5-b535` | `1.683×` | **`1.158×`** | `−0.525×` | 8,752.8 MiB | **2,080.2 MiB** (`4.21×↓`) | `2.690×` | **`0.990×`** | `2.962×` | **`1.253×`** |
| `const-list-membership-across-modules` | `1.307×` | **`0.998×`** | `−0.309×` | 21.2 MiB | **12.4 MiB** (`1.71×↓`) | `1.383×` | **`0.968×`** | `1.060×` | **`1.009×`** |

*(Absolute compact baselines also improved between H6 and O4 — e.g., `m80` compact E2E dropped from `6.774 s` to `4.481 s` and compact concurrent RSS dropped from `3,675.8 MiB` to `3,154.0 MiB` — so O4 ratios compare against a faster, leaner compact baseline.)*

---

## 4. O4 Summary Matrix

### 4.1 Transport Size Comparison

| Target | Modules | Compact Total (B) | BFAB v1 Total (B) | Size Ratio | Docs Compact → BFAB (B) | `package.json` Compact → BFAB (B) | Largest Doc Compact → BFAB (B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `m8-x2-b535` | 8 | 5,342,159 | 1,529,874 | **0.286×** (−71.4%) | 5,338,881 → 1,526,545 | 3,278 → 3,329 | 743,258 → 212,065 |
| `m12-x4-b535` | 12 | 8,273,790 | 2,364,204 | **0.286×** (−71.4%) | 8,268,704 → 2,359,063 | 5,086 → 5,141 | 753,438 → 214,159 |
| `m36-x4-b535` | 36 | 26,047,166 | 7,410,934 | **0.285×** (−71.5%) | 26,030,106 → 7,393,795 | 17,060 → 17,139 | 771,867 → 218,699 |
| `m80-x5-b535` | 80 | 59,148,293 | 16,806,705 | **0.284×** (−71.6%) | 59,107,119 → 16,765,408 | 41,174 → 41,297 | 800,287 → 226,329 |
| `const-list-membership-across-modules` | 3 | 265,024 | 98,395 | **0.371×** (−62.9%) | 263,993 → 97,318 | 1,031 → 1,077 | 245,685 → 79,515 |

### 4.2 End-to-End, Writer/Reader Breakdown, RSS & Parity

| Target | Modules | Compact E2E Med (s) | BFAB E2E Med (s) | Wall Ratio | Compact Writer / Reader (s) | BFAB Writer / Reader (s) | Writer Ratio | Reader Ratio | Compact Conc RSS (MiB) | BFAB Conc RSS (MiB) | RSS Ratio | Max Swap Δ (MiB) | Parity |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `m8-x2-b535` | 8 | 0.457 | 0.500 | **1.093×** | 0.215 / 0.322 | 0.271 / 0.335 | 1.257× | 1.039× | 341.6 | 327.1 | **0.958×** | +0.0 | PASS |
| `m12-x4-b535` | 12 | 0.663 | 0.822 | **1.239×** | 0.332 / 0.392 | 0.347 / 0.490 | 1.045× | 1.252× | 469.5 | 464.8 | **0.990×** | +0.0 | PASS |
| `m36-x4-b535` | 36 | 1.949 | 2.256 | **1.157×** | 0.946 / 1.085 | 1.068 / 1.304 | 1.129× | 1.202× | 1,361.5 | 1,346.9 | **0.989×** | +0.0 | PASS |
| `m80-x5-b535` | 80 | 4.481 | 5.189 | **1.158×** | 2.285 / 2.287 | 2.495 / 2.865 | 1.092× | 1.253× | 3,154.0 | 3,122.1 | **0.990×** | +0.0 | PASS |
| `const-list-membership-across-modules` | 3 | 0.099 | 0.099 | **0.998×** | 0.059 / 0.146 | 0.060 / 0.148 | 1.014× | 1.009× | 79.2 | 76.7 | **0.968×** | +0.0 | PASS |

### 4.3 Parity & `.wasm` SHA-256

| Target | `.wasm` Bytes | Unique SHA-256 (Compact, BFAB v1, Standalone Replays) | Node Parity |
| --- | ---: | --- | :---: |
| `m8-x2-b535` | 356,101 | `18c30d3383d5563887fb5335f9ec39bb325eb4b2bc8c3e18f1140f7891eada39` | `10/10 PASS` |
| `m12-x4-b535` | 553,377 | `73915b4d8b6663fc8ab2976479ba49309e8c579be99e6a4cf5d1c00b588c7a90` | `10/10 PASS` |
| `m36-x4-b535` | 1,738,295 | `154848902c31bbb944cb8d1337c2942c22680225cbe76798bb63221f9ed5fccb` | `10/10 PASS` |
| `m80-x5-b535` | 3,912,965 | `e4d613822d119882f5d83092ef9e0bd92d57f75c97a5001cb08b2e26b346347c` | `10/10 PASS` |
| `const-list-membership-across-modules` | 10,447 | `aca6f9047fcf7a88163f7aef7e54c8c2f667e6980cebb97d34440b0dab238d18` | `10/10 PASS` |

---

## 5. Raw Interleaved Repeats

Every cold E2E repeat verified: `preflight.analyses = 1`, `prepare.analyses = 0`, `hir_snapshots_encoded = N`, `hir_document_decodes = 0`, `hir_artifact_validations = N`, `plugin.capability_probes = 1`, `plugin.launches = 1`, `transport.manifest_writes = 1`.

On `m80`, both modes recorded identical structural counts (`hir_provider_snapshots_encoded = 46`, `hir_omitted_local_edges = 409`, `document_writes = 80`), differing only in wire bytes (`transport_bytes_written`: `59,148,293` vs `16,806,705`; `peak_pending_document_bytes`: `800,359` vs `226,329`).

### 5.1 `m8-x2-b535` (8 modules)

| Phase / Mode | Raw wall (s) | Median (s) | Parent RSS med (MiB) | Child RSS med (MiB) | Conc RSS med (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| E2E `compact` | 0.647, 0.443, 0.462, 0.457, 0.441 | 0.457 | 142.2 | 193.1 | 341.6 |
| E2E `bfab_v1` | 0.644, 0.528, 0.500, 0.493, 0.493 | 0.500 | 142.1 | 182.6 | 327.1 |
| Writer-only `compact` | 0.333, 0.215, 0.214, 0.215, 0.227 | 0.215 | 141.7 | — | — |
| Writer-only `bfab_v1` | 0.340, 0.271, 0.271, 0.265, 0.263 | 0.271 | 142.1 | — | — |
| Reader `compact` | 0.371, 0.268, 0.265, 0.370, 0.322 | 0.322 | — | 183.8 | — |
| Reader `bfab_v1` | 0.335, 0.326, 0.320, 0.368, 0.343 | 0.335 | — | 184.8 | — |

### 5.2 `m12-x4-b535` (12 modules)

| Phase / Mode | Raw wall (s) | Median (s) | Parent RSS med (MiB) | Child RSS med (MiB) | Conc RSS med (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| E2E `compact` | 0.777, 0.734, 0.663, 0.663, 0.618 | 0.663 | 191.8 | 277.6 | 469.5 |
| E2E `bfab_v1` | 0.897, 0.962, 0.752, 0.822, 0.758 | 0.822 | 188.5 | 273.2 | 464.8 |
| Writer-only `compact` | 0.489, 0.332, 0.328, 0.332, 0.326 | 0.332 | 187.8 | — | — |
| Writer-only `bfab_v1` | 0.513, 0.385, 0.347, 0.341, 0.340 | 0.347 | 187.6 | — | — |
| Reader `compact` | 0.486, 0.449, 0.384, 0.392, 0.387 | 0.392 | — | 280.6 | — |
| Reader `bfab_v1` | 0.463, 0.491, 0.542, 0.493, 0.481 | 0.490 | — | 288.6 | — |

### 5.3 `m36-x4-b535` (36 modules)

| Phase / Mode | Raw wall (s) | Median (s) | Parent RSS med (MiB) | Child RSS med (MiB) | Conc RSS med (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| E2E `compact` | 2.075, 1.980, 1.939, 1.888, 1.949 | 1.949 | 467.2 | 894.4 | 1,361.5 |
| E2E `bfab_v1` | 2.376, 2.246, 2.272, 2.228, 2.256 | 2.256 | 466.6 | 881.0 | 1,346.9 |
| Writer-only `compact` | 1.063, 0.946, 0.945, 0.965, 0.936 | 0.946 | 466.3 | — | — |
| Writer-only `bfab_v1` | 1.183, 1.068, 1.018, 1.058, 1.075 | 1.068 | 466.4 | — | — |
| Reader `compact` | 1.085, 1.116, 1.053, 1.114, 1.054 | 1.085 | — | 889.4 | — |
| Reader `bfab_v1` | 1.304, 1.300, 1.340, 1.291, 1.377 | 1.304 | — | 879.4 | — |

### 5.4 `m80-x5-b535` (80 modules)

| Phase / Mode | Raw wall (s) | Median (s) | Parent RSS med (MiB) | Child RSS med (MiB) | Conc RSS med (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| E2E `compact` | 4.549, 4.439, 4.484, 4.424, 4.481 | 4.481 | 985.6 | 2,054.5 | 3,154.0 |
| E2E `bfab_v1` | 5.328, 5.267, 5.189, 5.118, 5.125 | 5.189 | 985.7 | 2,080.2 | 3,122.1 |
| Writer-only `compact` | 2.285, 2.202, 2.203, 2.285, 2.297 | 2.285 | 983.8 | — | — |
| Writer-only `bfab_v1` | 2.515, 2.431, 2.528, 2.462, 2.495 | 2.495 | 983.5 | — | — |
| Reader `compact` | 2.284, 2.316, 2.287, 2.282, 2.310 | 2.287 | — | 2,317.9 | — |
| Reader `bfab_v1` | 2.901, 2.880, 2.840, 2.865, 2.816 | 2.865 | — | 2,155.2 | — |

### 5.5 `corpus/product/const-list-membership-across-modules` (3 modules)

| Phase / Mode | Raw wall (s) | Median (s) | Parent RSS med (MiB) | Child RSS med (MiB) | Conc RSS med (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| E2E `compact` | 0.208, 0.100, 0.099, 0.097, 0.099 | 0.099 | 63.3 | 0.0 | 79.2 |
| E2E `bfab_v1` | 0.211, 0.099, 0.105, 0.099, 0.097 | 0.099 | 63.3 | 12.4 | 76.7 |
| Writer-only `compact` | 0.226, 0.105, 0.058, 0.058, 0.059 | 0.059 | 7.9 | — | — |
| Writer-only `bfab_v1` | 0.208, 0.060, 0.060, 0.059, 0.058 | 0.059 | 7.9 | — | — |
| Reader `compact` | 0.151, 0.094, 0.150, 0.146, 0.094 | 0.146 | — | 2.5 | — |
| Reader `bfab_v1` | 0.148, 0.149, 0.093, 0.100, 0.268 | 0.148 | — | 0.0 | — |

*(Note: on `const-list-membership-across-modules`, the compact plugin finishes inside the `15 ms` `ps` sampling interval; on all targets, `r0` cold launch maps `target/release/faber` pages and adds `~270 MiB` identically to both modes without affecting medians.)*

---

## 6. Compact Default-On IR Cache Lifecycle (`m12-x4-b535`)

Measured with ephemeral `[check] complexity-budget = 1000` (matching D5 #332), without `--no-ir-cache`:

| Scenario | Wall (s) | Conc RSS (MiB) | Preflight | Encoded | Hit | Miss | Published | Miss Reason |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `cold_publish` | 0.872 | 748.7 | 1 | 12 | 0 | 1 | 1 | `no cached generation` |
| `warm_noop` | **0.044** | **6.8** | **0** | **0** | **1** | 0 | 0 | `null` |
| `body_edit_full_rebuild` | 0.549 | 406.6 | 1 | 1 | 0 | 1 | 1 | `input inventory mismatch (1 change(s))` |
| `broad_invalidation_full_rebuild` | 0.489 | 358.0 | 1 | 1 | 0 | 1 | 1 | `input inventory mismatch (2 change(s))` |

All four steps produced byte-identical `.wasm` (`73915b4d8b66…`) and passed Node parity. Note that `hir_snapshots_encoded = 1` on the two edit steps confirms compact incremental transport reuse is active under default-on `v2` caching, while BFAB v1 persistent caching remains explicitly unavailable (gated on deferred `H7` #356).

---

## 7. Remaining Bottlenecks Blocking `≤ 0.95×` E2E

O1–O3 solved the **memory** bottleneck (`4.2×` lower child RSS on `m80`, now `0.990×` compact concurrent RSS). What remains is purely **wall-time** cost split across *both* processes:

1. **Parent Rust BFAB writer overhead (`m80`: `+0.210 s`, `1.092×`; `m36`: `+0.122 s`, `1.129×`)**:
   - `radix_hir_fhir::sexp::encode_bfab` (`crates/radix-hir-fhir/src/sexp/envelope.rs`) calls `radix_sexp::bfab::encode_sexp_container`, which costs `+4.7%` of compact's entire `m80` E2E budget before the plugin starts.
   - To reach `≤ 0.95×` (`≤ 4.257 s` on `m80`), total savings of **`≥ 0.932 s`** are required — so the writer gap must be closed (or reversed) alongside reader improvements.
2. **Plugin streaming HIR decode (`m80`: `+0.578 s`, `1.253×`; `m36`: `+0.219 s`, `1.202×`)**:
   - `bfab_hir.decode_hir_tree` (`emitters/wasm/src/bfab_hir.fab`) pre-allocates and initializes `str_cache`/`str_loaded` (per string-table entry) and `uint_cache`/`uint_loaded`, maintains three parallel integer stack lists (`stack_first`, `stack_count`, `stack_rem`) and a per-document `map<int, bool> quoted_symbols`, and decodes strings lazily through `decode_str_at`.
   - `bfab.open_section` (`emitters/wasm/src/bfab.fab`) still runs pure-Faber per-entry RFC 3629 UTF-8 scanning (`validate_utf8_slice`) over the entire string table before decoding begins.
   - `sha256_matches_two_ranges` (`emitters/wasm/src/bfab.fab`) boxes `data` and five integer offsets into a `list<value>` array on each `package_fs:sha256_matches` native leaf call (the SHA-256 itself now executes in native Rust via `crates/faber-leaf/src/fs_confined.rs`).

---

## 8. Final Verdict & Next Steps

- **Verdict**: **NO-GO / REVISE**
- **`H7` (#356) disposition**: **DEFER.** Do not implement persisted BFAB binary cache variants yet.
- **Production default**: Keep `FABER_EXPERIMENTAL_BFAB=1` strictly opt-in and keep compact single-line package HIR text (`package_compact_hir`, #317) as the production IPC and cache format.
- **Re-entry prerequisites before revisiting `H7` (#356)**:
  1. Cut parent Rust BFAB encoding overhead in `radix_sexp::bfab::encode_sexp_container` / `crates/radix-hir-fhir/src/sexp/envelope.rs` so writer-only wall time is `≤ 1.00×` compact on `m36` and `m80`.
  2. Speed up `bfab.open_section` (move RFC 3629 UTF-8 validation to a native leaf or inline check; avoid `list<value>` boxing in `sha256_matches_two_ranges`) and tighten `bfab_hir.decode_hir_tree` so reader-only wall time beats compact text parsing by enough margin to bring E2E wall time below `0.95×` compact (`≤ 1.852 s` on `m36`, `≤ 4.257 s` on `m80`).
  3. Re-run `emitters/wasm/tests/bench_bfab_vs_compact_h6.py` with `--no-ir-cache` (already wired on cold paths by this addendum) against matched release binaries and require all three H6/O4 criteria (`all_parity_ok`, E2E wall `≤ 0.95×`, and concurrent PGID peak RSS `≤ 1.00×` on both `m36` and `m80`).
