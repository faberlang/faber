# IR Cache L4: Wasm Output Caching (L1) & Fragment Reuse (L3) Benchmark Report

- **Tracking**: #609 (follows L1 #606, L2 #607, and L3 #608)
- **Status**: Verified empirical benchmark report (default behavior unchanged; `FABER_IR_CACHE=1` remains strictly opt-in)
- **Verdict**: **GO** — L1 emitted output caching eliminates the emitter child process entirely on warm no-op builds (`plugin.launches == 0`), cutting `m80` warm no-op latency from **3.701 s (D5)** down to **0.083 s** (**44.8× faster than D5**, **77.9× faster than clean**, **92.9× faster than cold**) and peak PGID RSS from **2,444 MiB (D5)** down to **30.3 MiB** (**80.7× lower than D5**, **124.3× lower than clean**). Across all 96 measured runs (`m8`, `m12`, `m36`, `m80` × 8 scenarios × 3 repeats), L3 per-module Wasm fragment caching achieved exact byte-for-byte `.wasm` SHA-256 parity and Node `host.mjs` + `browser.mjs` oracle parity with **0 false hits**, **0 corrupt fallbacks**, **0 lingering pins**, and **+0.0 MiB swap delta**.

---

## 1. Objective & Scope

This report measures the combined end-to-end impact of:
- **L1 emitted output caching (`#606`)**: caches final verified Wasm package artifacts under `<pkg>/target/faber/ir/v1/outputs/`, keyed on `ExactPackageKey` + emitter binary SHA-256 + target/flag options.
- **L2 per-module transport digests (`#607`)**: emits capability-negotiated `module_digest` entries in `package.json` (`package_module_digests: true`).
- **L3 per-module Wasm fragment caching (`#608`)**: caches lowered Wasm function bodies with string-literal relocation metadata under `<pkg>/target/faber/ir/v1/wasm-fragments/<emitter_sha256>/<module_digest>.fwlf`.

Workloads measured with `emitters/wasm/tests/bench_wasm_output_and_fragments_l4.py` (3 repeats each, fresh package copy per repeat, isolated temporary `HOME`, ephemeral `[check] complexity-budget = 1000` so the synthetic `body_lines=535` diamonds are warning-free and eligible for v1 caching):
- `m8` (`m8-x2-b535`, 8 local modules, `.wasm` = `356,101 B`)
- `m12` (`m12-x4-b535`, 12 local modules, `.wasm` = `553,377 B`)
- `m36` (`m36-x4-b535`, 36 local modules, `.wasm` = `1,738,295 B`)
- `m80` (`m80-x5-b535`, 80 local modules, `.wasm` = `3,912,965 B`)

Scenarios executed sequentially in each repeat:
1. `clean` — default build (`FABER_IR_CACHE` unset; verifies zero store creation and zero fragment stats).
2. `cold` — `FABER_IR_CACHE=1` on an empty store (populates L1 `outputs/`, L2 `blobs/` + `generations/`, and L3 `wasm-fragments/`).
3. `warm_noop` — `FABER_IR_CACHE=1` immediately after `cold` (verifies L1 output hit: `plugin.launches == 0`, `exact_hits == 1`, `preflight.analyses == 0`, `hir_snapshots_encoded == 0`, `transport.document_writes == 0`, `blobs_written == 0`).
4. `leaf_body_edit` — body-only edit in `src/core/leaf.fab` (`+ 11` → `+ 12`; updates checksum by `+(4 + 4*fan_out)` and shifts `dia:core_util`, `dia:alt_util`, and branch routes).
5. `mid_body_edit` — cumulative body-only edit in `src/mid/branch_<mid>/helper.fab` (`+100` in `helper_val()`; shifts `dia:branch_mid` and main checksum).
6. `root_body_edit` — cumulative body-only edit in `src/main.fab` (`mut int total ← 0` → `mut int total ← 17`; shifts main checksum only).
7. `revert` — restores exact baseline bytes for all 3 edited files (verifies L3 replay across all `N/N` local modules).
8. `revert_warm` — immediate no-op after `revert` (verifies L1 output hit again: `plugin.launches == 0`).

Every edit state (`clean`, `leaf_body_edit`, `mid_body_edit`, `root_body_edit`) is verified against an independently built clean (uncached) oracle for exact `.wasm` SHA-256 and Node runtime execution under both `host.mjs` and `browser.mjs` (stdout checksum, all `@ answer` routes, and missing-route outcome).

---

## 2. Environment & Reproduction Commands

| Field | Value |
| --- | --- |
| Git revision | `e5e7d0b1be0bdfff1581e3a5dbced41bedd5f501` (`feat(wasm): cache per-module lowered Wasm IR fragments keyed on module_digest (#608) (#698)`) |
| Compiler binary | `target/release/faber` (`faber 1.40.0`, SHA-256 `c2679ccdb75f1ce9ace1fe1d91925fd8ee854adafde2a4afae61ddb3630f3315`) |
| Wasm emitter plugin | In-tree `emitters/wasm` built with matched release `faber` outside repo (SHA-256 `db41c73581e0d00d767e52e8c8656e0a516e8df54ea35cbe74f7654c2c068622`) |
| Negotiated capabilities | `protocol_version: 1`, `target: "wasm"`, `input_tiers: ["hir"]`, `schema_versions: {"hir": 169}`, `package_omit_local_providers: true`, `package_compact_hir: true`, `package_bfab_versions: [1]`, `package_module_digests: true`, `supports_package: true`, `supports_build: true` |
| Host | `Darwin 27.2.0`, `arm64`, Apple M5 Max, 18 cores, `128.0 GiB` RAM |
| Runtimes | Python `3.13.18`, Node `v24.22.1` |
| Sampling / watchdogs | `sample_ms=10`, `max_rss_gib=12.0`, `max_swap_delta_mib=256.0`, `timeout_s=240.0` |

```sh
# 1. Build matched release compiler and in-tree Wasm emitter plugin (outside repo)
cargo build --release --locked -p faber
TMP_PLUGIN="$(mktemp -d)"
./target/release/faber build -t clif -o "$TMP_PLUGIN" emitters/wasm

# 2. Run L4 harness unit tests
python3 -B -m unittest -v emitters/wasm/tests/test_bench_wasm_output_and_fragments_l4.py

# 3. Run full 3-repeat benchmark across m8, m12, m36, and m80
python3 -B emitters/wasm/tests/bench_wasm_output_and_fragments_l4.py \
  --faber ./target/release/faber \
  --plugin "$TMP_PLUGIN/faber-emit-wasm" \
  --profiles m8,m12,m36,m80 \
  --repeats 3 \
  --sample-ms 10 \
  --max-rss-gib 12.0 \
  --max-swap-delta-mib 256.0 \
  --timeout-s 240 \
  --complexity-budget 1000 \
  --json-out "$TMP_PLUGIN/l4_report.json" \
  --markdown-out "$TMP_PLUGIN/l4_report.md"

# 4. Clean up temporary plugin/report directory (never use rm)
trash "$TMP_PLUGIN"
```

---

## 3. Headline Comparison: L1 Warm No-Op vs Clean, Cold & D5

| Profile (modules) | `clean` (s) | `cold` (s) | D5 `warm_noop` (s / MiB) | **L4 `warm_noop` (s / MiB)** | `revert_warm` (s / MiB) | Warm Speedup vs Clean / Cold / D5 | Peak PGID RSS Reduction vs Clean / D5 | Plugin Spawns |
| --- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m8` (8) | 0.645 | 0.806 | `0.313` / `206.8` | **`0.036` / `7.8`** | `0.039` / `13.4` | **17.86× / 22.32× / 8.7×** | **51.0× / 26.5×** | **0** |
| `m12` (12) | 0.913 | 1.124 | `0.448` / `317.4` | **`0.037` / `7.7`** | `0.036` / `7.9` | **25.01× / 30.80× / 12.3×** | **80.2× / 41.2×** | **0** |
| `m36` (36) | 2.774 | 3.567 | `1.574` / `1,027.1` | **`0.051` / `10.4`** | `0.045` / `8.3` | **54.06× / 69.50× / 30.7×** | **152.6× / 98.8×** | **0** |
| `m80` (80) | 6.443 | 7.677 | `3.701` / `2,444.3` | **`0.083` / `30.3`** | `0.077` / `30.5` | **77.93× / 92.85× / 44.8×** | **124.3× / 80.7×** | **0** |

*Note:* D5 baseline values are from [`ir-cache-noop-milestone-d5.md`](ir-cache-noop-milestone-d5.md) (`hir` schema `168`, prior to L1 `#606`, where warm no-op still launched `faber-emit-wasm` on every build). In L4, `warm_noop` and `revert_warm` bypass both frontend analysis and plugin execution completely.

---

## 4. Full Scenario Results (3 Repeats Each)

Column legend: `A / S / L` = `preflight.modules_analyzed / modules_skipped_frontend / modules_reloaded_lazy`; `Enc / Docs` = `prepare.hir_snapshots_encoded / transport.document_writes`; `Frag H / M` = L3 `hits / misses`; `Funcs skip / low` = L3 `skipped_funcs / lowered_funcs`; `Corrupt` = L3 `corrupt_fallbacks`.

### 4.1 `m8-x2-b535` (8 modules, `.wasm` = `356,101 B`)

| Scenario | Median (s) | Raw Repeats (s) | Peak PGID (MiB) | Parent / Child (MiB) | Swap Δ (MiB) | Plugin | `A / S / L` | Enc / Docs | Frag `H / M` | Funcs `skip / low` | Corrupt | `.wasm` SHA-256 | Parity |
| --- | ---: | --- | ---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | --- | :---: |
| `clean` | 0.645 | `0.653, 0.643, 0.645` | 398.1 | `164.5 / 233.8` | +0.0 | 1 | `8 / 0 / 0` | `8 / 8` | — | — | — | `18c30d3383d5` | PASS |
| `cold` | 0.806 | `0.781, 0.813, 0.806` | 426.9 | `168.5 / 262.3` | +0.0 | 1 | `8 / 0 / 0` | `8 / 8` | `0 / 8` | `0 / 24` | 0 | `18c30d3383d5` | PASS |
| `warm_noop` | **0.036** | `0.035, 0.036, 0.036` | **7.8** | **`7.8 / 0.0`** | +0.0 | **0** | **`0 / 0 / 0`** | **`0 / 0`** | — | — | — | `18c30d3383d5` | PASS |
| `leaf_body_edit` | 0.719 | `0.722, 0.719, 0.717` | 408.7 | `170.8 / 243.6` | +0.0 | 1 | `8 / 0 / 0` | `1 / 8` | **`7 / 1`** | **`20 / 4`** | 0 | `749f9f5f2a13` | PASS |
| `mid_body_edit` | 0.716 | `0.706, 0.716, 0.808` | 355.2 | `168.7 / 190.2` | +0.0 | 1 | `8 / 0 / 0` | `1 / 8` | **`7 / 1`** | **`21 / 3`** | 0 | `1ed5b0a7ea81` | PASS |
| `root_body_edit` | 0.730 | `0.696, 0.730, 0.824` | 354.5 | `167.4 / 188.3` | +0.0 | 1 | `8 / 0 / 0` | `1 / 8` | **`7 / 1`** | **`20 / 4`** | 0 | `783e223fd9fd` | PASS |
| `revert` | 0.700 | `0.700, 0.697, 0.708` | 334.9 | `167.4 / 169.4` | +0.0 | 1 | `8 / 0 / 0` | `3 / 8` | **`8 / 0`** | **`23 / 1`** | 0 | `18c30d3383d5` | PASS |
| `revert_warm` | **0.039** | `0.038, 0.039, 0.058` | **13.4** | **`13.4 / 0.0`** | +0.0 | **0** | **`0 / 0 / 0`** | **`0 / 0`** | — | — | — | `18c30d3383d5` | PASS |

### 4.2 `m12-x4-b535` (12 modules, `.wasm` = `553,377 B`)

| Scenario | Median (s) | Raw Repeats (s) | Peak PGID (MiB) | Parent / Child (MiB) | Swap Δ (MiB) | Plugin | `A / S / L` | Enc / Docs | Frag `H / M` | Funcs `skip / low` | Corrupt | `.wasm` SHA-256 | Parity |
| --- | ---: | --- | ---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | --- | :---: |
| `clean` | 0.913 | `0.940, 0.913, 0.911` | 617.5 | `220.0 / 398.7` | +0.0 | 1 | `12 / 0 / 0` | `12 / 12` | — | — | — | `73915b4d8b66` | PASS |
| `cold` | 1.124 | `1.143, 1.122, 1.124` | 670.2 | `220.4 / 451.8` | +0.0 | 1 | `12 / 0 / 0` | `12 / 12` | `0 / 12` | `0 / 34` | 0 | `73915b4d8b66` | PASS |
| `warm_noop` | **0.037** | `0.036, 0.037, 0.036` | **7.7** | **`7.7 / 0.0`** | +0.0 | **0** | **`0 / 0 / 0`** | **`0 / 0`** | — | — | — | `73915b4d8b66` | PASS |
| `leaf_body_edit` | 0.994 | `0.994, 0.961, 1.001` | 599.3 | `223.9 / 377.8` | +0.0 | 1 | `12 / 0 / 0` | `1 / 12` | **`11 / 1`** | **`30 / 4`** | 0 | `e5855636cd90` | PASS |
| `mid_body_edit` | 0.989 | `0.989, 0.964, 0.993` | 509.4 | `222.4 / 289.8` | +0.0 | 1 | `12 / 0 / 0` | `1 / 12` | **`11 / 1`** | **`31 / 3`** | 0 | `ffcd8d6a7635` | PASS |
| `root_body_edit` | 0.968 | `0.968, 0.958, 1.045` | 593.4 | `221.4 / 377.0` | +0.0 | 1 | `12 / 0 / 0` | `1 / 12` | **`11 / 1`** | **`30 / 4`** | 0 | `394899546e8f` | PASS |
| `revert` | 0.945 | `0.945, 0.944, 0.950` | 516.0 | `224.1 / 296.5` | +0.0 | 1 | `12 / 0 / 0` | `3 / 12` | **`12 / 0`** | **`33 / 1`** | 0 | `73915b4d8b66` | PASS |
| `revert_warm` | **0.036** | `0.035, 0.036, 0.038` | **7.9** | **`7.9 / 0.0`** | +0.0 | **0** | **`0 / 0 / 0`** | **`0 / 0`** | — | — | — | `73915b4d8b66` | PASS |

### 4.3 `m36-x4-b535` (36 modules, `.wasm` = `1,738,295 B`)

| Scenario | Median (s) | Raw Repeats (s) | Peak PGID (MiB) | Parent / Child (MiB) | Swap Δ (MiB) | Plugin | `A / S / L` | Enc / Docs | Frag `H / M` | Funcs `skip / low` | Corrupt | `.wasm` SHA-256 | Parity |
| --- | ---: | --- | ---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | --- | :---: |
| `clean` | 2.774 | `2.836, 2.774, 2.774` | 1587.2 | `546.4 / 1041.0` | +0.0 | 1 | `36 / 0 / 0` | `36 / 36` | — | — | — | `154848902c31` | PASS |
| `cold` | 3.567 | `3.841, 3.254, 3.567` | 1877.7 | `558.4 / 1329.2` | +0.0 | 1 | `36 / 0 / 0` | `36 / 36` | `0 / 36` | `0 / 94` | 0 | `154848902c31` | PASS |
| `warm_noop` | **0.051** | `0.053, 0.044, 0.051` | **10.4** | **`10.4 / 0.0`** | +0.0 | **0** | **`0 / 0 / 0`** | **`0 / 0`** | — | — | — | `154848902c31` | PASS |
| `leaf_body_edit` | 2.871 | `2.871, 2.806, 3.419` | 1684.5 | `553.6 / 1139.7` | +0.0 | 1 | `36 / 0 / 0` | `1 / 36` | **`35 / 1`** | **`90 / 4`** | 0 | `36093e22dedc` | PASS |
| `mid_body_edit` | 2.746 | `2.731, 2.746, 3.547` | 1688.1 | `552.9 / 1141.8` | +0.0 | 1 | `36 / 0 / 0` | `1 / 36` | **`35 / 1`** | **`91 / 3`** | 0 | `909b174e4392` | PASS |
| `root_body_edit` | 2.692 | `2.692, 2.687, 3.596` | 1719.3 | `552.6 / 1172.4` | +0.0 | 1 | `36 / 0 / 0` | `1 / 36` | **`35 / 1`** | **`90 / 4`** | 0 | `2a0eb82ec232` | PASS |
| `revert` | 2.694 | `2.653, 2.694, 3.153` | 1549.6 | `554.4 / 1002.9` | +0.0 | 1 | `36 / 0 / 0` | `3 / 36` | **`36 / 0`** | **`93 / 1`** | 0 | `154848902c31` | PASS |
| `revert_warm` | **0.045** | `0.045, 0.045, 0.057` | **8.3** | **`8.3 / 0.0`** | +0.0 | **0** | **`0 / 0 / 0`** | **`0 / 0`** | — | — | — | `154848902c31` | PASS |

### 4.4 `m80-x5-b535` (80 modules, `.wasm` = `3,912,965 B`)

| Scenario | Median (s) | Raw Repeats (s) | Peak PGID (MiB) | Parent / Child (MiB) | Swap Δ (MiB) | Plugin | `A / S / L` | Enc / Docs | Frag `H / M` | Funcs `skip / low` | Corrupt | `.wasm` SHA-256 | Parity |
| --- | ---: | --- | ---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | --- | :---: |
| `clean` | 6.443 | `6.443, 7.593, 6.098` | 3765.6 | `1152.8 / 2624.4` | +0.0 | 1 | `80 / 0 / 0` | `80 / 80` | — | — | — | `e4d613822d11` | PASS |
| `cold` | 7.677 | `8.951, 7.677, 7.120` | 4149.1 | `1168.1 / 3003.4` | +0.0 | 1 | `80 / 0 / 0` | `80 / 80` | `0 / 80` | `0 / 204` | 0 | `e4d613822d11` | PASS |
| `warm_noop` | **0.083** | `0.101, 0.083, 0.076` | **30.3** | **`30.3 / 0.0`** | +0.0 | **0** | **`0 / 0 / 0`** | **`0 / 0`** | — | — | — | `e4d613822d11` | PASS |
| `leaf_body_edit` | 5.882 | `7.106, 5.881, 5.882` | 3623.5 | `1166.0 / 2479.0` | +0.0 | 1 | `80 / 0 / 0` | `1 / 80` | **`79 / 1`** | **`200 / 4`** | 0 | `db9c3f4a2d7c` | PASS |
| `mid_body_edit` | 5.847 | `7.058, 5.847, 5.836` | 3773.2 | `1168.4 / 2627.6` | +0.0 | 1 | `80 / 0 / 0` | `1 / 80` | **`79 / 1`** | **`201 / 3`** | 0 | `f105d373821a` | PASS |
| `root_body_edit` | 5.839 | `7.566, 5.819, 5.839` | 3757.7 | `1168.7 / 2614.6` | +0.0 | 1 | `80 / 0 / 0` | `1 / 80` | **`79 / 1`** | **`200 / 4`** | 0 | `2c01d0fdc02a` | PASS |
| `revert` | 5.825 | `7.956, 5.825, 5.775` | 3734.0 | `1167.3 / 2581.9` | +0.0 | 1 | `80 / 0 / 0` | `3 / 80` | **`80 / 0`** | **`203 / 1`** | 0 | `e4d613822d11` | PASS |
| `revert_warm` | **0.077** | `0.108, 0.077, 0.072` | **30.5** | **`30.5 / 0.0`** | +0.0 | **0** | **`0 / 0 / 0`** | **`0 / 0`** | — | — | — | `e4d613822d11` | PASS |

---

## 5. On-Disk Cache Store Footprint Breakdown

Measured immediately after `cold` (initial populated state) and after `root_body_edit` (after 3 cumulative body edits):

| Profile | State | Total Store (B) | L2 HIR `blobs/` (B) | L1 `outputs/` (B) | L3 `wasm-fragments/` (B / files) |
| --- | --- | ---: | ---: | ---: | ---: |
| `m8` | `cold` | 6,082,896 | 5,378,233 | 357,150 | 334,849 (`8` files) |
| | `root_body_edit` | 9,104,648 | 7,195,225 | 1,428,600 | 430,515 (`11` files) |
| `m12` | `cold` | 9,433,184 | 8,331,256 | 554,426 | 526,422 (`12` files) |
| | `root_body_edit` | 13,146,230 | 10,222,466 | 2,217,704 | 622,088 (`15` files) |
| `m36` | `cold` | 29,740,164 | 26,246,382 | 1,739,345 | 1,677,078 (`36` files) |
| | `root_body_edit` | 37,663,851 | 28,624,639 | 6,957,380 | 1,772,744 (`39` files) |
| `m80` | `cold` | 67,527,782 | 59,633,659 | 3,914,015 | 3,788,847 (`80` files) |
| | `root_body_edit` | 83,288,339 | 62,983,069 | 15,656,060 | 3,884,514 (`83` files) |

On `m80` after `cold`, L3 Wasm fragments occupy only **5.6%** of the store (`3.79 MB` vs `59.63 MB` compact HIR text blobs), and each single-module edit adds only ~`47.6 KB` (`leaf`/`mid`) or `0.4 KB` (`root`) to `wasm-fragments/`.

---

## 6. Key Findings & Follow-Up Caveats

1. **L1 output caching delivers order-of-magnitude warm wins**: `warm_noop` and `revert_warm` hit `outputs/` directly before preflight analysis or emitter launch (`plugin.launches == 0`, `preflight.analyses == 0`, `transport.document_writes == 0`, `blobs_written == 0`), reaching **77.9× vs clean** and **44.8× vs D5** on `m80` with `30.3 MiB` peak RSS (`+0.0 MiB` swap delta).
2. **L3 fragment caching skips lowering for every unchanged local module**: Across all profiles, `leaf_body_edit`, `mid_body_edit`, and `root_body_edit` hit `(N-1)/N` local modules (`corrupt_fallbacks == 0`) and skipped `98%–99%` of functions on `m80` (`200–201 / 204` skipped). On `revert`, all `N/N` local modules hit L3 (`80/80`, `203 / 204` skipped on `m80`).
3. **1 unkeyed external provider function (`extlib:badge::tag()`) always lowers cleanly**: Diamond fixtures import 1 embedded external library module whose unit carries no local `module_digest` in `package.json`. Per L3 fail-closed rules (`emitters/wasm/src/emit.fab`), it is never read from or written to `wasm-fragments/` and lowers cleanly on every emitter invocation (`lowered_funcs = 1` on `revert`).
4. **Incremental edit wall time is still dominated by HIR parsing and frontend analysis**: Even when L3 skips `200/204` function lowerings on `m80` (turning `clean` `6.443 s` into `5.825–5.882 s`, **~1.10×** faster), two remaining bottlenecks dominate:
   - **Emitter-side HIR text parsing**: `faber-emit-wasm` still parses all 80 compact HIR text documents (~59 MB) to compute `sym_ctx_digest` and assemble the final `.wasm` (`2.48–2.63 GiB` child RSS).
   - **Frontend skip fallback observed on `HEAD` (`e5e7d0b1`)**: On all incremental edits in this sweep, `ir_cache.last_frontend_skip_reason` reported `"baseline lacks frontend-skip library facts"`, causing `A = N, S = 0, L = 0` while L1/F1 transport reuse still succeeded (`transport_modules_reused = N-1` on single-file edits, `N-3` on 3-file revert; `hir_snapshots_encoded = 1` on single-file edits). Restoring frontend-skip library facts on the `package_module_digests` path is a clean follow-up opportunity that would cut the `~1.16 GiB` parent compiler cost on incremental edits.
5. **Single-generation exact lookup on `revert`**: Because `evaluate_exact_hit_candidate` matches only against `head.json` (the latest generation), reverting from `root_body_edit` back to the baseline takes the incremental L2/L3 path (`plugin.launches == 1`, `frag = N/0`), and the following `revert_warm` hits L1 immediately (`plugin.launches == 0`, `0.077 s` on `m80`).
6. **Zero parity or safety regressions**: Every run across `m8`–`m80` matched its isolated clean oracle byte-for-byte (`.wasm` SHA-256) and passed both `host.mjs` and `browser.mjs` Node execution checks with `0` lingering pins and `0` corrupt fallbacks.
