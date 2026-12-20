# IR Cache v2 S2: Paired Release-Binary Readiness Gate & Default-On Decision Report

- **Tracking**: `#734` (IR cache v2 Track S, S2; parent epic `#727`; follows Q1–Q5 `#728`–`#732`, S1 `#733`, P0.2 `#723`, R1–R3 `#724`–`#726`, and `--no-ir-cache` `#722`)
- **Base revision**: `e1add3d82475ba8b1bf2857ecb721dd08a759e0b` (`feat(ir-cache): add faber cache CLI and warm-hit zero-write verification (#733) (#859)`), plus the 3 live S2 gate fixes shipped in this PR (§2)
- **Date**: `2026-12-20`
- **Binary profiles** (`faber 1.41.0`, `release` profile, matched to in-tree `emitters/wasm`):
  - **Default features** (`["run", "prebuilt-clif-runtime", "hir-faber", "hir-fhir"]`): SHA-256 `efd11c6336fac8d20ec6907fcb5804eb5658a121f55a8eb864d9d54c56b719ca`
  - **With `--features lir`**: SHA-256 `20645b17eb2d46e03ac166f15aefb7979545e1650d0d995422c50f3a00d68257`
- **Matched Wasm emitter plugin**: In-tree `emitters/wasm` built outside the repository with the matched default release `faber` binary (SHA-256 `f13cdc901b1c2754ce03b880b096867f0e1e30845518a2a9c0de5af6ce685477`; protocol `1`, HIR schema `169`, `package_omit_local_providers: true`, `package_compact_hir: true`, `package_bfab_versions: [1]`, `package_module_digests: true`)
- **Host / Runtimes**: `Darwin`, `arm64`, Python `3.13.18`, Node `v24.22.1`, Zstandard CLI `1.5.7`
- **Default behavior in this PR**: **Unchanged.** `FABER_IR_CACHE` remains **strictly opt-in** (`FABER_IR_CACHE=1`), and `FABER_IR_CACHE` / `FABER_IR_CACHE_BYPASS` are **not** deleted here. Per `#734` and `#727`, flipping default-on and retiring those env vars lands in its own dedicated follow-up PR **only after explicit operator approval** on this report.
- **Recommendation**: **`GO` (recommend explicit operator approval for the separate default-on flip PR)** — `0` false hits across G5, N4 (default + `--features lir`), concurrency, fault injection, and signed inputs; `0` cache mutations on pure warm hits; `0` leftover bytes after quiescent `faber cache clean`; `18` real GC eviction cycles bounded under `1.5 MB`; `5.1×` smaller cold store (`128 KB` vs `657 KB`); and `100%` of targeted Rust suites green (`318/318` `radix-program` + `74/74` `faber` integration). Track O (BFAB v1 / `#645`) remains excluded and parked. Experiment T (`#735`) is unblocked once this PR merges.

---

## 1. Executive Summary

| Gate Area | Command / Profile | Result | False Hits |
| --- | --- | :---: | :---: |
| G5 combined invalidation (`D5`/`F2`/`F6`/`G1`–`G4`/modes/errors) | `verify_combined_invalidation_g5.py` (default release) | **`29/29 PASS`** | **`0`** |
| N4 multi-command differential matrix (`build`/`emit -t wasm`, `check`, `test`, `run`, `build -t clif`, `emit -t air`/`lir`/`kir`, warnings, `--deny-warnings`) | `verify_default_on_gate_n4.py` (default release) | **`45/45 PASS`** | **`0`** |
| N4 multi-command matrix with LIR enabled | `verify_default_on_gate_n4.py --require-lir` (`--features lir` release) | **`45/45 PASS`** | **`0`** |
| Signed `.fab` inputs (`+++ signature` valid, tampered digest, malformed trailer) | `verify_default_on_gate_n4.py` (default + LIR) | **`6/6 PASS`** | **`0`** |
| Concurrent multi-process contention (`6` cold + `6` warm Wasm builds, `4` checks) | `verify_default_on_gate_n4.py` (default + LIR) | **`PASS`** (`6/6` warm hits, `6/6` 0-plugin, `0` pins, `0` bad manifests) | **`0`** |
| Sustained 20-edit GC loop + `faber cache status|doctor|gc|clean` | `verify_default_on_gate_n4.py` (default + LIR, `1.5 MB` test budget) | **`PASS`** (`18` gens evicted, `doctor` healthy, `clean` = **`0 B`** left) | **`0`** |
| Fault injection (`heads/wasm-build.json`, manifest, HIR blob ± `outputs/`, L1 blob/index, L3 `.fwlf`, read-only store) | `verify_default_on_gate_n4.py` (default + LIR) | **`8/8 PASS`** | **`0`** |
| Warm-hit zero-write trace | `verify_default_on_gate_n4.py` (read-only `0555`/`0444` store + stat snapshot) | **`PASS`** (`cache_store_mutations = 0`, `doc_writes = 0`, `plugin_launches = 0`) | **`0`** |
| `radix-program` library tests (`ir_cache`) | `cargo test --locked -p radix-program --lib ir_cache` | **`318 passed; 0 failed`** (`30.50s`) | **`0`** |
| `faber` integration suites (`ir_cache`, `signed_input`, `ir_export`, `clif_ir_cache`) | `cargo test --locked -p faber --test integration -- ...` | **`74 passed; 0 failed`** (`35.46s`) | **`0`** |

*Note on `radix-hygiene`:* `cargo test --locked -p radix-hygiene --test workspace_budgets` passed `11/12` with pre-existing budget violations on `main` solely in untouched crates (`faber-host-clif`: `unreachable!(` 7/2, `let _ =` 16/15; `radix-kir`: `.expect(` 15/7). Zero violations exist in `radix-program` or `faber`.

---

## 2. Real Issues Caught & Fixed During the S2 Release Gate

Running the live `v2` release binary against the hardened harnesses surfaced **one genuine `v2` GC bug** and **three post-Q5/`#856`/S1 harness mismatches**, all fixed cleanly in this PR without weakening any assertion:

1. **Real `v2` bug — `V2Store::reserve_budget_at` GC headroom target (`crates/radix-program/src/ir_cache/store_v2.rs`)**:
   - On the initial 20-edit loop (`budget_max_bytes = 1_500_000`), iterations 1–8 grew to `999,040 B` (`gen_cnt = 8`), then iterations 9–20 froze `blobs/`, `generations/`, and `outputs/` completely while `wasm-fragments/` continued growing (`evicted_generations = 0`).
   - **Root cause:** `reserve_budget_at` called `self.collect_garbage_with_policy(budget, protected_routes, now)` instead of targeting `budget.max_bytes.saturating_sub(incoming_bytes)`. Whenever `current_bytes <= max_bytes < current_bytes + incoming_bytes`, GC saw `over_target(bytes_before) == false`, freed `0` bytes, and `try_admit_reservation` immediately returned `V2StoreError::BudgetExceeded`.
   - **Fix:** Compute `gc_budget = StorageBudget::new(budget.max_bytes.saturating_sub(incoming_bytes), budget.stale_tmp_age)` before invoking `collect_garbage_with_policy`, matching the `v1` `ensure_publish_budget` formula. Added unit regression test `reserve_budget_evicts_unreferenced_generation_to_admit_incoming_headroom` in `crates/radix-program/src/ir_cache/store_v2_test.rs`.
   - **Verified result:** After rebuilding, iterations 9–20 cleanly evicted `18` generations (`evict=6` on iter 9, `evict=2` on iter 10, `evict=1` on iters 11–20), holding `gen_cnt = 2`, `peak_bytes = 1,050,259 B`, and `settled_bytes = 1,029,920 B` under the `1,500,000 B` cap.
2. **G5 `FBRB` envelope decoding (`emitters/wasm/tests/verify_combined_invalidation_g5.py`)**:
   - Reading `__faber_package_admission_record_v1__` via `adm_blob.read_text(encoding="utf-8")` failed on the Zstd-1 `FBRB` magic byte (`0x28 0xb5 ...`). Added `_read_v2_blob_bytes(path)` validating magic `FBRB`, version `1`, flags `0`, and exact `24 + stored_payload_len == file_len` before decompressing with `zstd -d -c` (falling back to Python `compression.zstd` / `zstandard` if available).
3. **N4 warm-hit trace fixture helper (`emitters/wasm/tests/verify_default_on_gate_n4.py`)**:
   - `_run_section_warm_hit_write_trace` called nonexistent `d5._create_synthetic_package(...)`; switched to the existing `base.build_diamond_fixture(root=work, profile=base._parse_profiles("2:2:16")[0])` helper used throughout N4.
4. **N4 canonical AIR route expectation (`emitters/wasm/tests/verify_default_on_gate_n4.py`)**:
   - Commit `13cd75e3` (`#781` / `#856`) intentionally enabled caching of canonical transformed AIR graphs on `faber emit --target air <file>` (`heads/air.json`), replacing the earlier `authored_exact` refusal path. Updated the harness to assert `emit_air_canonical_cold` (publishes `1`, creates `heads/air.json`) and `emit_air_canonical_warm` (`exact_hits == 1`, `generations_published == 0`) with exact output/exit parity against `--no-ir-cache`.

---

## 3. Paired Release Timings & Route Coverage

### 3.1 Median-of-5 Headline Release Timings (`m8-x2-b16` Wasm Build, Default Release)

Paired against forced `--no-ir-cache` clean oracle on the same fixture (`target/faber/ir/v2`, quiet single-process runs):

| Scenario | Cached (s) | Clean `--no-ir-cache` (s) | Speedup vs Clean | Notes |
| --- | ---: | ---: | ---: | --- |
| Cold build (1st run) | `0.9162` | `0.2581` *(median)* | `0.28×` | One-time `FBRB` Zstd-1 blob + L1 + L3 fragment populate |
| **Warm no-op (median of 5)** | **`0.0338`** | **`0.2581`** | **`7.65×`** | `0` plugin launches, `0` cache writes |
| Semantic leaf edit (`return 13 → 14`) | `0.1743` | `0.2581` | **`1.48×`** | Incremental frontend skip + L2 transport + L3 fragment reuse |

*(For larger release scaling across `m8`–`m80`, see [ir-cache-wasm-output-fragments-l4.md](ir-cache-wasm-output-fragments-l4.md): `m80` warm no-op `6.443 s → 0.083 s`, **77.9×** faster, `30.3 MiB` peak PGID RSS.)*

### 3.2 Full N4 Multi-Command Differential Matrix (Single-Shot, Release Binary)

Legend: `t / ref` = cached vs forced `--no-ir-cache` oracle wall time (s), `rss` = peak RSS via POSIX `wait4` (MiB), `plug` = `plugin.launches`, `H` = `exact_hits`, `A/S/L` = `analyzed/skipped/reloaded`, `E/R` = `encoded/transport_modules_reused`, `bw/bd` = `blobs_written/blobs_deduped`, `pub` = `generations_published`. All `45/45` steps passed with `0` false hits and exact exit/stdout/stderr/artifact parity.

| Step | Route | Exit (c/r) | `t / ref` (s) | RSS (MiB) | `plug` | `H` | `A/S/L` | `E/R` | `bw/bd` | `pub` | Notes |
| --- | --- | :---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| `wasm_build_opt_in_unset` | `build-wasm` | `0/0` | `0.315 / 0.317` | `301.6` | `1` | `0` | `8/0/0` | `8/0` | `0/0` | `0` | Store not created |
| `wasm_build_cold` | `build-wasm` | `0/0` | `0.903 / 0.560` | `100.7` | `1` | `0` | `8/0/0` | `8/0` | `9/0` | `1` | `27a1f5e79d3e` |
| `wasm_build_warm_noop` | `build-wasm` | `0/0` | **`0.117 / 0.691`** | **`29.4`** | **`0`** | **`1`** | **`0/0/0`** | `0/0` | `0/0` | `0` | **5.9× vs clean** (L1 hit) |
| `wasm_build_leaf_edit` | `build-wasm` | `0/0` | `0.441 / 0.310` | `66.2` | `1` | `0` | **`1/7/0`** | `1/7` | `2/7` | `1` | `248203fadf32` (7 skipped) |
| `wasm_build_mid_edit` | `build-wasm` | `0/0` | **`0.239 / 0.285`** | `65.5` | `1` | `0` | **`1/6/1`** | `1/7` | `2/7` | `1` | `79ca281e5efa` (6 skipped, 1 lazy reload) |
| `wasm_build_root_edit` | `build-wasm` | `0/0` | **`0.281 / 0.305`** | `83.5` | `1` | `0` | **`1/0/7`** | `1/7` | `2/7` | `1` | `ba4045988f13` (7 lazy reloaded) |
| `wasm_build_revert` | `build-wasm` | `0/0` | **`0.316 / 0.339`** | `88.0` | `1` | `0` | `3/0/5` | `3/5` | **`0/9`** | `1` | 100% blob dedup (`27a1f5e79d3e`) |
| `wasm_build_revert_warm` | `build-wasm` | `0/0` | **`0.043 / 0.314`** | **`29.4`** | **`0`** | **`1`** | **`0/0/0`** | `0/0` | `0/0` | `0` | **7.3× vs clean** |
| `wasm_emit_cold` | `emit-wasm` | `0/0` | `0.428 / 0.358` | `100.7` | `1` | `0` | `8/0/0` | `8/0` | `1/8` | `1` | Route-isolated head `wasm-emit` |
| `wasm_emit_warm_noop` | `emit-wasm` | `0/0` | **`0.048 / 0.491`** | **`29.3`** | **`0`** | **`1`** | **`0/0/0`** | `0/0` | `0/0` | `0` | **10.2× vs clean** |
| `wasm_emit_bypass` | `emit-wasm` | `0/0` | `0.513 / 0.553` | `98.3` | `1` | `0` | `8/0/0` | `8/0` | `0/0` | `0` | `FABER_IR_CACHE_BYPASS=1` |
| `wasm_emit_no_ir_cache_flag` | `emit-wasm` | `0/0` | `0.524 / 0.476` | `97.7` | `1` | `0` | `8/0/0` | `8/0` | `0/0` | `0` | `--no-ir-cache` flag |
| `check_cold` | `check` | `0/0` | `0.914 / 0.513` | `104.7` | `0` | `0` | `8/0/0` | `8/0` | `9/0` | `1` | Route-isolated head `check` |
| `check_warm_noop` | `check` | `0/0` | **`0.042 / 0.462`** | **`27.8`** | `0` | **`1`** | **`0/0/0`** | `0/0` | `0/0` | `0` | **11.0× vs clean** |
| `check_leaf_edit` | `check` | `0/0` | `0.664 / 0.347` | `106.2` | `0` | `0` | `8/0/0` | `8/0` | `2/7` | `1` | Conservative re-check |
| `warn_wasm_build_cold` | `warnings` | `0/0` | `2.050 / 0.778` | `104.3` | `1` | `0` | `8/0/0` | `8/0` | `9/0` | `1` | G4 replay published |
| `warn_wasm_build_warm` | `warnings` | `0/0` | **`0.070 / 0.745`** | **`29.3`** | **`0`** | **`1`** | **`0/0/0`** | `0/0` | `0/0` | `0` | **10.6× vs clean**, exact stderr |
| `warn_check_cold` | `warnings` | `0/0` | `1.270 / 0.589` | `106.2` | `0` | `0` | `8/0/0` | `8/0` | `9/0` | `1` | G4 replay published |
| `warn_check_warm` | `warnings` | `0/0` | **`0.044 / 0.705`** | **`28.7`** | `0` | **`1`** | **`0/0/0`** | `0/0` | `0/0` | `0` | **16.0× vs clean**, exact stderr |
| `warn_check_deny_warnings` | `warnings` | `65/65` | `0.651 / 0.494` | `97.2` | `0` | `0` | `8/0/0` | `0/0` | `0/0` | `0` | Policy digest mismatch |
| `warn_build_deny_warnings` | `warnings` | `64/64` | `0.027 / 0.045` | `13.6` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | `0` | Flag usage refusal parity |
| `clif_opt_in_unset` | `build-clif` | `0/0` | `0.843 / 0.288` | `104.2` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | `0` | Store not created |
| `clif_cold` | `build-clif` | `0/0` | `0.475 / 0.522` | `133.1` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | `0` | `miss=host_mir_miss` |
| `clif_warm_noop` | `build-clif` | `0/0` | `0.436 / 0.479` | `132.4` | `0` | **`1`** | `0/0/0` | `0/0` | `0/0` | `0` | Marginal (link dominates) |
| `clif_leaf_edit` | `build-clif` | `0/0` | `0.401 / 0.389` | `132.8` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | `0` | `miss=host_mir_miss` |
| `clif_revert` | `build-clif` | `0/0` | `0.626 / 0.568` | `134.1` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | `0` | `miss=host_mir_miss` |
| `clif_revert_warm` | `build-clif` | `0/0` | `0.739 / 0.640` | `132.6` | `0` | **`1`** | `0/0/0` | `0/0` | `0/0` | `0` | **Noisy/no benefit on small pkg** |
| `test_cold` | `test` | `0/0` | `0.442 / 0.243` | `85.1` | `0` | `0` | `3/0/0` | `3/0` | `4/0` | `1` | Head `test` |
| `test_warm_noop` | `test` | `0/0` | `0.218 / 0.224` | `80.0` | `0` | **`1`** | `3/0/0` | `0/0` | `0/0` | `0` | **Neutral (JIT test exec dominates)** |
| `test_source_and_proba_edit` | `test` | `0/0` | `0.247 / 0.237` | `86.5` | `0` | `0` | `3/0/0` | `3/0` | `3/1` | `1` | Invalidated on `.fab` + `.proba` |
| `test_revert` | `test` | `0/0` | `0.228 / 0.164` | `86.9` | `0` | `0` | `3/0/0` | `3/0` | **`0/4`** | `1` | 100% blob dedup |
| `run_cold` | `run` | `0/0` | `0.667 / 0.610` | `92.4` | `0` | `0` | `2/0/0` | `2/0` | `3/0` | `1` | Head `run` |
| `run_warm_noop` | `run` | `0/0` | `0.427 / 0.497` | `86.4` | `0` | **`1`** | `0/0/0` | `0/0` | `0/0` | `0` | Modest (1.16×; JIT dominates) |
| `run_leaf_edit` | `run` | `0/0` | `0.521 / 0.396` | `92.0` | `0` | `0` | `2/0/0` | `2/0` | `2/1` | `1` | Small-pkg overhead |
| `run_revert` | `run` | `0/0` | `0.521 / 0.395` | `92.1` | `0` | `0` | `2/0/0` | `2/0` | **`0/3`** | `1` | 100% blob dedup |
| `emit_air_canonical_cold` | `emit-air` | `0/0` | `0.025 / 0.019` | `31.1` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | `1` | Head `air` (`#856`) |
| `emit_air_canonical_warm` | `emit-air` | `0/0` | `0.020 / 0.020` | `24.1` | `0` | **`1`** | `0/0/0` | `0/0` | `0/0` | `0` | **Neutral on tiny file (20 ms)** |
| `emit_air_standalone_cold` | `emit-air-standalone` | `0/0` | `0.024 / 0.019` | `31.8` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | `1` | Head `air` |
| `emit_air_standalone_warm` | `emit-air-standalone` | `0/0` | `0.018 / 0.018` | `24.9` | `0` | **`1`** | `0/0/0` | `0/0` | `0/0` | `0` | **Neutral on tiny file (18 ms)** |
| `emit_lir_cold` *(default)* | `emit-lir` | `69/69` | `0.014 / 0.013` | `12.2` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | `0` | `--features lir` absent |
| `emit_lir_warm` *(default)* | `emit-lir` | `69/69` | `0.012 / 0.012` | `12.2` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | `0` | `--features lir` absent |
| `emit_lir_cold` *(`--features lir`)* | `emit-lir` | `0/0` | `0.063 / 0.041` | `37.6` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | `0` | `no cached host LIR generation exists` |
| `emit_lir_warm` *(`--features lir`)* | `emit-lir` | `0/0` | **`0.024 / 0.039`** | **`15.7`** | `0` | **`1`** | `0/0/0` | `0/0` | `0/0` | `0` | **1.64× vs clean, 2.4× lower RSS** |
| `emit_kir_eligible_cold` | `emit-kir-eligible` | `0/0` | `0.049 / 0.038` | `58.8` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | `1` | `repeat_hit_demo` |
| `emit_kir_eligible_warm` | `emit-kir-eligible` | `0/0` | `0.037 / 0.039` | `50.6` | `0` | **`1`** | `0/0/0` | `0/0` | `0/0` | `0` | **Neutral on tiny pkg (37 ms)** |
| `emit_kir_fallback_cold` | `emit-kir-fallback` | `0/0` | `0.245 / 0.207` | `87.7` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | `0` | `miss=package_kir_ineligible` |
| `emit_kir_fallback_warm` | `emit-kir-fallback` | `0/0` | `0.211 / 0.207` | `86.6` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | `0` | `miss=package_kir_ineligible` |

### 3.3 Routes With No Demonstrated Benefit / Net Overhead on Small Fixtures

Surfaced explicitly so the operator's default-on decision accounts for every route:

- **`build -t clif` (small 2-module package):** Cold and edit builds show small overhead or parity because native Cranelift codegen + C runtime linking dominate wall time (`0.40–0.74 s` warm/edit vs `0.29–0.64 s` clean). Warm `exact_hits == 1` works correctly, and larger packages will see frontend savings once tested.
- **`test` (small 2-module package):** Warm no-op (`0.218 s` vs `0.224 s`) is essentially neutral because JIT execution dominates; cold/edit incur `~10–200 ms` publish overhead.
- **`run` (small 2-module package):** Warm no-op shows modest gain (`0.427 s` vs `0.497 s`), while leaf edits pay `~125 ms` publish overhead (`0.521 s` vs `0.396 s`).
- **`emit -t air` (tiny 4-line file) & `emit -t kir` (tiny eligible package):** Warm hits are neutral (`18–37 ms` vs `18–39 ms`) because uncached parsing/emission already finishes in ~20–40 ms; cold publish adds `5–11 ms`.
- **`emit -t kir` (ineligible fixture `kernel-scale-add`):** Fails closed (`package_kir_ineligible`, `0` store created), adding only `~4–38 ms` key-eligibility overhead.
- **High-value routes:** **`build -t wasm`**, **`emit -t wasm`**, **`check`**, and **`emit -t lir`** (when compiled with `--features lir`) deliver clear, immediate wins on warm no-op (`1.64×`–`16.0×` even on small fixtures; `77.9×` on `m80`), `~3×` lower RSS (`16–29 MiB` vs `100+ MiB`), and incremental edit frontend-skip (`A/S/L = 1/7/0`, `1/6/1`, `1/0/7`).

---

## 4. SSD Wear & Write-Volume Comparison (`v2` vs. `v1` N4 Baseline)

Measured directly on `m8-x2-b16` (`target/faber/ir/v2`, `FBRB` v1 Zstd level 1) vs. the `v1` uncompressed N4 baseline (`ir-cache-default-on-gate-n4.md` §5):

| Metric | `v1` N4 Baseline (Uncompressed) | `v2` S2 (`FBRB` Zstd-1) | Improvement |
| --- | ---: | ---: | :---: |
| Cold store total (`m8-x2-b16`) | `657,309 B` | **`128,412 B`** | **`5.12×` smaller** |
| Cold `blobs/` on-disk (vs logical raw) | `607,514 B` (raw) | **`97,437 B`** (vs `734,919 B` raw; `10/10` Zstd-1) | **`7.54×` compressed** (`6.2×` vs `v1`) |
| Cold `outputs/blobs/` on-disk (vs logical raw) | `23,930 B` (raw) | **`4,675 B`** (vs `23,691 B` raw; `2/2` Zstd-1) | **`5.07×` compressed** |
| Cold `generations/` + `wasm-fragments/` | `13,208 B` + `12,541 B` | `13,209 B` + `12,541 B` | Equivalent |
| Semantic leaf edit delta (new blobs on disk) | `~608 KB` / edit | **`21,965 B`** (vs `209,486 B` raw; `3/3` Zstd-1; `+41,678 B` total) | **`9.54×` compressed** (`~15×` less total delta) |
| 20-edit loop peak / settled store | `12,709,677 B` (no eviction) | **`1,050,259 B` / `1,029,920 B`** (`18` gens evicted, `1.5 MB` cap) | **`12.3×` smaller** |
| `sync_all()` / `sync_data()` on disposable cache paths | Per-file + parent-dir `fsync` | **`0`** (`store_v2_test` + `ir_cache_output_test`; exports keep `sync_all`) | **Eliminated** |
| Pure warm-hit cache store mutations | Wrote `pins/*.json` on every read | **`0`** (read-only `0555`/`0444` store + stat snapshot) | **Zero-write** |
| Bytes remaining after quiescent `faber cache clean` | `4,391,736 B` (**`26.1%` retained**) | **`0 B` (`0.0%` retained)** | **Complete sweep** |

### Warm-Hit Write Breakdown (Isolated Read-Only Store Trace)

On `Darwin`, `strace` is unavailable, so the harness enforced `chmod 0555` on all directories and `chmod 0444` on all files under `target/faber/ir/v2`, then verified identical `(size, ino, mtime_ns)` snapshots before and after the warm hit while separating non-cache I/O:

- **Cache store mutations (`target/faber/ir/v2/`):** **`0`** (`warm_exit = 0`, `exact_hits = 1`, `plugin_launches = 0`)
- **Output materialization (user `-o` dir, CoW clone):** `1` file, `22,879 B`
- **L2 transport staging (`document_writes`):** `0`
- **Phase-counts instrumentation (test harness JSON):** `1,979 B`

*(Syscall-level `strace` tracing runs automatically on Linux hosts where `strace` is installed.)*

---

## 5. Correctness: G5, Signed Inputs, Concurrency, and Fault Injection

- **G5 (`verify_combined_invalidation_g5.py`, rev `e1add3d8`):** **`29/29 PASS`**, **`false_hits = 0`** — covers cold/warm (`27a1f5e79d3e`), incremental edits (`03` `A/S/L=1/7/0`, `04` `1/6/1`, `05` `1/0/7`), revert (`bw/bd=0/9`), G1 comptime (`07`/`07b`), G2 generic default (`08`/`08b`), G4 warning replay (`09`/`09b`), G3 device demand including corrupt-`FBRB`-envelope fail-closed recovery (`09c`–`09g`, `bw/bd=0/3`), `--deny-warnings` (`64/64` build, `65/65` check), `emit` route isolation, bypass, `check`, error/delete/repair (`14`–`18`), and `build -t clif` (`19`).
- **Signed `.fab` inputs (`+++ signature`):** **`6/6 PASS`**, **`0` false hits** — valid (`0/0`, warm `H=1`), tampered digest (`0/0`, warm `H=1`; compiler preserves trailers verbatim without cryptographic verification), malformed trailer (`65/65`, `store_exists = false`). Source bytes untouched on all `6`.
- **Multi-process concurrency (`6` cold + `6` warm Wasm builds + `4` checks):** **`PASS`** on both default and `--features lir` builds — `6/6` warm hits, `6/6` `plugin.launches == 0`, `0` lingering pins, `0` corrupt manifests, valid `heads/wasm-build.json` and `heads/check.json`, exact SHA-12 `27a1f5e79d3e`.
- **Fault injection (`8/8 PASS`, `0` false hits):** `corrupt_head_json`, `corrupt_generation_manifest`, `corrupt_hir_blob` (L1 serves verified `.wasm`), `corrupt_hir_blob_no_outputs` (rejected truncated `FBRB` header `expected 24 bytes, found 22`, healed `1/8`), `corrupt_output_blob`, `corrupt_output_index`, `corrupt_wasm_fragment` (`corrupt_fallbacks = 1`, `hits = 6`, `stored_modules = 2`), and `readonly_store` (`chmod 0555`, fail-open exact parity).
- **`faber cache` CLI audit (end of 20-edit loop + `check` + `test`):**
  - `faber cache status --json`: accurately reported `total_bytes = 1,219,134 B`, `heads = ["check", "test", "wasm-build"]`, `generations_count = 4`, `blobs_count = 86`, `outputs_index_count = 20`, `outputs_blob_count = 21`, `wasm_fragments_count = 160`, locks `available`, `legacy_v1.exists = false`.
  - `faber cache doctor --json`: **`healthy = true, error_count = 0`**.
  - `faber cache clean --json`: swept **`1,219,175 B` → `0 B`**, removed planted unexpected regular files inside `outputs/index/` and `wasm-fragments/`, preserved symlinks without following them, and left the external sentinel file intact.

---

## 6. Reconciliation of N4 §7 (`ir-cache-default-on-gate-n4.md:200-215`)

| N4 §7 Item | Status | How Closed / Reconciled |
| --- | :---: | --- |
| Extend `faber clean --ir-cache` to clean all store subtrees (`wasm-fragments/`, `check/`, `test/`) under lock while respecting active pins and symlinks | **Closed** | Replaced by `faber cache clean` (`#733` / `#859`). Sweeps every disposable entry under `target/faber/ir/v2/` (leaving **`0 B`** vs `26.1%` retained in `v1`), preserves lock files and symlinks, and cleans legacy `target/faber/ir/v1/` respecting `commit.lock` and `pins/*.json`. |
| Bound `outputs/` and `wasm-fragments/` under automatic GC | **Closed** | Unified atomic budget & GC in `V2Store` (`#729`, `#730`) plus the S2 `reserve_budget_at` headroom fix (§2 item 1) bound `blobs/`, `generations/`, `outputs/`, `wasm-fragments/`, and evictable inactive heads together. Verified across 18 live eviction cycles. |
| Expose configurable `StorageBudget` (env var / CLI flag) for CI and constrained disks | **Reconciled (intentional minimal-config decision)** | Per `#727`, **no user-facing `faber.toml` cache tables, CLI budget flags, or `faber cache config` surface** are added yet; built-in `StorageBudget::default()` (`256 MiB`) governs production use, while internal `FABER_INTERNAL_TEST_IR_CACHE_MAX_BYTES` covers deterministic GC verification. |
| Reconcile the 8 failing `faber --test integration` tests on `main` | **Closed** | Resolved in `#724` (R1 frontend-skip facts), `#725` (R2 `faber test` publication), and `#726` (R3 pre-L1 `ir_cache_exact_hit_test` assertions + `no_outputs` tamper check). Suite now passes **`74/74`**. |
| Re-run the N4 gate on a matched release binary (plus `--features lir`) with `0` false hits, `0` leftover bytes after clean, and green integration tests | **Closed** | Completed in this report (default release `efd11c6336fa` + `--features lir` release `20645b17eb2d` + matched `faber-emit-wasm` `f13cdc901b1c`): `29/29` G5, `45/45` N4 (default), `45/45` N4 (`--require-lir`), `0` false hits, `0 B` after `faber cache clean`, `318/318` `radix-program`, `74/74` `faber` integration. |
| Flip default-on in a dedicated follow-up PR behind explicit operator approval, keeping `--no-ir-cache` as the single CLI escape hatch | **Ready for operator decision** | `--no-ir-cache` is proven zero-touch across all routes (`#722`, verified in every N4 oracle comparison). **`FABER_IR_CACHE` remains opt-in** in this PR; once approved, the dedicated follow-up PR flips default-on and retires `FABER_IR_CACHE` and `FABER_IR_CACHE_BYPASS` (leaving `--no-ir-cache` as the sole CLI escape hatch). |
| Keep Track O (BFAB v1) excluded until `#645` and H6 re-entry pass | **Unchanged** | Track O (BFAB v1 / `#645`) remains parked and excluded from default-on. |

---

## 7. Recommendation & Next Steps

**Verdict: `GO` — recommend explicit operator approval to open the separate default-on flip PR.**

- Every acceptance criterion in `#734` is met on matched release binaries (default and `--features lir`) with `0` false hits, `0` pure warm-hit cache mutations, `0` leftover bytes after `faber cache clean`, `5.1×`–`12.3×` lower disk footprint under Zstd-1 `FBRB`, zero `sync_all()` on disposable `v2` paths, and `100%` passing targeted Rust suites.
- **Residual items (non-blocking for default-on approval):**
  - Run `verify_default_on_gate_n4.py` on Linux CI or a Linux host to add syscall-level `strace` evidence alongside the `Darwin` read-only store + stat snapshot proof.
  - Note the small-fixture neutral/overhead routes in §3.3 (`build -t clif`, `test`, `run`, tiny `emit -t air`/`kir`); if operator policy prefers default-on only for high-gain routes (`wasm`, `check`, `lir`) initially, scope the follow-up PR accordingly.
  - Pre-existing `radix-hygiene` budget violations in untouched `faber-host-clif` and `radix-kir` should be tracked separately.
- **Sequencing:**
  - **Parked:** Track O (BFAB v1 / `#645`).
  - **Unblocked after this PR merges:** Experiment T (`#735` checkout-local packed store benchmark).
  - **Pending explicit operator approval:** Follow-up PR flipping IR cache `v2` default-on and retiring `FABER_IR_CACHE` / `FABER_IR_CACHE_BYPASS`.

---

## 8. Reproducible Commands

```sh
# 1. Build and stage matched default release binary and Wasm emitter plugin (outside repo)
TMP_DIR="$(mktemp -d)"
cargo build --locked --release -p faber
cp target/release/faber "$TMP_DIR/faber-default"
"$TMP_DIR/faber-default" build -t clif -o "$TMP_DIR" emitters/wasm

# 2. Build and stage matched --features lir release binary
cargo build --locked --release -p faber --features lir
cp target/release/faber "$TMP_DIR/faber-lir"

# 3. Run G5 combined invalidation verifier (default release)
python3 -B emitters/wasm/tests/verify_combined_invalidation_g5.py \
  --faber "$TMP_DIR/faber-default" \
  --plugin "$TMP_DIR/faber-emit-wasm" \
  --json-out "$TMP_DIR/g5-report.json"

# 4. Run N4 multi-command readiness gate (default release)
python3 -B emitters/wasm/tests/verify_default_on_gate_n4.py \
  --faber "$TMP_DIR/faber-default" \
  --plugin "$TMP_DIR/faber-emit-wasm" \
  --kir-fixture ./corpus/product/kernel-scale-add \
  --gc-iterations 20 \
  --json-out "$TMP_DIR/n4-report.json"

# 5. Run N4 readiness gate with --require-lir (--features lir release)
python3 -B emitters/wasm/tests/verify_default_on_gate_n4.py \
  --faber "$TMP_DIR/faber-lir" \
  --plugin "$TMP_DIR/faber-emit-wasm" \
  --kir-fixture ./corpus/product/kernel-scale-add \
  --gc-iterations 20 \
  --require-lir \
  --json-out "$TMP_DIR/n4-lir-report.json"

# 6. Run targeted Rust test suites
cargo test --locked -p radix-program --lib ir_cache
cargo test --locked -p faber --test integration -- ir_cache signed_input ir_export clif_ir_cache

# 7. Clean up temporary staging directory (never use rm)
trash "$TMP_DIR"
```
