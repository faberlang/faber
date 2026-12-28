# IR Cache N4: Default-On Readiness Gate & Rollout Recommendation

- **Tracking**: `#617` (IR cache Track N, N4; follows Tracks K, L, M, N1–N3, and P)
- **Tested revision**: `8932c080cf64af5fdd59f79f4d953df104312543` (`feat(ir-cache): wire G3 device demand and G5 combined eligibility gate (#603) (#705)`)
- **Date**: `2026-12-20`
- **Status**: **Superseded** by [IR Cache v2 Release Gate S2 §6](ir-cache-v2-release-gate-s2.md#6-reconciliation-of-n4-7-ir-cache-default-on-gate-n4md200-215). The current maintenance interface is `faber cache status|doctor|gc|clean`, implemented in `crates/faber/src/commands/cache.rs`; the audit below preserves the tested revision.
- **Binary profile**: **Debug** (`target/debug/faber`, `faber 1.40.0`, default features `["run", "prebuilt-clif-runtime", "hir-faber", "hir-fhir"]`, SHA-256 `4b1578c73af37cd000b9647b66dee1b4ca710dad1ba43b50a7315be883ee5827`)
- **Matched Wasm emitter plugin**: In-tree `emitters/wasm` built outside the repo with the matched debug `faber` binary (SHA-256 `db41c73581e0d00d767e52e8c8656e0a516e8df54ea35cbe74f7654c2c068622`; protocol `1`, HIR schema `169`, `package_omit_local_providers: true`, `package_compact_hir: true`, `package_bfab_versions: [1]`, `package_module_digests: true`)
- **Host / Runtimes**: `Darwin`, `arm64`, Python `3.13.18`, Node `v24.22.1`
- **Current default behavior**: IR caching is default-on; `--no-ir-cache` disables it. The measurements and recommendation below describe the historical tested revision, except where explicitly marked as current.
- **Recommendation**: **`CONDITIONAL GO`** — **0 false hits** across every live differential check, concurrency race, signed-input probe, sustained edit loop, and fault injection; at the tested revision, hold default-on until `faber clean --ir-cache` / GC covers all cache subtrees (`wasm-fragments/`, `check/`, `test/`, `outputs/`) and the 8 pre-existing `faber --test integration` failures on `main` are resolved or reconciled.

---

## 1. Executive Summary

| Gate Area | Command / Harness | Result | False Hits |
| --- | --- | :---: | :---: |
| G5 combined invalidation (`D5`/`F2`/`F6`/`G1`–`G4`/modes/errors) | `emitters/wasm/tests/verify_combined_invalidation_g5.py` | **`29/29 PASS`** | **`0`** |
| Multi-command differential matrix (`build -t wasm`, `emit -t wasm`, `check`, `test`, `run`, `build -t clif`, `emit -t air/lir/kir`, warnings, `--deny-warnings`) | `emitters/wasm/tests/verify_default_on_gate_n4.py` | **`40/40 PASS`** | **`0`** |
| Signed inputs (`+++ signature` valid, tampered digest, malformed trailer) | `verify_default_on_gate_n4.py` (signed section) | **`6/6 PASS`** | **`0`** |
| Multi-process concurrency (`6` cold + `6` warm Wasm builds, `4` checks) | `verify_default_on_gate_n4.py` (concurrency section) | **`PASS`** (`6/6` warm hits, `6/6` 0-plugin, `0` pins, `0` corrupt manifests) | **`0`** |
| Sustained 20-edit loop + `faber clean --ir-cache` | `verify_default_on_gate_n4.py` (GC/clean section) | **`PASS`** (sources untouched; **subtree cleanup gap documented in §5**) | **`0`** |
| Fault injection (`head.json`, manifest, HIR blob ± `outputs/`, L1 blob/index, L3 `.fwlf`, read-only store) | `verify_default_on_gate_n4.py` (fault section) | **`8/8 PASS`** | **`0`** |
| `faber` integration test suites (`ir_cache`, `signed_input`, `ir_export`, `clif_ir_cache`) | `cargo test --locked -p faber --test integration -- ...` | **`56 passed; 8 failed`** *(all fail-closed; §6)* | **`0`** |
| `radix-program` library tests (`ir_cache`) | `cargo test --locked -p radix-program --lib ir_cache` | **`286 passed; 0 failed; 0 ignored`** (`21.25s`) | **`0`** |

*Binary profile note:* All N4 timings and RSS figures below were collected using an **unoptimized debug** `faber` binary (with default Cargo features). For release-binary warm/incremental performance scaling across `m8`–`m80`, see [ir-cache-wasm-output-fragments-l4.md](ir-cache-wasm-output-fragments-l4.md) (`m80` release warm no-op: `6.443 s → 0.083 s`, **77.9×** faster, `30.3 MiB` peak PGID RSS, `plugin.launches == 0`).

---

## 2. G5 Combined Invalidation Verification (at `8932c080`)

Executed `emitters/wasm/tests/verify_combined_invalidation_g5.py` against the matched debug `faber` binary and `faber-emit-wasm` plugin:

- **Result**: **`passed=29/29`, `false_hits=0`** (`rev=8932c080`).
- **Key highlights**:
  - Core exact hit (`02_warm_noop`): `A/S/L=0/0/0`, `E/D/R=0/0/0`, `H=1`, `.wasm` SHA-12 `27a1f5e79d3e`.
  - Incremental edits (`03_leaf_body_edit`, `04_mid_helper_edit`, `05_root_edit`): `E/R=1/7`, `bw/bd=2/7`, exact `.wasm` parity (`248203fadf32`).
  - Revert (`06_edit_and_revert`): `bw/bd=0/9` (100% blob deduplication), restored exact baseline SHA-12 `27a1f5e79d3e`.
  - Live G1 (`07`/`07b`), G2 (`08`/`08b`), G4 warning replay (`09`/`09b`): all cold-published and served live exact hits (`H=1, A=0, E=0`).
  - Live G3 device demand (`09c`–`09g`): cold publish with `device_demand_digest` (`44150381ab66`), warm exact hit (`H=1`), corrupt-blob fail-closed rebuild (`bw/bd=0/3`), caller-edit transport reuse (`E/R=1/1`, `afe1be6df126`), and post-edit exact hit (`H=1`).
  - Modes & exclusions: `10a` `build --deny-warnings` (`64/64`), `10b` `check --deny-warnings` (`65/65`), `11` `emit` route isolation (`bw/bd=1/8`), `12` historical environment bypass (`miss=bypassed`), `13` `check` isolated `ir/v1/check` subtree, `19` `build -t clif` ignored Wasm store.
  - Errors & recovery: `14` syntax error (`65/65`), `15` type error (`65/65`), `16` deleted provider (`65/65`), `17` repair (`H=1`, `27a1f5e79d3e`), `18` post-repair warm hit (`H=1`).

---

## 3. Multi-Command Differential Matrix (`verify_default_on_gate_n4.py`)

Legend: `t` = wall time (s), `ref` = isolated uncached clean invocation wall time (s), `rss` = per-invocation peak RSS via POSIX `wait4` (MiB), `plug` = `plugin.launches`, `H` = `exact_hits`, `A/S/L` = `analyzed/skipped/reloaded`, `E/R` = `encoded/transport_modules_reused`, `bw/bd` = `blobs_written/blobs_deduped`.

At the tested revision, all 40 steps passed (`ok=True`, `false_hits=0`, exit code / `.wasm` SHA-256 / normalized stdout & stderr exact parity with clean reference).

The AIR rows below describe the current contract rather than measured results from that historical run; see `crates/faber/tests/standalone_air_ir_cache_cli_test.rs:233` and `:298` (see also the canonical and shared-slot tests at `:306` and `:420`) for the test receipt.

| Step | Route | Exit (c/r) | `t` / `ref` (s) | RSS (MiB) | `plug` | `H` | `A/S/L` | `E/R` | `bw/bd` | Notes |
| --- | --- | :---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: | --- |
| `wasm_build_opt_in_unset` | `build-wasm` | `0/0` | `0.512 / 0.481` | `236.2` | `1` | `0` | `8/0/0` | `8/0` | `0/0` | Store not created (`store_created=false`) |
| `wasm_build_cold` | `build-wasm` | `0/0` | `0.761 / 0.501` | `111.9` | `1` | `0` | `8/0/0` | `8/0` | `9/0` | `no cached generation` (`27a1f5e79d3e`) |
| `wasm_build_warm_noop` | `build-wasm` | `0/0` | **`0.083 / 0.492`** | **`36.5`** | **`0`** | **`1`** | **`0/0/0`** | `0/0` | `0/0` | **5.9× vs clean, 9.2× vs cold** (L1 hit) |
| `wasm_build_leaf_edit` | `build-wasm` | `0/0` | `0.721 / 0.488` | `110.3` | `1` | `0` | `8/0/0` | `1/7` | `2/7` | `248203fadf32` |
| `wasm_build_mid_edit` | `build-wasm` | `0/0` | `0.702 / 0.487` | `110.5` | `1` | `0` | `8/0/0` | `1/7` | `2/7` | `248203fadf32` |
| `wasm_build_root_edit` | `build-wasm` | `0/0` | `0.709 / 0.487` | `112.3` | `1` | `0` | `8/0/0` | `1/7` | `2/7` | `248203fadf32` |
| `wasm_build_revert` | `build-wasm` | `0/0` | `0.683 / 0.491` | `112.7` | `1` | `0` | `8/0/0` | `3/5` | `0/9` | Baseline SHA restored (`27a1f5e79d3e`) |
| `wasm_build_revert_warm` | `build-wasm` | `0/0` | **`0.078 / 0.492`** | **`36.5`** | **`0`** | **`1`** | **`0/0/0`** | `0/0` | `0/0` | **6.3× vs clean** (L1 hit) |
| `wasm_emit_cold` | `emit-wasm` | `0/0` | `0.729 / 0.486` | `112.6` | `1` | `0` | `8/0/0` | `8/0` | `1/8` | Route-isolated from `build` |
| `wasm_emit_warm_noop` | `emit-wasm` | `0/0` | **`0.080 / 0.487`** | **`36.5`** | **`0`** | **`1`** | **`0/0/0`** | `0/0` | `0/0` | **6.1× vs clean** (L1 hit) |
| `wasm_emit_bypass` | `emit-wasm` | `0/0` | `0.487 / 0.482` | `109.6` | `1` | `0` | `8/0/0` | `8/0` | `0/0` | Historical environment bypass (retired) |
| `wasm_emit_no_ir_cache_flag` | `emit-wasm` | `0/0` | `0.488 / 0.483` | `109.5` | `1` | `0` | `8/0/0` | `8/0` | `0/0` | `--no-ir-cache` flag |
| `check_cold` | `check` | `0/0` | `0.707 / 0.426` | `116.1` | `0` | `0` | `8/0/0` | `8/0` | `9/0` | Isolated `ir/v1/check` |
| `check_warm_noop` | `check` | `0/0` | **`0.040 / 0.420`** | **`37.0`** | `0` | **`1`** | **`0/0/0`** | `0/0` | `0/0` | **10.5× vs clean, 17.7× vs cold** |
| `check_leaf_edit` | `check` | `0/0` | `0.698 / 0.425` | `117.0` | `0` | `0` | `8/0/0` | `8/0` | `2/7` | Conservative re-check |
| `warn_wasm_build_cold` | `warnings` | `0/0` | `0.777 / 0.479` | `112.1` | `1` | `0` | `8/0/0` | `8/0` | `9/0` | Published with G4 replay |
| `warn_wasm_build_warm` | `warnings` | `0/0` | **`0.085 / 0.483`** | **`36.9`** | **`0`** | **`1`** | **`0/0/0`** | `0/0` | `0/0` | Exact warning stderr replayed |
| `warn_check_cold` | `warnings` | `0/0` | `0.750 / 0.420` | `117.7` | `0` | `0` | `8/0/0` | `8/0` | `9/0` | Published with G4 replay |
| `warn_check_warm` | `warnings` | `0/0` | **`0.040 / 0.421`** | **`37.8`** | `0` | **`1`** | **`0/0/0`** | `0/0` | `0/0` | Exact warning stderr replayed |
| `warn_check_deny_warnings` | `warnings` | `65/65` | `0.471 / 0.421` | `108.0` | `0` | `0` | `8/0/0` | `0/0` | `0/0` | Policy digest mismatch; no publish |
| `warn_build_deny_warnings` | `warnings` | `64/64` | `0.011 / 0.011` | `14.7` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | Flag usage refusal parity |
| `clif_opt_in_unset` | `build-clif` | `0/0` | `0.575 / 0.507` | `118.2` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | Store not created; stdout `37` |
| `clif_cold` | `build-clif` | `0/0` | `0.571 / 0.503` | `147.8` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | stdout `37` (HostMirCache) |
| `clif_warm_noop` | `build-clif` | `0/0` | `0.544 / 0.506` | `147.4` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | stdout `37` |
| `clif_leaf_edit` | `build-clif` | `0/0` | `0.576 / 0.509` | `148.1` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | stdout `38` |
| `clif_revert` | `build-clif` | `0/0` | `0.565 / 0.507` | `147.6` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | stdout `37` |
| `test_cold` | `test` | `0/0` | `0.421 / 0.260` | `96.9` | `0` | `0` | `3/0/0` | `3/0` | `4/0` | Isolated `ir/v1/test` |
| `test_warm_noop` | `test` | `0/0` | `0.273 / 0.260` | `90.2` | `0` | **`1`** | `3/0/0` | `0/0` | `0/0` | Normalized JSON exact match |
| `test_source_and_proba_edit` | `test` | `0/0` | `0.424 / 0.257` | `98.0` | `0` | `0` | `3/0/0` | `3/0` | `3/1` | Invalidated on `.fab` + `.proba` edit |
| `test_revert` | `test` | `0/0` | `0.397 / 0.259` | `97.9` | `0` | `0` | `3/0/0` | `3/0` | `0/4` | 100% blob dedup |
| `run_cold` | `run` | `0/0` | `1.312 / 0.947` | `107.7` | `0` | `0` | `2/0/0` | `2/0` | `3/0` | stdout `37` |
| `run_warm_noop` | `run` | `0/0` | `0.952 / 0.931` | `101.5` | `0` | **`1`** | **`0/0/0`** | `0/0` | `0/0` | stdout `37` |
| `run_leaf_edit` | `run` | `0/0` | `1.320 / 0.929` | `107.6` | `0` | `0` | `2/0/0` | `2/0` | `2/1` | stdout `38` |
| `run_revert` | `run` | `0/0` | `1.294 / 0.927` | `107.6` | `0` | `0` | `2/0/0` | `2/0` | `0/3` | stdout `37` |
| `emit_air_canonical_cold` / `emit_air_canonical_warm` | `emit-air` | — | — | — | — | `0` / `1` | — | — | — | Current contract: cold publishes one generation to `target/faber/ir/v2` (`heads/air.json`); warm exact-hits with byte-identical output; `--no-ir-cache` touches nothing. |
| `emit_air_standalone_cold` / `emit_air_standalone_warm` | `emit-air-standalone` | — | — | — | — | `0` / `1` | — | — | — | Current harness checks cold miss, warm hit and uncached parity; standalone and canonical routes share the AIR slot. |
| `emit_lir_cold` / `warm` | `emit-lir` | `69/69` | `0.011 / 0.010` | `12.2` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | Optional `--features lir` absent in default build |
| `emit_kir_cold` / `warm` | `emit-kir` | `0/0` | `0.509 / 0.496` | `103.3` | `0` | `0` | `0/0/0` | `0/0` | `0/0` | `store_exists=false` (fail-closed bypass on fixture) |

*Note on `build -t clif`*: `HostMirCache` does not currently emit `ir_cache` phase counters; end-to-end cache behavior is covered directly by `clif_ir_cache_test` (all passed in §6).

*Note on `emit -t kir`*: `corpus/product/kernel-scale-add` completed with exact stdout/exit parity and `store_exists=false` because `kir_document::build_cache_request` fails closed whenever any cache key dimension cannot be proven.

---

## 4. Signed Inputs, Concurrency, and Fault Injection

### 4.1 Signed `.fab` Inputs (`+++ signature` frontmatter)

| Case | Exit (c/r) | `.wasm` Match | Diag Match | Source Bytes Untouched | Store Created | `exact_hits` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `signed_valid_cold` | `0/0` | PASS | PASS | PASS | Yes | `0` |
| `signed_valid_warm` | `0/0` | PASS | PASS | PASS | Yes | **`1`** |
| `signed_tampered_digest_cold` | `0/0` | PASS | PASS | PASS | Yes | `0` |
| `signed_tampered_digest_warm` | `0/0` | PASS | PASS | PASS | Yes | **`1`** |
| `signed_malformed_trailer_cold` | `65/65` | PASS | PASS | PASS | **No** | `0` |
| `signed_malformed_trailer_warm` | `65/65` | PASS | PASS | PASS | **No** | `0` |

*Transparency note:* `+++ signature` frontmatter scanning parses and preserves trailers verbatim without performing cryptographic digest verification during compilation (signature verification belongs to external verification/policy tooling). Consequently, `signed_tampered_digest` matches the uncached clean build identically (exit `0`), while malformed trailers fail closed with exit `65` and create zero store state.

### 4.2 Concurrent Multi-Process Contention

- **Workload**: 6 parallel cold `faber build -t wasm --package` processes, followed by 6 parallel warm `faber build -t wasm --package` processes, followed by 4 parallel `faber check` processes sharing one package store (`target/faber/ir/v1`).
- **Result**: **`PASS`** — all 16 processes exited `0`; all 12 Wasm builds matched clean oracle SHA-12 `27a1f5e79d3e`; **`6/6`** warm builds hit exact cache with **`6/6`** `plugin.launches == 0`; **`0`** lingering `pins/*.json`; **`0`** corrupt generation manifests; `head.json` valid in both `ir/v1` and `ir/v1/check`.

### 4.3 Fault Injection

| Fault Scenario | Exit | `.wasm` Match | Sources Untouched | `plug` | `H` | Miss / Recovery Behavior |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| `corrupt_head_json` | `0` | PASS | PASS | `1` | `0` | `no cached generation` (deduped `0/9` blobs) |
| `corrupt_generation_manifest` | `0` | PASS | PASS | `1` | `0` | `no cached generation` (deduped `0/9` blobs) |
| `corrupt_hir_blob` *(with L1 `outputs/`)* | `0` | PASS | PASS | `0` | `1` | Served verified L1 `.wasm` artifact directly (exact SHA parity) |
| `corrupt_hir_blob_no_outputs` *(no `outputs/`)* | `0` | PASS | PASS | `1` | `0` | Rejected corrupt blob (`blob length mismatch: expected 59494 bytes, found 22 bytes`), healed (`1/8`) |
| `corrupt_output_blob` | `0` | PASS | PASS | `1` | `1` | HIR exact hit fell back to plugin on corrupt L1 blob; exact `.wasm` parity |
| `corrupt_output_index` | `0` | PASS | PASS | `1` | `1` | HIR exact hit fell back to plugin on corrupt L1 index; exact `.wasm` parity |
| `corrupt_wasm_fragment` *(`.fwlf`)* | `0` | PASS | PASS | `1` | `0` | Clean rebuild with exact `.wasm` parity (`2/7`) |
| `readonly_store` (`chmod 0555`) | `0` | PASS | PASS | `1` | `0` | Fail-open (`Permission denied`), exact `.wasm` parity |

---

## 5. Sustained Edit Loop, Disk Usage, and `faber clean --ir-cache` Audit

Ran 20 consecutive distinct edits to `leaf.fab` on `m8-x2-b16` with caching enabled (default hardcoded `StorageBudget::default().max_bytes = 256 MiB`, 80% GC trigger = `204.8 MiB`):

| Iteration | Total Store (B) | `blobs/` (B) | `generations/` (B) | `outputs/` (B) | `wasm-fragments/` (B) | Wall Time (s) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `657,309` | `607,514` | `13,208` | `23,930` | `12,541` | `0.728` |
| `5` | `3,194,565` | `3,037,570` | `66,040` | `28,134` | `62,705` | `0.779` |
| `10` | `6,366,177` | `6,075,181` | `132,080` | `33,389` | `125,410` | `0.788` |
| `15` | `9,537,922` | `9,112,926` | `198,120` | `38,644` | `188,115` | `0.818` |
| `20` | `12,709,677` | `12,150,681` | `264,160` | `43,899` | `250,820` | `0.799` |

Linear growth on `m8-x2-b16` is ~`634 KB/edit` (~`608 KB` HIR blobs, `13.2 KB` generation manifest, `12.5 KB` `.fwlf` fragment, `1.05 KB` L1 output index/blob), well under the `256 MiB` default budget. Bounded opportunistic GC eviction under tight `StorageBudget` is verified by `ir_cache_maintenance_test::opportunistic_gc_keeps_store_bounded_and_fails_open_on_readonly_root` (passed in §6).

### `faber clean --ir-cache` Audit *(Historical Operational Gap)*

This command was retired in #733/#859 and replaced by `faber cache clean`; the results below describe the retired command, not its replacement. See the successor report for reconciliation.

After populating `check/` and `test/` subtrees on the same package and restoring `leaf.fab`, ran `faber clean --ir-cache <pkg>`:

- **Exit code**: `0` (`cleaned IR cache: 12458857 bytes removed`)
- **Authored `.fab` source files untouched**: **`True`** (100% before/after SHA-256 match)

| Subtree | Before Clean (B) | After Clean (B) | Status |
| --- | ---: | ---: | --- |
| `blobs/` | `12,150,681` | `0` | Removed |
| `generations/` | `264,160` | `0` | Removed |
| `outputs/` | `43,899` | `0` | Removed |
| `head.json` | `117` | `0` | Removed |
| **`wasm-fragments/`** | **`250,820`** | **`250,820`** | **LEFT BEHIND** |
| **`check/`** | **`2,070,419`** | **`2,070,419`** | **LEFT BEHIND** |
| **`test/`** | **`2,070,497`** | **`2,070,497`** | **LEFT BEHIND** |
| **Total** | **`16,850,593`** | **`4,391,736`** | **`26.1%` retained** |

At the tested revision, the following gaps were observed in code inspection. The retired `crates/faber/src/commands/clean.rs` has been replaced by `crates/faber/src/commands/cache.rs` (`clean_ir_cache_at`); `publish_emitted_output` no longer calls `collect_garbage`, and v2 GC lives in `V2Store` (`crates/radix-program/src/ir_cache/store_v2.rs`). See the successor report for current status:
1. `crates/faber/src/commands/clean.rs` (`clean_ir_cache_at`) hooks only `outputs/` and does not sweep `wasm-fragments/`, `check/`, or `test/`.
2. `crates/faber/src/commands/ir_cache_output.rs` (`publish_emitted_output`) calls `collect_garbage` only on the IR store (`blobs/`/`generations/`) when `ir_bytes + out_bytes + incoming_bytes > budget.max_bytes`; it does not evict stale `outputs/` blobs or `wasm-fragments/` files.
3. `StorageBudget::default()` (`256 MiB`) has no CLI flag or environment variable override for CI or constrained disks.

---

## 6. Known Caveats & Pre-Existing Test Inventory (at `8932c080`)

### 6.1 `cargo test --locked -p faber --test integration -- ir_cache signed_input ir_export clif_ir_cache`

Result: **`56 passed; 8 failed; 0 ignored`** (`23.88s`, **0 false hits**). Every failing test fell into one of three non-false-hit buckets:

1. **Stale pre-L1 output-cache assertions (2 tests)** in `ir_cache_exact_hit_test`:
   - `reduced_wasm_diamond_cold_vs_warm_hit_and_directory_parity` (`:397`): expects `transport.document_writes == 4`, observed `0` because L1 output caching (`#606`) skips transport writes and plugin launch on exact hit.
   - `tampered_cached_blob_falls_back_safely_and_heals` (`:620`): expects `exact_hits == 0` with an HIR blob tampered, observed `1` (exact byte parity) because L1 `outputs/` serves the verified `.wasm` blob independently. Verified fail-closed without `outputs/` in `corrupt_hir_blob_no_outputs` (§4.3).
2. **Frontend-skip fallback (`"baseline lacks frontend-skip library facts"`) (4 tests)**:
   - `ir_cache_frontend_skip_test::two_module_body_edit_skips_caller_frontend_and_matches_clean_bytes` (`:424`)
   - `ir_cache_frontend_skip_test::m8_diamond_leaf_sel_body_edit_analyzes_1_of_8_and_matches_clean_bytes` (`:539`)
   - `ir_cache_lazy_reload_test::m8_mixed_builds_cover_repeat_leaf_mid_root_and_simultaneous_edits` (`:454`)
   - `ir_cache_lazy_reload_test::m8_signature_external_unsupported_and_corrupt_blob_fall_back_safely` (`:887`)
   - All 4 fail closed conservatively (`modules_analyzed = N`, `modules_skipped_frontend = 0`, `modules_reloaded_lazy = 0`) while still reusing transport (`transport_modules_reused = N - 1`, `hir_snapshots_encoded = 1`) and matching clean output byte-for-byte. Matches the caveat recorded in [ir-cache-wasm-output-fragments-l4.md](ir-cache-wasm-output-fragments-l4.md) §6 item 4.
3. **`faber test` conservative non-publication (2 tests)** in `ir_cache_run_and_test`:
   - `test_ir_cache_warning_bypass_and_standalone_opt_out` (`:455`): `generations_published == 0` (expected `1`) on warning-bearing `faber test --json`.
   - `run_and_test_ir_cache_invalidate_on_library_edit` (`:751`): `generations_published == 0` (expected `1`) on `faber test` importing a local library (`run` published `1`). Zero false hits; output matches clean.

### 6.2 Other Known Caveats

- **`emitter_package.rs` pre-policy diagnostic severity**: Retained per [ir-cache-allowlist-g5.md](ir-cache-allowlist-g5.md) §8 item 2 — `capture_diagnostic_replay_record` fails closed whenever `DiagnosticReplayPolicy::resolve_severity` disagrees with the producer diagnostic severity (e.g., soft deprecations such as `W0059`).
- **Track O (BFAB v1)**: Remains parked/experimental (`FABER_EXPERIMENTAL_BFAB=1`) pending `#645` and H6 re-entry criteria ([bfab-production-decision-h6.md](bfab-production-decision-h6.md)).
- **`emit --target air` / `lir` / `kir`**: Canonical and standalone AIR require `AirMathPolicy::AuthoredExact` and refuse `MaterializedExecutable`; cold canonical emission publishes one generation to `target/faber/ir/v2/heads/air.json`, warm emission exact-hits byte-identically, and `--no-ir-cache` touches nothing (see `crates/faber/tests/standalone_air_ir_cache_cli_test.rs:233` and `:298`); `emit --target lir` requires `--features lir`; package KIR fails closed whenever any key dimension cannot be proven.

---

## 7. Recommendation & Operator Cutover Checklist

**Verdict: `CONDITIONAL GO`.** Correctness and fail-closed safety are verified (`0` false hits across G5, N4 multi-command matrix, signed inputs, concurrency, sustained edits, and fault injection). The following checklist records the recommendation at the tested revision; default-on has since landed:

- [ ] **Ensure `faber cache clean` cleans all store subtrees** (`wasm-fragments/`, `check/`, `test/`) under lock while respecting active pins and symlinks.
- [ ] **Bound `outputs/` and `wasm-fragments/` under automatic GC** so sustained builds of large packages cannot exhaust disk or starve output caching at the `256 MiB` ceiling.
- [ ] **Expose configurable `StorageBudget`** (env var and/or CLI flag) for CI runners and monorepo hosts.
- [ ] **Reconcile the 8 failing `faber --test integration` tests on `main`**:
  - Update the 2 pre-L1 assertions in `ir_cache_exact_hit_test` (and keep a separate `no_outputs` tamper test).
  - Restore `frontend-skip` library facts on the `package_module_digests` path (4 tests) or confirm intended fallback.
  - Investigate why `faber test` skipped publication in the 2 `ir_cache_run_and_test` cases (warnings + local library).
- [ ] **Re-run the N4 gate on a matched release binary** (and note `emit --target lir` with `--features lir`) and confirm `0` false hits, `0` leftover bytes after `faber cache clean`, and green integration tests.
- [x] **Default-on landed**; `--no-ir-cache` remains the opt-out.
- [ ] **Keep Track O (BFAB v1) excluded** from default-on until `#645` and H6 re-entry pass.

---

## 8. Reproducible Commands

```sh
# 1. Build matched debug compiler and in-tree Wasm emitter plugin (outside repo)
cargo build --locked -p faber
TMP_PLUGIN="$(mktemp -d)"
./target/debug/faber build -t clif -o "$TMP_PLUGIN" emitters/wasm

# 2. Run G5 combined invalidation verifier
python3 -B emitters/wasm/tests/verify_combined_invalidation_g5.py \
  --faber ./target/debug/faber \
  --plugin "$TMP_PLUGIN/faber-emit-wasm" \
  --json-out "$TMP_PLUGIN/g5-report.json"

# 3. Run N4 multi-command readiness gate
python3 -B emitters/wasm/tests/verify_default_on_gate_n4.py \
  --faber ./target/debug/faber \
  --plugin "$TMP_PLUGIN/faber-emit-wasm" \
  --kir-fixture ./corpus/product/kernel-scale-add \
  --gc-iterations 20 \
  --json-out "$TMP_PLUGIN/n4-report.json"

# 4. Run targeted Rust test suites
cargo test --locked -p faber --test integration -- ir_cache signed_input ir_export clif_ir_cache
cargo test --locked -p radix-program --lib ir_cache

# 5. Clean up temporary plugin/report directory (never use rm)
trash "$TMP_PLUGIN"
```
