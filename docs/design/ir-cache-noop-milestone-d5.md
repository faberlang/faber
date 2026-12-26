# IR Cache D5: No-Op Milestone Verification & Fault Matrix

- **Tracking**: #332 (Epic D, root #297)
- **Status**: Verified empirical milestone report
- **Verdict**: **GO** — an eligible warm no-op build in a new process (`FABER_IR_CACHE=1`) achieves **zero module analyses**, **zero HIR encodes**, **zero HIR decodes**, and **zero cache-blob writes/rewrites** while still staging an isolated transport view, invoking the Wasm emitter plugin, matching clean-build `.wasm` bytes (SHA-256), exit status, diagnostics, and Node runtime routes, and producing **0 false hits** across the full fault, invalidation, policy, concurrency, and mutation oracle matrices.

---

## 1. Objective & Scope

Milestone D5 proves the first user-visible persistent IR cache win (opt-in via `FABER_IR_CACHE=1`, bypassed via `FABER_IR_CACHE_BYPASS=1`) using the matched in-tree compiler and pure-Faber Wasm emitter plugin (`emitters/wasm`).

Measured workloads:
1. **Reduced synthetic diamond fixtures** (`emitters/wasm/tests/bench_package_hir_scale.py` / `bench_package_cache_matrix.py`):
   - `m8-x2-b16` (`2:2:16`, 8 modules, natively warning-free)
   - `m8` (`2:2:535`, 8 modules), `m12` (`4:4:535`, 12 modules), `m36` (`16:4:535`, 36 modules), `m80` (`38:5:535`, 80 modules) — run with ephemeral `[check] complexity-budget = 1000` in the temp fixture copy so they are warning-free and eligible for v1 caching.
   - Unmodified `m8` (`2:2:535`) without the budget override is tested separately in the fault matrix as a **warning-bearing negative check** (`warning[W0046]` → refused publication, empty store).
2. **Real multi-module package**: `corpus/product/const-list-membership-across-modules` (3 modules, natively warning-free, verified against its `+++ text stdout` oracle).
3. **Clean-vs-reuse oracle replays** (`emitters/wasm/tests/oracle_clean_vs_reuse.py` + `provider_mutation_matrix.py`):
   - `diamond-m8-2:2:16` (6 cumulative mutation steps)
   - `equal_basenames` (4 cumulative mutation steps proving no basename collapse)

Write accounting explicitly separates three distinct destinations:
- **Cache-blob writes**: in-process `ir_cache.blobs_written` / `blobs_deduped` / `blobs_replaced_corrupt` / `generations_published` plus independent on-disk snapshots of `<pkg>/target/faber/ir/v1/blobs/` (`(ino, size, mtime_ns, sha256)`).
- **Temporary transport staging**: `transport.document_writes`, `transport.manifest_writes`, `transport.transport_bytes_written` (now recorded on both cold prepare in `emitter_package.rs` and warm pinned staging in `ir_cache_transport.rs`).
- **Final artifact writes**: `transport.persisted_writes` (the emitted `.wasm` file).

---

## 2. Environment & Reproduction Commands

| Field | Value |
| --- | --- |
| Base Git commit | `5625e49d0b8aef0bd501e5692779876d709ff0c6` (plus #332 counter & test additions) |
| Compiler binary | `target/release/faber` (`faber 1.40.0`, SHA-256 prefix `bc254feda01d`) |
| Wasm emitter plugin | In-tree `emitters/wasm` built to `<PLUGIN_DIR>/faber-emit-wasm` (SHA-256 prefix `2f8a410a1a53`) |
| Negotiated capabilities | `input_tiers: ["hir"]`, `hir` schema `168`, `package_omit_local_providers: true`, `package_compact_hir: true`, `supports_package: true`, `supports_build: true` |
| Host | `arm64`, Apple M5 Max, 18 cores, 128.0 GiB RAM, Darwin 27.2.0 |
| Runtimes | Python `3.13.18`, Node `v24.22.1` |

```sh
# 1. Build matched release compiler and in-tree Wasm emitter plugin (outside repo)
cargo build --release --locked -p faber
./target/release/faber build -t clif -o <PLUGIN_DIR> emitters/wasm

# 2. Unit and integration tests
python3 -B -m unittest -v emitters/wasm/tests/test_verify_noop_milestone_d5.py
cargo test --locked -p faber --test integration ir_cache_exact_hit
cargo test --locked -p faber --bin faber-bare phase_counts_test

# 3. Full paired benchmark + oracle replays (quiet host, 3 repeats per target)
python3 -B emitters/wasm/tests/verify_noop_milestone_d5.py \
  --faber ./target/release/faber \
  --plugin <PLUGIN_DIR>/faber-emit-wasm \
  --profiles 2:2:16,m8,m12,m36,m80 \
  --package corpus/product/const-list-membership-across-modules \
  --complexity-budget 1000 \
  --repeats 3 \
  --timeout-s 240 \
  --json-out <REPORT_JSON>

# 4. Full 14-case fault / invalidation / policy / concurrency matrix
python3 -B emitters/wasm/tests/verify_noop_milestone_d5.py \
  --faber ./target/release/faber \
  --plugin <PLUGIN_DIR>/faber-emit-wasm \
  --profiles 2:2:16 \
  --repeats 1 \
  --skip-oracle \
  --json-out <FAULTS_JSON>
```

Every invocation runs with an isolated temporary `HOME` containing `<HOME>/.faber/emitters/faber-emit-wasm` so `~/.faber/` is never read or modified.

---

## 3. Paired Timing, RSS & Swap Results (3 Repeats Each)

All runs exited `0`, passed Node runtime verification (`host.mjs` and `browser.mjs` stdout, `@ answer` routes, and missing-route outcome for diamonds; `+++ text stdout` for `const-list-membership-across-modules`), and recorded **`+0.0 MiB` swap delta**.

| Target (modules) | Mode | Median (s) | Raw Repeats (s) | Peak PGID RSS (GiB) | Parent / Child RSS (GiB) | Swap Δ (MiB) | Warm Speedup (vs Clean / vs Cold) |
| --- | --- | ---: | --- | ---: | --- | ---: | --- |
| `const-list-membership-across-modules` (3) | `clean` | 0.158 | `[0.158, 0.162, 0.128]` | 0.068 | `0.068 / 0.000` | +0.0 | — |
| | `cold` | 0.224 | `[0.211, 0.224, 0.239]` | 0.072 | `0.072 / 0.000` | +0.0 | — |
| | `warm` | **0.048** | `[0.048, 0.045, 0.058]` | **0.008** | **`0.008 / 0.000`** | +0.0 | **3.30× / 4.67×** |
| | `bypass` | 0.134 | `[0.122, 0.161, 0.134]` | 0.066 | `0.066 / 0.000` | +0.0 | — |
| `m8-x2-b16` (8) | `clean` | 0.210 | `[0.280, 0.210, 0.205]` | 0.101 | `0.091 / 0.004` | +0.0 | — |
| | `cold` | 0.318 | `[0.302, 0.318, 0.326]` | 0.092 | `0.092 / 0.000` | +0.0 | — |
| | `warm` | **0.060** | `[0.059, 0.060, 0.061]` | **0.008** | **`0.008 / 0.000`** | +0.0 | **3.52× / 5.33×** |
| | `bypass` | 0.204 | `[0.211, 0.197, 0.204]` | 0.103 | `0.091 / 0.012` | +0.0 | — |
| `m8` (8, `2:2:535`*) | `clean` | 0.726 | `[0.726, 0.691, 0.873]` | 0.341 | `0.162 / 0.181` | +0.0 | — |
| | `cold` | 0.931 | `[0.809, 0.931, 1.092]` | 0.360 | `0.163 / 0.197` | +0.0 | — |
| | `warm` | **0.313** | `[0.313, 0.307, 0.336]` | **0.202** | **`0.027 / 0.176`** | +0.0 | **2.32× / 2.97×** |
| | `bypass` | 0.781 | `[0.680, 0.831, 0.781]` | 0.340 | `0.162 / 0.176` | +0.0 | — |
| `m12` (12, `4:4:535`*) | `clean` | 1.099 | `[1.099, 1.094, 1.132]` | 0.601 | `0.217 / 0.308` | +0.0 | — |
| | `cold` | 1.287 | `[1.287, 1.285, 1.287]` | 0.521 | `0.214 / 0.307` | +0.0 | — |
| | `warm` | **0.448** | `[0.464, 0.440, 0.448]` | **0.310** | **`0.031 / 0.279`** | +0.0 | **2.45× / 2.87×** |
| | `bypass` | 1.104 | `[1.080, 1.104, 1.129]` | 0.491 | `0.214 / 0.277` | +0.0 | — |
| `m36` (36, `16:4:535`*) | `clean` | 3.241 | `[4.264, 3.236, 3.241]` | 1.664 | `0.534 / 1.112` | +0.0 | — |
| | `cold` | 3.782 | `[8.280, 3.649, 3.782]` | 1.618 | `0.533 / 1.085` | +0.0 | — |
| | `warm` | **1.574** | `[1.983, 1.362, 1.574]` | **1.003** | **`0.050 / 0.953`** | +0.0 | **2.06× / 2.40×** |
| | `bypass` | 4.315 | `[6.184, 3.181, 4.315]` | 1.423 | `0.531 / 0.891` | +0.0 | — |
| `m80` (80, `38:5:535`*) | `clean` | 8.753 | `[8.676, 8.753, 10.044]` | 3.596 | `1.119 / 2.442` | +0.0 | — |
| | `cold` | 11.074 | `[8.214, 11.074, 11.314]` | 3.389 | `1.116 / 2.273` | +0.0 | — |
| | `warm` | **3.701** | `[5.452, 3.074, 3.701]` | **2.387** | **`0.085 / 2.301`** | +0.0 | **2.37× / 2.99×** |
| | `bypass` | 7.433 | `[10.826, 7.433, 7.192]` | 3.373 | `1.115 / 2.259` | +0.0 | — |

\* Ephemeral `[check] complexity-budget = 1000` added to the temp `faber.toml` copy so the 535-line bodies are warning-free (see §6).

**Key memory observation**: On `m80`, the compiler parent process RSS drops **13.2×** (`1.119 GiB` → `0.085 GiB`) because preflight analysis and HIR encoding are completely skipped. The remaining `2.301 GiB` peak and ~3.7 s wall time belong almost entirely to the `faber-emit-wasm` child parsing and emitting 59.16 MB of compact HIR text — confirming that downstream BFAB / emitter-side reuse (Epics G–H) is the right lever for the next order-of-magnitude step.

---

## 4. Phase Counts & Separated Write Accounting

Every warm no-op run satisfied **13/13** strict invariants (`evaluate_warm_noop_invariants`):

| Target | Mode | `preflight` (analyses / mods) | `prepare` (analyses / enc) | `ir_cache` (`hits / pub / blobW / dedup`) | Disk `blobs/` Δ (`+add / ~rew`) | Store Size (B) | Transport Staging (`docs / man / bytes`) | Final Output (`persisted_writes`) | Plugin Launches | Pins After |
| --- | --- | :---: | :---: | :---: | :---: | ---: | :---: | :---: | :---: | :---: |
| `const-list` (3) | `clean` | `1 / 3` | `0 / 3` | `0 / 0 / 0 / 0` | `0 / 0` | 0 | `3 / 1 / 264,950` | 1 | 1 | 0 |
| | `cold` | `1 / 3` | `0 / 3` | `0 / 1 / 4 / 0` | `4 / 0` | 278,795 | `3 / 1 / 264,950` | 1 | 1 | 0 |
| | `warm` | **`0 / 0`** | **`0 / 0`** | **`1 / 0 / 0 / 0`** | **`0 / 0`** | 278,795 | `3 / 1 / 264,950` | 1 | 1 | 0 |
| | `bypass` | `1 / 3` | `0 / 3` | `0 / 0 / 0 / 0` | `0 / 0` | 278,795 | `3 / 1 / 264,950` | 1 | 1 | 0 |
| `m8-x2-b16` (8) | `cold` | `1 / 8` | `0 / 8` | `0 / 1 / 9 / 0` | `9 / 0` | 603,894 | `8 / 1 / 561,240` | 1 | 1 | 0 |
| | `warm` | **`0 / 0`** | **`0 / 0`** | **`1 / 0 / 0 / 0`** | **`0 / 0`** | 603,894 | `8 / 1 / 561,240` | 1 | 1 | 0 |
| `m8` (8) | `cold` | `1 / 8` | `0 / 8` | `0 / 1 / 9 / 0` | `9 / 0` | 5,384,573 | `8 / 1 / 5,342,024` | 1 | 1 | 0 |
| | `warm` | **`0 / 0`** | **`0 / 0`** | **`1 / 0 / 0 / 0`** | **`0 / 0`** | 5,384,573 | `8 / 1 / 5,342,024` | 1 | 1 | 0 |
| `m12` (12) | `cold` | `1 / 12` | `0 / 12` | `0 / 1 / 13 / 0` | `13 / 0` | 8,342,082 | `12 / 1 / 8,273,665` | 1 | 1 | 0 |
| | `warm` | **`0 / 0`** | **`0 / 0`** | **`1 / 0 / 0 / 0`** | **`0 / 0`** | 8,342,082 | `12 / 1 / 8,273,665` | 1 | 1 | 0 |
| `m36` (36) | `cold` | `1 / 36` | `0 / 36` | `0 / 1 / 37 / 0` | `37 / 0` | 26,289,157 | `36 / 1 / 26,048,109` | 1 | 1 | 0 |
| | `warm` | **`0 / 0`** | **`0 / 0`** | **`1 / 0 / 0 / 0`** | **`0 / 0`** | 26,289,157 | `36 / 1 / 26,048,109` | 1 | 1 | 0 |
| `m80` (80) | `cold` | `1 / 80` | `0 / 80` | `0 / 1 / 81 / 0` | `81 / 0` | 59,745,706 | `80 / 1 / 59,155,682` | 1 | 1 | 0 |
| | `warm` | **`0 / 0`** | **`0 / 0`** | **`1 / 0 / 0 / 0`** | **`0 / 0`** | 59,745,706 | `80 / 1 / 59,155,682` | 1 | 1 | 0 |

Notice the store overhead is minimal (**~1.0% on `m80`**: 59,745,706 B store vs 59,155,682 B transport payload; `N` module blobs + 1 admission record blob).

### Byte-Exact `.wasm` SHA-256 Parity (identical across `clean`, `cold`, `warm`, `bypass`)

| Target | `.wasm` Bytes | SHA-256 |
| --- | ---: | --- |
| `const-list-membership-across-modules` | 9,357 | `a3e0bef595a03bc2606c64cbec6d6d4d20d24a57f3f20c66f875bbb9f92f49c2` |
| `m8-x2-b16` | 21,664 | `534f655a26fea30da300a18e54513f8edd22f23405eb637736447d3de1c51b09` |
| `m8` (`2:2:535`) | 354,886 | `0e4a6d41ca068cd14cf15e25ab640acba6357f59f2f17b849b7a6015ccc69c46` |
| `m12` (`4:4:535`) | 552,162 | `71cf9d3f76639b34adc4138ce6ec40e996d81153e26ee1f382f9b70c71f710f8` |
| `m36` (`16:4:535`) | 1,737,080 | `f3df9d80ba2d1dfd51c4c1c8da56bbc8bd0a83c56e203902110d70e12f0178a1` |
| `m80` (`38:5:535`) | 3,911,757 | `e0e7876c371d3072a2e0572eb0b8b7faa8cafdd97ce31c08f1e00f15bef19a58` |

---

## 5. Fault, Invalidation, Policy, Concurrency & Oracle Matrix

### 5.1 Fault & Invalidation Matrix (`m8-x2-b16` vs isolated clean oracle) — **14/14 PASS, 0 false hits**

| Case | False Hit | `exact_hits` | Exit | Result |
| --- | :---: | :---: | :---: | --- |
| `corruption_bitflip` | No | 0 | 0 | Safe miss, byte-exact clean parity, healed; subsequent run hits warm (`hits=1`, `blobs_written=0`). |
| `corruption_truncate` | No | 0 | 0 | Truncated blob rejected cleanly, healed with byte-exact clean parity. |
| `corruption_head` | No | 0 | 0 | Corrupt `head.json` ignored safely, healed with byte-exact clean parity. |
| `same_mtime_same_length_edit` | No | 0 | 0 | `return 13` → `return 14` with exact original `(atime_ns, mtime_ns)` and byte length invalidated warm cache, re-analyzed, matched clean oracle, and re-warmed. |
| `external_edit_same_mtime` | No | 0 | 0 | External `extlib/src/badge.fab` same-mtime edit invalidated cache, matched clean oracle and runtime checksum `101193`. |
| `policy_switch_compact_to_pretty` | No | 0 | 0 | Missed (`compact_encoding: cached true, requested false`), matched clean oracle. |
| `policy_switch_full_carriage` | No | 0 | 0 | Ineligible (`full provider carriage is not eligible for v1 reuse`), `generations_published=0`, matched clean oracle. |
| `capability_switch_rational` | No | 0 | 0 | Missed (`supports_rational: cached false, requested true`), matched clean oracle. |
| `schema_mismatch_refusal` | No | 0 | 70 | Refused before plugin launch (`plugin.launches=0`), matched clean oracle diagnostics. |
| `interrupted_publication_tmp` | No | 1 | 0 | Dangling truncated files in `tmp/` ignored on both cold populate and warm hit; zero blob rewrites. |
| `explicit_bypass_cold_and_warm` | No | 0 | 0 | Cold bypass did not create store; warm bypass reported `last_miss_reason="bypassed"`, `preflight.analyses=1`, `generations_published=0`. |
| `concurrent_cold_writers` | No | 1 | 0 | 4 parallel builds racing on an empty store all exited `0` with byte-exact `.wasm` parity, `pins=0`, and subsequent warm hit. |
| `active_pin_during_plugin` | No | 1 | 0 | Verified `pins/` held 1 active lease throughout plugin execution and 0 after exit; full `clean_store` race verified in `ir_cache_exact_hit_test::clean_during_active_reader_preserves_pinned_generation_until_exit`. |
| `warning_bearing_m8_b535_ineligible` | No | 0 | 0 | Unmodified `m8-x2-b535` emits `warning[W0046]`, refuses publication (`generations_published=0`, `blobs_added=0`), matches clean oracle. |

### 5.2 `provider_mutation_matrix` Oracle Replays (`clean` vs `FABER_IR_CACHE=1`) — **2/2 PASS, 0 false hits**

| Fixture | Step | Oracle Parity | `.wasm` SHA-256 |
| --- | --- | :---: | --- |
| `diamond-m8-2:2:16` | `initial_clean` | PASS | `534f655a26fea30da300a18e54513f8edd22f23405eb637736447d3de1c51b09` |
| | `noop` | PASS | `534f655a26fea30da300a18e54513f8edd22f23405eb637736447d3de1c51b09` |
| | `leaf_edit` | PASS | `e1b3ff435b16a4dc759eefd529674938a9f95fa9780092d66b5e55b3280f271f` |
| | `external_badge_edit` | PASS | `24eb69a7f5fe14701ab532d3dbdd47ea008104e6ed0286796d93e5a20f483365` |
| | `declaration_reorder` | PASS | `24eb69a7f5fe14701ab532d3dbdd47ea008104e6ed0286796d93e5a20f483365` |
| | `aliases` | PASS | `24eb69a7f5fe14701ab532d3dbdd47ea008104e6ed0286796d93e5a20f483365` |
| `equal_basenames` | `initial_clean` | PASS | `71f92fdcab91e62a273afcd9da16c89d585b5ac42219fb6880f6fbee9ab17eed` |
| | `equal_basenames_noop` | PASS | `71f92fdcab91e62a273afcd9da16c89d585b5ac42219fb6880f6fbee9ab17eed` |
| | `equal_basenames_edit_alpha` | PASS | `03fc4ea6983aefae13787d682fd711c10dcc7810b07cd3f62aed5ae8eb4a6f62` |
| | `equal_basenames_edit_beta` | PASS | `5f150b0715f14bd2302fddcf0e4d3788d818d37e35f06c0a7c18d249883f67d4` |

---

## 6. Findings & Follow-Up Notes

1. **Observability fixed in this PR**: Previously, `ir_cache_transport.rs::stage_pinned_transport_view` did not call `phase_counts::record_document_write` / `record_manifest_write`, so warm-hit transport staging reported `0`. It now records exact staged counts and bytes, while `ir_cache.{blobs_written,blobs_deduped,blobs_replaced_corrupt}` separately records cache-blob publication/dedup activity from `PublishPackageResult`.
2. **Unmodified `m8`–`m80` (`body_lines=535`) emit `warning[W0046]`**: Because v1 intentionally refuses to cache warning-bearing builds, those synthetic fixtures remain uncached unless their manifest declares `[check] complexity-budget = 1000` (which this harness applies only to ephemeral temp copies when `--complexity-budget` is passed).
3. **`HOME` sensitivity in cache keys**: Switching `HOME` between two builds caused `input inventory mismatch (3 change(s))` while still deduplicating all 8 identical module blobs (`blobs_deduped=8`, `blobs_written=1` for the new admission record). Keeping `HOME` stable across invocations produces an exact hit.
4. **Rust test additions (`crates/faber/tests/ir_cache_exact_hit_test.rs`)**: Added end-to-end tests for same-mtime same-length source edits, dangling `tmp/` files from interrupted publication, concurrent cold writers, and `clean_store` running during an active reader pin (all **13/13** passing).
5. **No blockers / 0 false hits**: Milestone D5 is complete and ready for downstream incremental reuse (Epic E) and compact/binary transport work (Epic H).
