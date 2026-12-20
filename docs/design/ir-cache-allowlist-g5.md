# IR Cache G5: Combined Invalidation Verification & Published Allowlist

- **Tracking**: #349 (Epic G, root #297)
- **Tested revision**: `ccf5f551` (`feat(ir-cache): track imported template, field-walk, and default body deps (#346) (#551)`)
- **Status**: Published combined verification report and allowlist (`ALLOWLIST_SCHEMA_VERSION = 1`)
- **Default behavior**: **Unchanged.** The v1 local IR cache remains strictly **opt-in** via `FABER_IR_CACHE=1`. Untracked dependencies, deleted providers, invalid intermediate revisions, mode changes, and un-wired G1–G4 constructs continue to take the conservative cold path.
- **False hits observed**: **`0`** across all live CLI and library differential sequences.

---

## 1. Executive Summary

Following the four dependency extensions in Epic G — linked compile-time reads (`G1`, #345), imported templates/field-walks/defaults (`G2`, #346), caller-driven device demand (`G3`, #347), and structured diagnostic replay for warning-bearing hits (`G4`, #348) — G5 (`#349`) verifies composed multi-step mutations inside a **single preserved package target** and publishes the authoritative allowlist and cold-path exclusion contract in `crates/radix-program/src/ir_cache/combined_invalidation.rs`.

Two layers are distinguished explicitly so documentation never overclaims live CLI behavior:

1. **Live CLI and Library (`AllowlistLayer::LiveCliAndLibrary`, 4 classes)**: Already enforced end-to-end by `FABER_IR_CACHE=1` in `crates/faber/src/commands/ir_cache_driver.rs` (`D5` exact hit, `F1` transport reuse, `F2` non-device declaration-only frontend skip, `F6` lazy body reload).
2. **Library-Verified Pending CLI Driver Wiring (`AllowlistLayer::LibraryVerifiedPendingDriverWiring`, 6 classes)**: Verified fail-closed in `radix-program` against forced-clean builds (`G1`–`G4` + `G5` combined evaluator), while the live `FABER_IR_CACHE=1` CLI driver remains **conservatively cold** for those constructs until driver wiring PRs land.

---

## 2. Published Allowlist (Admitted Classes)

Defined in code by `ir_cache_allowlist()` (`crates/radix-program/src/ir_cache/combined_invalidation.rs`, schema version `1`):

| Class | Issue | Layer | Mandatory Preconditions | Fail-Closed Fallback |
| --- | :---: | --- | --- | --- |
| `exact_hit_wasm_package` | #332 | Live CLI & library | `FABER_IR_CACHE=1`; Wasm package `build`/`emit`; reduced HIR-only plugin; matching schema; warning-free; zero drift | Full cold analysis and atomic publish (fail-open on I/O faults) |
| `transport_reuse_unchanged_modules` | #338 | Live CLI & library | Verified cached HIR blob matching own-unit wire digest and retained provider closure digest | Re-encode and publish only affected module documents |
| `frontend_skip_non_device_decl_only` | #339 | Live CLI & library | Warning-free; non-device; zero comptime/generic/default; unchanged external inputs, policy, semantic digests, import contracts, and route facts | Analyze affected module(s) from source with exact diagnostic parity |
| `lazy_reload_mixed_build` | #344 | Live CLI & library | Verified cached provider blob matching schema, policy, and summary digest; zero partial-arena leaks on error | Discard reload context and fall back to clean source analysis |
| `comptime_linked_read_closure` | #345 | Library-verified (pending driver wiring) | Complete pre-eval transitive body/const/`insere` read manifest with verified digest and authored-vs-shadow flag | `ComptimeReuseVerdict::ClosureInvalidation` forces cold path |
| `comptime_folded_republication_skip` | #345 | Library-verified (pending driver wiring) | Both baseline and republished manifests complete with proven-equal folded const exports and semantic interface digest | `DownstreamFoldVerdict::MustInvalidate` invalidates downstream consumers |
| `template_generic_and_field_walk` | #346 | Library-verified (pending driver wiring) | Complete `TemplateDepRecord` with concrete type/size/policy args, own body digest, transitive helper digests, and policy digest | `TemplateReuseVerdict::ConservativeMiss` or `Invalidated` |
| `struct_and_param_defaults` | #346 | Library-verified (pending driver wiring) | Complete default expression digest and transitive helper closure; ordinary non-defaulted callers stay unaffected | `TemplateReuseVerdict::ConservativeMiss` or `Invalidated` |
| `device_demand_dual_called_helpers` | #347 | Library-verified (pending driver wiring) | Complete `DeviceDemandSnapshot`; matching device/numerical policy profile; resolved entry graph; zero qualification refusals | `DeviceDemandReuseVerdict::FullFallback` triggers fresh qualification |
| `diagnostic_replay_warning_bearing` | #348 | Library-verified (pending driver wiring) | Complete suppressed facts; exact source SHA-256 and 1-based line/col coordinates; matching edition/lint/deprecation/scope policy; known arg keys; fresh `LocalePack` render | `DiagnosticReplayEligibility::Miss` forces cold analysis |

---

## 3. Published Cold-Path Exclusions (Conservative Misses)

Defined in code by `ir_cache_cold_path_exclusions()` (`crates/radix-program/src/ir_cache/combined_invalidation.rs`). Every construct below continues to take the cold path:

| Exclusion | Issue | Why Incremental Reuse Is Unsafe | Observed Behavior |
| --- | :---: | --- | --- |
| `untracked_or_dynamic_comptime_read` | #345 | Missing provider node, unresolved binding, or unreadable embedded input makes read closure incomplete | `ComptimeReuseVerdict::ClosureInvalidation` → cold analysis |
| `unproven_folded_export_or_digest` | #345 | Folded export value or republished semantic interface digest cannot be proven equal to baseline | `DownstreamFoldVerdict::MustInvalidate` → re-analyze downstream consumers |
| `unavailable_or_indirect_template_body` | #346 | Missing generic call witness, unavailable template body, or indirect reference prevents sound body digesting | `TemplateReuseVerdict::ConservativeMiss` → cold analysis |
| `entryless_or_unresolved_device_demand` | #347 | Unknown external callers, cycles, missing provider summaries, or unresolved demand edges break reverse-dependency completeness | `DeviceDemandReuseVerdict::FullFallback` → full fresh qualification |
| `device_policy_or_qualification_refusal` | #347 | Changes to `safe`, `deterministic`, `device_mode`, `target`, authored-form flags, or qualification refusals alter clone legality | `DeviceDemandReuseVerdict::FullFallback` → full fresh qualification |
| `incomplete_diagnostic_facts_or_shift` | #348 | Incomplete suppressed facts, byte/line/col shifts, edition/deprecation/scope changes, or unknown arg keys risk stale diagnostics | `DiagnosticReplayEligibility::Miss` → cold analysis |
| `failed_provider_or_untracked_dependency` | #348 | Failed providers or untracked dependencies can suppress or duplicate downstream diagnostics | `CombinedDecision::ConservativeMiss` → cold analysis |
| `syntax_or_type_error_intermediate` | #349 | Invalid intermediate revisions must not publish partial generations or poison subsequent repaired builds | `ConservativeMiss`; clean diagnostic parity; store retains last valid generation |
| `deleted_or_renamed_provider` | #349 | Missing provider breaks module graph, import contracts, and reverse demand edges | `ConservativeMiss`; exact missing-import diagnostic parity |
| `changed_command_or_target_mode` | #349 | Switching between `build`/`emit`/`check`/`test`, target, `--deny-warnings`, locale, or bypass flags changes observable outputs or policy | `ConservativeMiss` or bypass; policy/route mismatch prevents false hits |
| `full_carriage_or_schema_mismatch` | #365 | Old plugins with `package_omit_local_providers=false` or mismatched HIR schema versions violate v1 wire contract | Refused before cache reuse (schema mismatch exits before plugin launch) |
| `signed_input_trailer` | #365 | Documents carrying terminal `+++ signature` trailers must preserve signed bytes verbatim | `SignedInputPolicy::Refuse`; live CLI exits with zero cache store created |
| `non_wasm_or_standalone_route` | #365 | Core v1 CLI driver only enables Wasm whole-package `build`/`emit` without stdin, `--library`, or `--cache` | `is_v1_route_candidate` returns `false`; no cache store created |
| `bfab_experimental` | #355 | BFAB v1 decision is `REVISE`; compact single-line HIR text remains the production format | Frontend skip disabled when `FABER_EXPERIMENTAL_BFAB=1` |

---

## 4. Combined Evaluator Precedence (`evaluate_combined_eligibility`)

`evaluate_combined_eligibility(&CombinedInputs<'_>)` composes all G1–G4 verdicts plus structural mutation gates with strict fail-closed conjunction:

1. **Conservative miss (`CombinedDecision::ConservativeMiss`)** — highest precedence. Returned if any of: `untracked_dependency`, `provider_deleted`, `intermediate_error_active`, `mode_changed`, `ComptimeReuseVerdict::ClosureInvalidation`, `TemplateReuseVerdict::ConservativeMiss`, `DeviceDemandReuseVerdict::FullFallback`, `DiagnosticReplayEligibility::Miss`, or `warning_bearing == true` with `diagnostic_replay == None`.
2. **Tracked invalidation (`CombinedDecision::Invalidate`)** — returned when zero conservative misses occurred, and any of: `ComptimeReuseVerdict::MustReevaluate`, `DownstreamFoldVerdict::MustInvalidate`, or `TemplateReuseVerdict::Invalidated`.
3. **Admitted reuse (`CombinedDecision::Reuse`)** — returned only when every supplied verdict proves reuse and zero conservative gates fired.

---

## 5. Live CLI 20-Step Differential Matrix (`target/faber/ir/v1` Preserved)

Executed at revision `ccf5f551` using `emitters/wasm/tests/verify_combined_invalidation_g5.py` against an independent forced-clean reference copy of the 8-module `m8-x2-b16` diamond fixture at **every step** (isolated `HOME`, zero `~/.faber/` mutation).

- **Result**: **`20/20 PASS`**, **`false_hits = 0`**, total runtime `22 s`.
- Column legend: `A` = `modules_analyzed`, `S` = `modules_skipped_frontend`, `L` = `modules_reloaded_lazy`, `E` = `hir_snapshots_encoded`, `D` = `hir_document_decodes`, `R` = `transport_modules_reused`, `H` = `exact_hits`, `pub` = `generations_published`, `bw` = `blobs_written`, `bd` = `blobs_deduped`.

| Step | Category | Exit (cand/ref) | `A / S / L` | `E / D / R` | `H / pub` | `bw / bd` | `.wasm` SHA-12 | Miss / Conservative Reason |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- | --- |
| `01_cold_populate` | core | `0/0` | `8 / 0 / 0` | `8 / 0 / 0` | `0 / 1` | `9 / 0` | `df5ca9d7adf0` | `no cached generation` |
| `02_warm_noop` | core | `0/0` | **`0 / 0 / 0`** | **`0 / 0 / 0`** | **`1 / 0`** | `0 / 0` | `df5ca9d7adf0` | — (exact hit) |
| `03_leaf_body_edit` | F2 | `0/0` | **`1 / 7 / 0`** | `1 / 0 / 7` | `0 / 1` | `2 / 7` | `c5a9ef3792a2` | `input inventory mismatch (2 change(s))` |
| `04_mid_helper_edit` | F6 | `0/0` | **`1 / 6 / 1`** | `1 / 1 / 7` | `0 / 1` | `2 / 7` | `c5a9ef3792a2` | `input inventory mismatch (2 change(s))` |
| `05_root_edit` | F6 | `0/0` | **`1 / 0 / 7`** | `1 / 7 / 7` | `0 / 1` | `2 / 7` | `c5a9ef3792a2` | `input inventory mismatch (1 change(s))` |
| `06_edit_and_revert` | revert | `0/0` | `3 / 0 / 5` | `3 / 5 / 5` | `0 / 1` | **`0 / 9`** | `df5ca9d7adf0` | `input inventory mismatch (5 change(s))` (baseline restored) |
| `07_g1_comptime_probe` | G1 conservative | `0/0` | `8 / 0 / 0` | `8 / 0 / 0` | `0 / 1` | `9 / 0` | `df5ca9d7adf0` | `input inventory mismatch (2 change(s))` (full cold analysis) |
| `08_g2_generic_default_probe` | G2 conservative | `0/0` | `8 / 0 / 0` | `8 / 0 / 0` | `0 / 1` | `9 / 0` | `df5ca9d7adf0` | `input inventory mismatch (2 change(s))` (full cold analysis) |
| `09_g4_warning_bearing_probe` | G4 conservative | `0/0` | `8 / 0 / 0` | `8 / 0 / 0` | `0 / 0` | `0 / 0` | `df5ca9d7adf0` | `input inventory mismatch (2 change(s))` (publication refused) |
| `10a_mode_build_deny_warnings` | mode | `64/64` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0` | `0 / 0` | — | identical flag usage exit |
| `10b_mode_check_deny_warnings` | mode | `65/65` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0` | `0 / 0` | — | identical warning-promoted error exit |
| `11_mode_emit_wasm` | mode | `0/0` | `8 / 0 / 0` | `8 / 0 / 0` | `0 / 1` | **`1 / 8`** | `df5ca9d7adf0` | `route mismatch: cached (wasm, build), requested (wasm, emit)` |
| `12_mode_bypass` | mode | `0/0` | `8 / 0 / 0` | `8 / 0 / 0` | `0 / 0` | `0 / 0` | `df5ca9d7adf0` | `bypassed` |
| `13_mode_check` | mode | `0/0` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0` | `0 / 0` | — | `check` ignores IR cache |
| `14_invalid_syntax_intermediate` | invalid | `65/65` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0` | `0 / 0` | — | `route mismatch: cached (wasm, emit), requested (wasm, build)` |
| `15_invalid_type_intermediate` | invalid | `65/65` | `1 / 0 / 0` | `0 / 0 / 0` | `0 / 0` | `0 / 0` | — | `route mismatch: cached (wasm, emit), requested (wasm, build)` |
| `16_provider_deleted` | delete | `65/65` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0` | `0 / 0` | — | `route mismatch: cached (wasm, emit), requested (wasm, build)` |
| `17_repair_after_errors` | repair | `0/0` | `8 / 0 / 0` | `8 / 0 / 0` | `0 / 1` | **`0 / 9`** | `df5ca9d7adf0` | `route mismatch: cached (wasm, emit), requested (wasm, build)` (baseline restored) |
| `18_post_repair_warm_noop` | recovery | `0/0` | **`0 / 0 / 0`** | **`0 / 0 / 0`** | **`1 / 0`** | `0 / 0` | `df5ca9d7adf0` | — (exact hit recovered) |
| `19_mode_clif` | mode | `0/0` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0` | `0 / 0` | — | `clif` ignores IR cache |

Key live observations:
- `06_edit_and_revert` and `17_repair_after_errors` both deduplicated **9/9** blobs (`bw=0, bd=9`) and reproduced the exact baseline `.wasm` SHA-12 `df5ca9d7adf0`.
- `07_g1_comptime_probe` and `08_g2_generic_default_probe` both fell back to full cold analysis (`A=8, S=0, L=0`) with zero false hits, confirming the live CLI stays conservative until G1/G2 driver wiring lands.
- `09_g4_warning_bearing_probe` refused publication (`pub=0, bw=0`) with byte-exact clean `.wasm` parity.
- `11_mode_emit_wasm` missed due to route isolation (`(wasm, build)` vs `(wasm, emit)`) while deduplicating all 8 module blobs (`bw=1, bd=8`).
- Steps `14`–`16` (syntax error, type error, deleted provider) matched clean failure exit codes (`65/65`) and normalized diagnostics identically without publishing any partial generation, and step `18` recovered directly to a warm exact hit (`H=1`).

---

## 6. Library-Layer Differential Verification (`radix-program`)

`crates/radix-program/src/ir_cache/combined_invalidation_test.rs` executes composed multi-step mutation sequences through the real `radix-program` compiler APIs (`analyze_package_capturing_comptime_reads`, `analyze_package_forced_source`, `capture_template_deps_from_analyzed_program`, `qualify_program_with_report`, `capture_device_demand_snapshot`, `evaluate_comptime_reuse_from_manifests`, `decide_downstream_after_republish`, `evaluate_package_template_reuse`, `plan_device_demand_invalidation`, `evaluate_warning_bearing_hit_eligibility`, `replay_diagnostics_for_hit`, and `evaluate_combined_eligibility`):

| Test Case | Scope Covered | False Hits |
| --- | --- | :---: |
| `allowlist_and_cold_path_exclusions_are_complete_and_unique` | Schema v1, 10 unique allowlist entries (4 live CLI + 6 library-verified), 14 unique exclusions | `0` |
| `combined_evaluator_is_strictly_fail_closed_across_all_precedence_rules` | Precedence (`ConservativeMiss` > `Invalidate` > `Reuse`), warning-bearing without replay refusal | `0` |
| `combined_g1_g2_g3_g4_preserved_target_sequence_has_zero_false_hits` | Single preserved target composing G1+G2+G3+G4, `en`↔`la` locale switch, `--deny-warnings`, helper edits, ordinary caller unaffected, device demand add, `safe` policy flip, syntax error, type error, provider deletion, and full revert/repair (`11` tracked steps: `5` reuses, `1` invalidation, `5` conservative misses) | `0` |
| `g2_template_field_walk_and_defaults_compose_with_revert_delete_and_repair` | Transitive private helper edit inside generic template + ordinary caller isolation + provider deletion + revert | `0` |
| `g4_diagnostic_replay_catches_coordinate_shift_and_incomplete_suppressed_facts` | Incomplete suppressed facts and blank-line coordinate shift both force fail-closed `ConservativeMiss` | `0` |

Observed test results at revision `ccf5f551`:
- `cargo test --locked -p radix-program --lib combined_invalidation`: **`5 passed; 0 failed`** (`6.36s`)
- `cargo test --locked -p radix-program --lib ir_cache`: **`243 passed; 0 failed`** (`36.44s`, covering all G1–G5 suites)

---

## 7. Reproducible Commands

```sh
# 1. Run G5 combined evaluator & differential test suite
cargo test --locked -p radix-program --lib combined_invalidation

# 2. Check radix-program ir_cache suite and crate targets
cargo test --locked -p radix-program --lib ir_cache
cargo check --locked -p radix-program --all-targets

# 3. Build matched Wasm emitter plugin outside the repo and run the 20-step CLI matrix
TMP_PLUGIN="$(mktemp -d)"
./target/release/faber build -t clif -o "$TMP_PLUGIN" emitters/wasm
python3 -B emitters/wasm/tests/verify_combined_invalidation_g5.py \
  --faber ./target/release/faber \
  --plugin "$TMP_PLUGIN/faber-emit-wasm" \
  --json-out "$TMP_PLUGIN/g5-report.json"

# 4. Formatting & hygiene gates
rustfmt --edition 2024 --check \
  crates/radix-program/src/ir_cache/combined_invalidation.rs \
  crates/radix-program/src/ir_cache/combined_invalidation_test.rs \
  crates/radix-program/src/ir_cache/mod.rs
./scripta/check-unwired-tests
```

---

## 8. Caveats & Follow-Up Notes

1. **Driver wiring boundary**: G1–G4 are verified fail-closed at the `radix-program` library level and composed by `evaluate_combined_eligibility`, while `crates/faber/src/commands/ir_cache_driver.rs` intentionally keeps them on the conservative cold path until dedicated driver-wiring changes pass full CLI differential verification.
2. **Route isolation across `build` and `emit`**: In the 20-step sequence, step `11_mode_emit_wasm` updated `head.json` to `(wasm, emit)`, causing steps `14`–`17` (`build`) to miss with `route mismatch` before step `17` restored `(wasm, build)` and step `18` recovered a warm exact hit. Both behaviors confirm zero cross-route false hits.
3. **`build -t wasm --package --deny-warnings` exit `64`**: Matches clean CLI behavior identically (flag usage refusal before cache interaction); `check --deny-warnings` exits `65` identically when promoting warnings to errors.
4. **Opt-in remains unchanged**: Do not flip `FABER_IR_CACHE` on by default without separate operator approval and post-wiring differential verification.
