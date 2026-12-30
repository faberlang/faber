# IR Cache J5: Final Scope, Compatibility, and Rollout Decisions

- **Tracking**: #366 (Epic J, #311; root epic #297)
- **Tested revision**: `72ca8a96` (`feat(ir-cache): verify combined G1-G4 invalidation and publish allowlist (#349) (#561)`)
- **Status**: Final reconciliation and decision record for Epic #297 (documentation only; no compiler, plugin, artifact, signing, or cache default behavior changed)
- **Default behavior**: **Unchanged.** The v1 local IR cache remains **strictly opt-in** via `FABER_IR_CACHE=1` (accepted truthy values: `1`, `true`, `yes`, `on`, trimmed ASCII case-insensitive). Do **not** enable `FABER_IR_CACHE` by default and do **not** auto-close #297.
- **BFAB gate**: **REVISE** (`H6`, #355, PR #500; [bfab-production-decision-h6.md](bfab-production-decision-h6.md)). Compact single-line package HIR text (`package_compact_hir`, #317) remains the production transport and cache format. `FABER_EXPERIMENTAL_BFAB=1` remains opt-in experimental on the Wasm package pilot, and **H7 (#356, persisted binary variants) is deferred / not required** unless BFAB later passes the H6 re-entry gates.
- **Schema note at `HEAD`**: Earlier reports (`B6`, `D5`, `G5`, `H6`, `J4`) measured against HIR/FHIR schema `168`. At `72ca8a96`, `crates/radix-hir-fhir/src/artifact.rs` and `emitters/wasm/src/{protocol,package}.fab` have advanced together to HIR/FHIR schema **`169`** (`e01b1806`, PR #553, adding `is_arena` to `HirFunction` flags). No cache-contract incompatibility is introduced by this bump; existing schema-`168` cache entries miss fail-closed by exact schema-version comparison.

---

## 1. Executive Decision Summary

This record reconciles the full Epic #297 architecture (all ten tracks A–J, #302–#311; all 54 issues #312–#366) with what actually shipped on `main` at `72ca8a96`. It is intentionally distinct from the earlier core opt-in gate ([ir-cache-core-support-matrix-j4.md](ir-cache-core-support-matrix-j4.md), `J4` #365), which evaluated only the cold + exact-hit + F1/F2/F6 Wasm package baseline.

| Area | Decision | Live Layer | Evidence |
| --- | :---: | --- | --- |
| Cold-build optimizations (`B2`–`B5`, #317–#320) | **SHIP (default-on)** | Live production compiler default (`all_combined`) | [ir-cache-cold-ablation-b6.md](ir-cache-cold-ablation-b6.md) (`-45.8%` to `-53.1%` cold wall time) |
| Wasm package exact hit (`D1`–`D5`, #328–#332) | **SHIP (opt-in)** | Live CLI (`FABER_IR_CACHE=1`) + library | [ir-cache-noop-milestone-d5.md](ir-cache-noop-milestone-d5.md), [ir-cache-core-support-matrix-j4.md](ir-cache-core-support-matrix-j4.md) |
| Wasm package incremental HIR (`F1`–`F6`, #338–#344) | **SHIP (opt-in)** | Live CLI (`FABER_IR_CACHE=1`) + library | [ir-cache-core-support-matrix-j4.md](ir-cache-core-support-matrix-j4.md), [ir-cache-allowlist-g5.md](ir-cache-allowlist-g5.md) |
| Body-dependency & warning replay (`G1`–`G4`, #345–#348) | **HOLD (library-only)** | Library-verified pending CLI driver wiring (`FABER_IR_CACHE=1` stays cold) | [ir-cache-allowlist-g5.md](ir-cache-allowlist-g5.md) (`0` false hits across 20 CLI + 11 library steps) |
| Combined invalidation & allowlist (`G5`, #349) | **SHIP (contract)** | Schema-v1 allowlist & exclusions + `evaluate_combined_eligibility` | [ir-cache-allowlist-g5.md](ir-cache-allowlist-g5.md) (PR #561) |
| BFAB v1 binary transport (`H1`–`H6`, #350–#355) | **REVISE (experimental)** | Opt-in pilot (`FABER_EXPERIMENTAL_BFAB=1`); frontend skip bypassed | [bfab-layout-study-h1.md](bfab-layout-study-h1.md), [bfab-v1-spec.md](bfab-v1-spec.md), [bfab-production-decision-h6.md](bfab-production-decision-h6.md) |
| Persisted binary variants (`H7`, #356) | **DEFER (not required)** | Closed by PR #500 pending BFAB re-entry | [bfab-production-decision-h6.md](bfab-production-decision-h6.md) §8 |
| Plain-host local MIR & mixed CLIF (`I1`–`I2`, #357–#358) | **HOLD (library-only)** | Library/API-verified (`compile_package_clif_with_arguments_and_host_mir_cache`); not wired to `FABER_IR_CACHE` CLI | §8 live receipt (`clif_mixed_mir`: `3/3 PASS`) |
| Standalone AIR (`I3`, #359) | **HOLD (library-only)** | Library-verified (`standalone_air.rs`); package AIR disabled | §8 live receipt (`radix-program ir_cache`: `254/254 PASS`) |
| Host LIR (`I4`, #360) | **HOLD (library-only)** | Library-verified (`host_lir.rs`); package LIR disabled | §8 live receipt (`radix-program ir_cache`: `254/254 PASS`) |
| Package-wide KIR (`I5`, #361) | **HOLD (library-only)** | Library-verified (`package_kir.rs`); hardware-free validation only | §8 live receipt (`radix-program ir_cache`: `254/254 PASS`) |
| Reversible projections & exports (`J1`–`J3`, #362–#364) | **HOLD (library-only)** | Library-verified (`projection.rs`, `dual_export.rs`, `standalone_export.rs`); no CLI verb wired. **Superseded (J2–J3):** [`faber ir export-dual`, `strip-dual`, and `export-standalone`](../../crates/faber/src/commands/ir_export.rs) are now available with the `hir-fhir` feature | §8 live receipt (`radix-program ir_cache`: `254/254 PASS`) |
| Default-on rollout (`FABER_IR_CACHE`) | **DO NOT ENABLE** | Remains opt-in; requires separate operator decision after driver wiring & operational GC/clean | This document (§6, §7) |
| Root epic `#297` | **KEEP OPEN** | Do not auto-close until follow-up CLI wiring, operational controls, and `#195`–`#200` transitions are dispositioned | This document (§6, §7) |

---

## 2. Precise Command × Tier Support & Disposition Matrix

Legend:
- **Shipped (live opt-in CLI)**: Wired end-to-end in `crates/faber/src/commands/ir_cache_driver.rs` / `emitter_plugin.rs` behind `FABER_IR_CACHE=1`.
- **Library-verified (pending CLI wiring)**: Implemented and verified with differential tests in `radix-program` (and `faber` library tests for `I2`), but **not** invoked by user-facing `FABER_IR_CACHE=1` CLI commands.
- **Experimental opt-in**: Available only behind `FABER_EXPERIMENTAL_BFAB=1`; excluded from production persistence and frontend skipping.
- **Cold-path / Unsupported**: Intentionally ignored, ineligible, or refused fail-closed with zero false hits and zero partial store corruption.
- **Deferred**: Explicitly not implemented until prerequisite gates pass.

| Command / Operation | Target / Route / Profile | `HIR` | `MIR` | `AIR` | `LIR` | `KIR` | `BFAB` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `build` (default, env unset) | `wasm` package (reduced HIR-only) | Cold-path / Unsupported (default off; B2–B5 cold optimizations active) | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported |
| `build` (`FABER_IR_CACHE=1`) | `wasm` package (reduced HIR-only, schema `169`) | **Shipped (live opt-in CLI)** — `D5` exact hit, `F1` transport reuse, `F2` decl-only skip, `F6` lazy reload; `G1`–`G4` stay conservatively cold | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | **Experimental opt-in** (`FABER_EXPERIMENTAL_BFAB=1`; frontend skip disabled; no persistent BFAB cache) |
| `emit` (`FABER_IR_CACHE=1`) | `wasm` package (reduced HIR-only, schema `169`) | **Shipped (live opt-in CLI)** — route-isolated from `build` (`(wasm, build)` vs `(wasm, emit)`); shares content-addressed blobs | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | **Experimental opt-in** (same Wasm pilot gate as `build`) |
| `build` / `emit` (`FABER_IR_CACHE=1` + `BYPASS=1`) | `wasm` package | Cold-path / Unsupported (`last_miss_reason="bypassed"`, zero reads/writes) | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported |
| `build` / `emit` | `wasm` standalone single-file | Cold-path / Unsupported (`is_v1_route_candidate == false`, no store) | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported (stays text even if env set) |
| `build` / `emit` | `wasm` package, legacy/old plugin (`package_omit_local_providers: false`) | Cold-path / Unsupported (`"full provider carriage is not eligible for v1 reuse"`, clean byte-exact output) | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported |
| `build` / `emit` | `wasm` package, schema mismatch (e.g., `168` vs `169`) | Cold-path / Unsupported (refused `E1933`, exit `70` before plugin launch) | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported |
| `build` / `emit` | `wasm` `--library`, `--cache`, or stdin | Cold-path / Unsupported (`is_v1_route_candidate == false`) | Cold-path / Unsupported | **Library-verified (pending CLI wiring)** for standalone `strict_module`/`library` only (`standalone_air.rs`); package AIR disabled | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported |
| `build` / `emit` | `clif` package (plain-host, non-generic) | Cold-path / Unsupported (CLI ignores `FABER_IR_CACHE`) | **Library-verified (pending CLI wiring)** (`host_mir.rs`, schema-4 relink via `compile_package_clif_with_arguments_and_host_mir_cache`) | Cold-path / Unsupported | **Library-verified (pending CLI wiring)** (`host_lir.rs`, `clif-host` profile; package LIR disabled) | **Library-verified (pending CLI wiring)** (`package_kir.rs`, 6 built-in profiles, hardware-free validation only) | Deferred (`H7` #356) |
| `build` / `emit` | Other / external emitter plugins (non-`wasm`) | Cold-path / Unsupported (unmodified plugins receive normal compact/pretty text) | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported |
| `check` | package or standalone | Cold-path / Unsupported (no IR cache hooks) | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported |
| `test` | package or standalone (`+++ faber test`) | Cold-path / Unsupported (no IR cache hooks) | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported |
| `run` | package or standalone | Cold-path / Unsupported (no IR cache hooks) | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported |
| `clean` / GC | `<pkg>/target/faber/ir/v1/` | **Library-verified (pending CLI wiring)** (`collect_garbage`, `clean_store` in `maintenance.rs`; no dedicated CLI subcommand wired) **Superseded (GC/clean):** [`faber cache clean` and `faber cache gc`](../../crates/faber/src/commands/cache.rs) are now available. `clean` uses the v1 `clean_store` family; `gc` collects the v2 store, while v1 `collect_garbage` runs automatically on publication when over budget. | Same store API | Same store API | Same store API | Same store API | Deferred (`H7` #356) |
| `--deny-warnings` | `build -t wasm --package` / `check` | Cold-path / Unsupported (`build` exit `64`, `check` exit `65` match clean CLI identically; warning replay `G4` is library-only) | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported |
| Projection `export` / `strip` (dual, `J1`–`J2`) | Out-of-place neutral eager `IncludeCarried` `.fab` | **Library-verified (pending CLI wiring)** (`projection.rs`, `dual_export.rs`; in-place rewriting always refused). **Superseded:** `faber ir export-dual` and `faber ir strip-dual` are available with the `hir-fhir` feature | Cold-path / Unsupported (explicitly rejected) | Cold-path / Unsupported (explicitly rejected) | Cold-path / Unsupported (explicitly rejected) | Cold-path / Unsupported (explicitly rejected) | Deferred (never signed under `+++ signature`) |
| Standalone `export` (`J3`) | Rehydrated package cache root `.fab` | **Library-verified (pending CLI wiring)** (`standalone_export.rs`; reduced-package rename refused). **Superseded:** `faber ir export-standalone` is available with the `hir-fhir` feature | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Cold-path / Unsupported | Deferred |
| Persisted binary variants (`H7`) | Content-addressed `.bfab` blobs in v1 store | N/A | Deferred | Deferred | Deferred | Deferred | **Deferred** (H6 #355 `REVISE`, closed by PR #500) |

> **Internal `iface` tier**: `ArtifactTier::Iface` exists solely inside the local store contract (`declaration_summary.rs`, `identity.rs`). It has no public `+++ sexp iface` `.fab` marker and is explicitly refused by `projection.rs`, `dual_export.rs`, and `standalone_export.rs`.

---

## 3. Complete 10-Track Reconciliation Ledger (Tracks A–J, All 54 Issues)

Epic #297 spans ten tracks (#302–#311) and 54 issues across `#312`–`#366` (`#342` is unrelated: `refactor(wasm): extract leaf emitter helpers into sibling modules`). Every entry below was cross-checked against `git log` at `72ca8a96`.

### Track A — Measurement and Clean-Build Comparisons (#302)

| Issue | PR | Commit | Title | Disposition / Layer |
| :---: | :---: | :---: | --- | --- |
| #312 | #386 | `59cda78a` | IR cache A1 — Extend the #233 benchmark matrix | Shipped (verification harness) |
| #313 | #373 | `c19b5894` | IR cache A2 — Count compiler work by phase | Shipped (`FABER_PHASE_COUNTS_PATH`, live CLI) |
| #314 | #370 | `20857bb8` | IR cache A3 — Build the clean-versus-reuse oracle | Shipped (verification harness) |
| #315 | #375 | `fa468584` | IR cache A4 — Add a provider mutation matrix | Shipped (verification harness) |

### Track B — Lower Cold Package Cost (#303)

| Issue | PR | Commit | Title | Disposition / Layer |
| :---: | :---: | :---: | --- | --- |
| #316 | #371 | `d327b41e` | IR cache B1 — Expose compact HIR printing for packages | Shipped (library, default-on) |
| #317 | #380 | `f3694f6e` | IR cache B2 — Select compact text on a compatible package path | Shipped (live CLI, default-on via `package_compact_hir`) |
| #318 | #391 | `a46bbd2e` | IR cache B3 — Release completed HIR documents during staging | Shipped (live CLI, default-on streaming staging) |
| #319 | #480 | `91ff4afe` | IR cache B4 — Reuse the preflight analysis when configurations match | Shipped (live CLI, default-on) |
| #320 | #384 | `351e3d4a` | IR cache B5 — Avoid text decoding for the rational check when safe | Shipped (live CLI, default-on) |
| #321 | #493 | `8f6fdf67` | IR cache B6 — Measure cold improvements separately and together | Shipped ([ir-cache-cold-ablation-b6.md](ir-cache-cold-ablation-b6.md), verdict **KEEP ALL**) |

### Track C — Local Artifact Store (#304)

| Issue | PR | Commit | Title | Disposition / Layer |
| :---: | :---: | :---: | --- | --- |
| #322 | #372 | `1e234879` | IR cache C1 — Define identities and the v1 store contract | Shipped (`identity.rs`, `digest.rs`, `manifest.rs`) |
| #323 | #377 | `cf4dbb1f` | IR cache C2 — Publish immutable blobs safely | Shipped (`blob_store.rs`) |
| #324 | #381 | `6e481d14` | IR cache C3 — Commit and read one generation at a time | Shipped (`generation_store.rs`) |
| #325 | #388 | `cbdeb77f` | IR cache C4 — Bound storage and implement clean and bypass | Shipped (bypass live via env; GC/clean library-only in `maintenance.rs`) |
| #326 | #376 | `e1d3ea7d` | IR cache C5 — Fingerprint resolved inputs and discovery | Shipped (`input_fingerprint.rs`) |
| #327 | #379 | `8cc45a90` | IR cache C6 — Fingerprint effective policy and non-source inputs | Shipped (`policy_fingerprint.rs`) |

### Track D — Exact-Input Wasm Package Reuse (#305)

| Issue | PR | Commit | Title | Disposition / Layer |
| :---: | :---: | :---: | --- | --- |
| #328 | #382 | `941e0eb5` | IR cache D1 — Define the eligible whole-package hit | Shipped (`exact_hit.rs`) |
| #329 | #389 | `1a05bb95` | IR cache D2 — Persist validated package documents and admission facts | Shipped (`package_record.rs`) |
| #330 | #390 | `caed064a` | IR cache D3 — Stage a private pinned transport view | Shipped (`crates/faber/src/commands/ir_cache_transport.rs`) |
| #331 | #485 | `5625e49d` | IR cache D4 — Serve exact hits before ordinary preflight | Shipped (live opt-in CLI `ir_cache_driver.rs`) |
| #332 | #491 | `e885873e` | IR cache D5 — Prove the no-op milestone | Shipped ([ir-cache-noop-milestone-d5.md](ir-cache-noop-milestone-d5.md), verdict **GO**) |

### Track E — Interface and Dependency Facts (#306)

| Issue | PR | Commit | Title | Disposition / Layer |
| :---: | :---: | :---: | --- | --- |
| #333 | #385 | `6b3a5233` | IR cache E1 — Define a reloadable declaration summary | Shipped (`declaration_summary.rs`) |
| #334 | #394 | `11e3ed2a` | IR cache E2 — Separate semantic digests from source locations | Shipped (`semantic_digest.rs`) |
| #335 | #387 | `f72bdb4e` | IR cache E3 — Capture the complete resolved import contract | Shipped (`import_contract.rs`) |
| #336 | #429 | `ae4cd031` | IR cache E4 — Model package-wide checks on summaries | Shipped (`package_checks.rs`) |
| #337 | #479 | `8fe16312` | IR cache E5 — Plan invalidation without using cached answers | Shipped (`invalidation_plan.rs`) |

### Track F — Mixed Fresh and Cached Modules (#307)

| Issue | PR | Commit | Title | Disposition / Layer |
| :---: | :---: | :---: | --- | --- |
| #338 | #499 | `35044911` | IR cache F1 — Reuse unchanged transport after fresh analysis | Shipped (live opt-in CLI, `transport_reuse.rs`) |
| #339 | #509 | `663286c8` | IR cache F2 — Skip frontend work for declaration-only dependencies | Shipped (live opt-in CLI, `frontend_skip.rs`) |
| #340 | #392 | `7b120694` | IR cache F3 — Define imported reference and relocation records | Shipped (`relocation.rs`) |
| #341 | #473 | `26a4b2b9` | IR cache F4 — Validate package HIR against external definitions | Shipped (`hir_validation.rs`) |
| #343 | #484 | `8f4fb2f2` | IR cache F5 — Reconstruct an analyzed unit with current providers | Shipped (`unit_reconstruct.rs`) |
| #344 | #527 | `67b312b1` | IR cache F6 — Integrate lazy reload and prove mixed builds | Shipped (live opt-in CLI, `lazy_reload.rs`) |

### Track G — Body Dependencies and Wider Eligibility (#308)

| Issue | PR | Commit | Title | Disposition / Layer |
| :---: | :---: | :---: | --- | --- |
| #345 | #550 | `3e8a36ac` | IR cache G1 — Track linked compile-time reads | Library-verified pending CLI wiring (`comptime_reads.rs`) |
| #346 | #551 | `ccf5f551` | IR cache G2 — Track imported templates and defaults | Library-verified pending CLI wiring (`template_deps.rs`) |
| #347 | #541 | `8048f4d2` | IR cache G3 — Track caller-driven device demand | Library-verified pending CLI wiring (`device_demand.rs`) |
| #348 | #538 | `c1a1395d` | IR cache G4 — Replay diagnostics and admit warning-bearing hits | Library-verified pending CLI wiring (`diagnostic_replay.rs`) |
| #349 | #561 | `72ca8a96` | IR cache G5 — Verify combined invalidation and publish the allowlist | Shipped contract + differential suite (`combined_invalidation.rs`; [ir-cache-allowlist-g5.md](ir-cache-allowlist-g5.md)) |

### Track H — BFAB Experiment (#309)

| Issue | PR | Commit | Title | Disposition / Layer |
| :---: | :---: | :---: | --- | --- |
| #350 | #393 | `2665957b` | IR cache H1 — Compare binary layouts with compact text | Shipped study ([bfab-layout-study-h1.md](bfab-layout-study-h1.md), **CONDITIONAL GO** on varint stream; **STOP** on fixed u32/u64 & shared tables) |
| #351 | #432 | `ad0be793` | IR cache H2 — Specify bounded BFAB v1 and golden vectors | Shipped experimental spec ([bfab-v1-spec.md](bfab-v1-spec.md) + `docs/design/bfab-v1-vectors/`) |
| #352 | #474 | `907043a9` | IR cache H3 — Implement a Rust reference codec | Shipped experimental codec (`handroll`) |
| #353 | #482 | `06e69ccb` | IR cache H4 — Implement the Faber reader over bounded bytes | Shipped experimental reader (`emitters/wasm/src/bfab.fab`) |
| #354 | #492 | `88cd410f` | IR cache H5 — Negotiate binary HIR for the Wasm pilot | Experimental opt-in (`FABER_EXPERIMENTAL_BFAB=1`; frontend skip disabled) |
| #355 | #500 | `ce4c6fff` | IR cache H6 — Decide whether BFAB earns a production route | Shipped decision study ([bfab-production-decision-h6.md](bfab-production-decision-h6.md), verdict **`REVISE`**) |
| #356 | #500 | — | IR cache H7 — Persist approved binary variants | **Deferred / not required** (closed by PR #500; gated on BFAB passing H6 re-entry) |

### Track I — Other IR Tiers (#310)

| Issue | PR | Commit | Title | Disposition / Layer |
| :---: | :---: | :---: | --- | --- |
| #357 | #543 | `eca96d9e` | IR cache I1 — Reuse plain host MIR for eligible local modules | Library-verified pending CLI wiring (`host_mir.rs`) |
| #358 | #560 | `4b763ba1` | IR cache I2 — Relink and verify mixed MIR for CLIF | Library-verified pending CLI wiring (`lower_package.rs`, `emit.rs`, `clif_build_test.rs`) |
| #359 | #481 | `cd71f9a9` | IR cache I3 — Cache standalone AIR under an explicit transform profile | Library-verified pending CLI wiring (`standalone_air.rs`) |
| #360 | #483 | `af635d69` | IR cache I4 — Cache host LIR under its current profile | Library-verified pending CLI wiring (`host_lir.rs`) |
| #361 | #552 | `3c6bf82b` | IR cache I5 — Cache package-wide KIR for one profile | Library-verified pending CLI wiring (`package_kir.rs`) |

### Track J — Source Projections and Rollout (#311)

| Issue | PR | Commit | Title | Disposition / Layer |
| :---: | :---: | :---: | --- | --- |
| #362 | #396 | `5f57b19b` | IR cache J1 — Define reversible projections with byte fixtures | Library-verified (`projection.rs`) |
| #363 | #488 | `0e7d9219` | IR cache J2 — Export and strip a dual document out of place | Library-verified pending CLI wiring (`dual_export.rs`) |
| #364 | #490 | `93b93616` | IR cache J3 — Export standalone artifacts with complete carriage | Library-verified pending CLI wiring (`standalone_export.rs`) |
| #365 | #542 | `1c413d2b` | IR cache J4 — Publish the core opt-in support matrix | Shipped ([ir-cache-core-support-matrix-j4.md](ir-cache-core-support-matrix-j4.md)) |
| #366 | *(this PR)* | *(pending)* | IR cache J5 — Record final scope and compatibility decisions | **This document** |

---

## 4. Key Architecture, Store Contract, and Compatibility Guarantees

### 4.1 v1 Store Layout (`STORE_RELATIVE_ROOT = "target/faber/ir/v1"`, `STORE_SCHEMA_VERSION = 1`)

The disposable local store sits beside (and never replaces) `target/faber-hir`:

- `blobs/<2-char-shard>/<sha256>.blob` — immutable content-addressed blobs published via `tmp/`, `sync_all`, descriptor readback verification, and atomic `hard_link` (or `rename` for corrupt-entry healing) ([blob_store.rs](../../crates/radix-program/src/ir_cache/blob_store.rs)).
- `generations/<generation_id>.json` — immutable `GenerationManifest` pinning sorted `(module, tier, profile)` entries and resolved package links ([manifest.rs](../../crates/radix-program/src/ir_cache/manifest.rs)).
- `head.json` — current `HeadPointer` swapped atomically under the short advisory lockfile `commit.lock` ([generation_store.rs](../../crates/radix-program/src/ir_cache/generation_store.rs)).
- `pins/<pin_id>.json` — active `ReaderPin` leases preserving generations and blobs throughout plugin execution and across `collect_garbage`/`clean_store` ([maintenance.rs](../../crates/radix-program/src/ir_cache/maintenance.rs)).
- `tmp/` — same-filesystem staging area; dangling temp files are ignored safely on reads and swept past `stale_tmp_age = 1h`.
- Default budget: `StorageBudget::default()` sets `max_bytes = 256 MiB`, checked fail-open before publish; `StoreFaultPolicy::FailOpen` ensures read-only stores, `ENOSPC`, or corrupt blobs never abort a valid build.

### 4.2 Per-Tier Keys and Schema Versions

Every tier key under `crates/radix-program/src/ir_cache/` binds versioned schemas (`schema_version = 1` for all cache key/record contracts) plus domain-separated SHA-256 digests:

| Tier | Module | Key / Profile Scope | Current Wire Schema | Fail-Closed Guardrails |
| --- | --- | --- | :---: | --- |
| **Core HIR (package)** | [exact_hit.rs](../../crates/radix-program/src/ir_cache/exact_hit.rs), [transport_reuse.rs](../../crates/radix-program/src/ir_cache/transport_reuse.rs) | `ExactPackageKey` (`PackageRouteKind`, negotiated capabilities, `EffectivePolicyFingerprint`, `PackageInputFingerprint`) + per-module `TransportReuseKey` (own-unit wire digest + retained provider closure digest) | HIR `169` *(reports B6/D5/G5/H6/J4 measured at `168`)* | Reduced carriage only; warning-free only; zero input/policy drift; schema mismatch exits `70` before plugin launch |
| **MIR (plain-host local)** | [host_mir.rs](../../crates/radix-program/src/ir_cache/host_mir.rs) | `HostMirCacheKey` (`profile_id = "plain-host"`, source + validated HIR digests, imported nominal layouts digest, direct import bindings, `omit_mir_edge_guard`, `infer_kernel_helpers`, `air_lanes_as_host`, `no_fuse`) | MIR `4` | Refuses generics, device/kernel units, eligible device helpers, tensor-edge-policy providers, CLI programs, param overrides, AIR backward bundles, and omitted sidecars |
| **AIR (standalone)** | [standalone_air.rs](../../crates/radix-program/src/ir_cache/standalone_air.rs) | `StandaloneAirTransformProfile` (`canonical-air-v2:`, profile schema `2`, `Canonical`/`StrictModule`/`Library` admission modes, `AirMathPolicy::AuthoredExact`, `AIR_TRANSFORM_SEQUENCE`, `tag_exact_values = true`, `record_to_tuple_projection = false`, `dense_type_id_remap = true`, dependency evidence map, producer identity; see [ir-cache-v2-release-gate-s2.md](ir-cache-v2-release-gate-s2.md)) | AIR `1` | Refuses `StandaloneAirRoute::Package` and legacy `AirMathPolicy::MaterializedExecutable` so consumer-projected graphs never alias canonical authored/transformed AIR *(historical `72ca8a96` state used `standalone-air-v1:` / `MaterializedExecutable` and refused `AuthoredExact`)* |
| **LIR (host)** | [host_lir.rs](../../crates/radix-program/src/ir_cache/host_lir.rs) | `HostLirCacheKey` (`host_profile = "clif-host"`, `HostLirAbiProfile`: `ptr_bytes`, endian, `stack_align`, `red_zone_bytes`, `simd_bytes`, `max_fast_returns`, `call_conv = "fast"`, `layout_version = 1`, sorted features) | LIR `1` | Refuses `package_transport = true`; validates blob digest and representation before exposing bytes |
| **KIR (package-wide)** | [package_kir.rs](../../crates/radix-program/src/ir_cache/package_kir.rs) | `PackageKirCacheKey` (`package-kir-v1:`, kernel roots, `DeviceDemandSnapshot`, qualified kernel graph, profile in `["metal", "metal4", "nvptx-sm80", "amdgcn-gfx942", "wgsl", "cranelift"]`, numerical/safety options, schema/producer) | KIR `1` | Refuses unsupported/empty profiles; records `HardwareFreeValidation` only (never claims GPU execution readiness) |
| **Internal `iface`** | [declaration_summary.rs](../../crates/radix-program/src/ir_cache/declaration_summary.rs), [semantic_digest.rs](../../crates/radix-program/src/ir_cache/semantic_digest.rs), [import_contract.rs](../../crates/radix-program/src/ir_cache/import_contract.rs) | `LogicalModuleId` (`(PackageInstanceId, normalized source_path)`) + location-free semantic interface digest + complete resolved import contract | Cache v1 | Internal store tier only; refused by all `.fab` projection/export routes |

### 4.3 Reversible Projections (`J1`–`J3`), Authored Files, and Signing (`document-signing-v1.md`)

- **Authored `.fab` files untouched**: Ordinary builds, warm hits, incremental builds, and fault recovery never rewrite authored source bytes (verified 100% by before/after SHA-256 checks in `J4` and `G5`).
- **Exact inverse requires `ReversalMetadata` (`J1`, [projection.rs](../../crates/radix-program/src/ir_cache/projection.rs))**: Tracks byte ranges, line-ending style (`LF`/`CRLF`/`Mixed`/`None`), trailing newline presence, and replaced sections. Three independent integrity surfaces are kept strictly distinct: `DualFreshnessStamp` (input-derived freshness), `IrOnlyPayloadDigest` (payload SHA-256), and `WholeDocumentSignature` (terminal repeatable `+++ signature` trailer per [document-signing-v1.md](document-signing-v1.md)).
- **Out-of-place dual export/strip (`J2`, [dual_export.rs](../../crates/radix-program/src/ir_cache/dual_export.rs))**: Supports neutral, eager, un-widened, `IncludeCarried` HIR only. Refuses in-place writes (including symlinks/hard links), widened/reduced inputs, `iface`, `air`, `mir`, `kir`, and `lir`. Uses `SignedInputPolicy::Refuse` by default; `AllowUnsignedOutOfPlaceCopy` emits an unsigned separate copy and **never** carries an old signature onto modified bytes.
- **Standalone complete-carriage export (`J3`, [standalone_export.rs](../../crates/radix-program/src/ir_cache/standalone_export.rs))**: Rehydrates the transitive provider DAG from an immutable `LoadedPackageRecord` via `F5` (`unit_reconstruct.rs`), scopes import bindings by consumer `source_path`, zeroes `analysis_stamp` for deterministic output, validates strict standalone completeness, writes atomically, and refuses to overwrite signed `.fab` destinations. Never mutates or bloats the reduced package store.
- **Live signed-input status**: The `radix-module` frontmatter scanner does not yet register `+++ signature` (see [ir-cache-core-support-matrix-j4.md](ir-cache-core-support-matrix-j4.md) §5.2). On live CLI builds, a package with a terminal `+++ signature` trailer exits `65` identically with or without `FABER_IR_CACHE=1`, preserves exact signed bytes/SHA-256, and creates zero store state.

### 4.4 Legacy and External Emitter Plugins

- **Unmodified external plugins remain intact**: Non-`wasm` plugins, `--library`, `--cache`, stdin, and standalone routes bypass the v1 cache completely and receive ordinary `.fab` text documents.
- **Old Wasm plugins (`package_omit_local_providers: false`)**: Fail closed cleanly with `last_miss_reason="full provider carriage is not eligible for v1 reuse"`, zero generations published, zero store bytes, and byte-exact `.wasm` parity.
- **Compact text remains canonical wire format**: Per `H6` (`#355`), `package_compact_hir` (#317) is the production encoding for both IPC and cache persistence. BFAB bytes are **never** wrapped in `+++ signature` trailers (`bfab-v1-spec.md` §1).

---

## 5. Measured Benefits, BFAB Decision, and Remaining Misses

### 5.1 Cold-Build Optimization Gains (`B6` #321, Quiet/Contended Ablation)

Source: [ir-cache-cold-ablation-b6.md](ir-cache-cold-ablation-b6.md) (5 interleaved repeats, matched release binaries, HIR schema `168`, reduced carriage):

- **Combined `B2+B3+B4+B5` (`all_combined`, current default)**: cuts median cold `faber build --target wasm` wall time by **−45.8% to −53.1%** across every target (`m8`: `1.227 → 0.638 s`, −48.0%; `m12`: `1.831 → 0.915 s`, −50.0%; `m36`: `5.587 → 2.783 s`, −50.2%; `m80`: `17.584 → 8.241 s`, −53.1%, min `6.394 s`; `const-list-membership-across-modules`: `0.196 → 0.106 s`, −45.8%).
- **Transport size (`B2` #317)**: `m80` drops **190.11 MB → 59.15 MB** (−68.9%, passing the `≤ 65 MB` target with `5.85 MB` margin).
- **Peak staging memory (`B3` #318)**: `m80` peak pending bytes drop **190.08 MB → 0.80 MB** (−99.6%); concurrent PGID RSS peaks at `3.57 GiB med / 3.63 GiB max` (vs `7.0 GiB` cap), `+0.0 MiB` swap delta.
- **Disjoint levers**: `B4` (#319) removes the duplicate preflight analysis (`prepare.analyses: 1 → 0`, −25.9% to −28.1% uncontended); `B5` (#320) eliminates `N/N` redundant `decode_sexp` HIR round-trips (`80 → 0` on `m80`, −1.1% to −7.0% uncontended).

### 5.2 Warm Exact-Hit and Incremental Reuse Gains (`D5` #332, `F6` #344, `J4` #365)

Sources: [ir-cache-noop-milestone-d5.md](ir-cache-noop-milestone-d5.md) (quiet host, 3 repeats, schema `168`) and [ir-cache-core-support-matrix-j4.md](ir-cache-core-support-matrix-j4.md) (3 repeats, schema `168`, `m8`/`m12`/`m36` with ephemeral `[check] complexity-budget = 1000`):

- **Warm no-op (`D5`)**: `0` analyses, `0` encodes, `0` decodes, `0` blob writes/rewrites. Quiet-host speedups: `const-list` `0.158 → 0.048 s` (**3.30× vs clean / 4.67× vs cold**), `m8-x2-b16` `0.210 → 0.060 s` (**3.52× / 5.33×**), `m8` `0.726 → 0.313 s` (**2.32× / 2.97×**), `m12` `1.099 → 0.448 s` (**2.45× / 2.87×**), `m36` `3.241 → 1.574 s` (**2.06× / 2.40×**), `m80` `8.753 → 3.701 s` (**2.37× / 2.99×**). Parent compiler RSS drops **13.2×** on `m80` (`1.119 → 0.085 GiB`) and **9.4×** on `m36` in `J4` (`548.3 → 58.2 MiB`).
- **Incremental `F1` / `F2` / `F6` on `m36` (`J4`)**:
  - `leaf_body_edit` (`F2`): `1/36` analyzed, `35/36` summary-skipped, `0` reloaded, `0` decodes, `1/36` encoded, `35/36` transport-reused; parent RSS `548.3 → 194.5 MiB` (**2.8× lower**).
  - `mid_helper_edit` (`F6`): `1/36` analyzed, `34/36` skipped, `1/36` lazily reloaded, `1/36` encoded, `35/36` transport-reused; parent RSS `548.3 → 200.5 MiB` (**2.7× lower**).
  - `root_edit` (`F6`): `1/36` analyzed, `0/36` skipped, `35/36` lazily reloaded, `1/36` encoded, `35/36` transport-reused; parent RSS `548.3 → 277.9 MiB` (**2.0× lower**).
  - `external_edit` (`F1`): full analysis (`36/36`), **partial transport reuse** (`E=18, R=18` on unaffected diamond half).
  - `interface_signature_edit`: fails closed early (`152.5 MiB`, exit `65`) with clean diagnostic parity.
- **Fault / mutation parity**: `14/14` fault cases + `2/2` mutation matrices in `D5`, `17/17` probes + `9/9` `#298`/`#299` closure/wide-int checks in `J4`, and `20/20` differential steps + `11` composed G1–G4 steps in `G5` — **`0` false hits**.
- **Where remaining time lives**: Warm/incremental builds still stage transport and spawn `faber-emit-wasm` over compact text HIR (`m80` child peak `2.301 GiB` / `~3.7 s` in `D5`). Compiler-side parent work is already largely eliminated.

### 5.3 BFAB v1 Gate Outcome (`H6` #355, PR #500) — `REVISE` / `H7` Deferred

Source: [bfab-production-decision-h6.md](bfab-production-decision-h6.md) (200 timed runs, 5 interleaved E2E + 5 breakdown repeats, schema `168`):

| Metric (`m80-x5-b535`) | Compact Text (#317) | BFAB v1 (#354) | Ratio / Verdict |
| --- | ---: | ---: | --- |
| Total transport bytes | `59.15 MB` | **`16.81 MB`** | **`0.284×`** (−71.6%, beats H1 estimate) |
| Rust writer wall time | `3.781 s` | `3.998 s` | `1.057×` (near parity; parent RSS `1,142.2` vs `1,139.5 MiB`) |
| Faber plugin reader wall time | **`2.526 s`** | `7.483 s` | **`2.962×`** slower |
| End-to-end cold wall time | **`6.774 s`** | `11.399 s` | **`1.683×`** slower (`m36`: `2.085×`) |
| Concurrent PGID peak RSS | **`3,675.8 MiB`** | `9,889.3 MiB` | **`2.690×`** worse (`+6.2 GiB`; child `2,531.8 → 8,752.8 MiB`) |
| Parity / Swap Δ | PASS / `+0.0 MiB` | PASS / `+0.0 MiB` | 100% parity |

Root causes identified by the `m8` sub-phase probe:
1. Full-DOM boxed allocation storm in `emitters/wasm/src/package.fab` (`decode_bfab_hir_tree`: `+375.6 ms` / `70%` of BFAB read time, `+678.9 MiB` / `93%` of peak RSS, `4.43×` compact parse RSS).
2. Pure-Faber SHA-256 + RFC 3629 UTF-8 scan (`+107.7 ms`) plus double-pass `validate_section` (`+47.2 ms`), exceeding the entire compact text parse (`163.3 > 160.8 ms`) before building a single AST node.
3. CLIF `list<b8>` expansion (`16 B/element`: `1.53 MB` binary inflates to `~24 MB` list / `+42.5 MiB` RSS vs `+18.5 MiB` for `5.34 MB` text).

**H7 (#356) gate rule**: Do **not** build persisted BFAB cache storage until BFAB v1 eliminates those bottlenecks and passes a re-run of `emitters/wasm/tests/bench_bfab_vs_compact_h6.py` with `all_parity_ok`, E2E wall time `≤ 0.95×` compact on `m36` and `m80`, **and** concurrent peak RSS `≤ 1.00×` compact.

### 5.4 Remaining Misses and Unwired Optimization Opportunities

- **Warning-bearing builds**: Any warning (e.g., `W0046` complexity budget on unmodified `b535` synthetic diamonds) refuses cache publication on the live CLI until `G4` (#348) driver wiring lands.
- **Constructs in `G1`–`G3`**: Comptime linked reads, generics/templates/defaults, and device demand currently fall back to full cold analysis on the live CLI (`G5` steps `07`–`08`).
- **Route isolation**: Switching between `build` and `emit` misses on `route mismatch` while deduplicating unchanged module blobs (`8/8` deduped in `G5` step `11`).
- **`HOME` sensitivity**: Changing `HOME` invalidates the resolved input inventory key (conservative miss; module blobs deduplicate cleanly).
- **Non-HIR tiers (`I1`–`I5`)**: Plain-host MIR, mixed CLIF MIR, standalone AIR, host LIR, and package-wide KIR caches are verified at the library/API boundary (zero live CLI speedup yet).
- **Emitter parse/emit cost**: Warm no-op does not skip invoking `faber-emit-wasm` because emitter outputs are not cached independently of compact text transport.

---

## 6. Unshipped Goals, Unresolved Findings, and Follow-Up Work Items

### 6.1 Unshipped Goals & Follow-Ups (Outside #297 Closure)

1. **CLI driver wiring for `G1`–`G4` (#345–#348)**: Promote the 6 `LibraryVerifiedPendingDriverWiring` classes in [combined_invalidation.rs](../../crates/radix-program/src/ir_cache/combined_invalidation.rs) into `ir_cache_driver.rs` only after live CLI differential matrices prove `0` false hits.
2. **CLI wiring for `I1`–`I5` (#357–#361)**: Wire `HostMirCache` / `compile_package_clif_with_arguments_and_host_mir_cache`, `standalone_air`, `host_lir`, and `package_kir` to opt-in CLI flags or `FABER_IR_CACHE=1` with route-specific benchmarks and oracle parity.
3. **CLI commands for `J2`–`J3` (#363–#364) and GC/clean (`C4` #325)**: Expose operator-facing commands for `export_dual_document_to_path`, `strip_dual_document_to_path`, `export_standalone_hir_to_path`, `collect_garbage`, and `clean_store` (currently operators remove `<pkg>/target/faber/ir/v1/` manually when no build is active). **Superseded (J2–J3):** [`faber ir export-dual`, `strip-dual`, and `export-standalone`](../../crates/faber/src/commands/ir_export.rs) are now available with the `hir-fhir` feature. **Superseded (GC/clean):** [`faber cache clean` and `faber cache gc`](../../crates/faber/src/commands/cache.rs) are now available. `clean` uses the v1 `clean_store` family; `gc` collects the v2 store, while v1 `collect_garbage` runs automatically on publication when over budget.
4. **BFAB reader remediation (`H6` re-entry, #355 → #356)**: Eliminate boxed `BfabAtom` decoding, double-pass validation, pure-Faber SHA-256 cost, and `list<b8>` inflation; re-run `H6` before considering `H7`.
5. **Default-on decision**: Revisit flipping `FABER_IR_CACHE` on by default only after operator review, automatic/bounded GC policy, and resolution of the limits below.

### 6.2 Unresolved Correctness Findings / Conservative Cold-Path Limits

- **Live `+++ signature` scanner registration**: Documented in [ir-cache-core-support-matrix-j4.md](ir-cache-core-support-matrix-j4.md) §5.2. The library projection layer enforces `SignedInputPolicy::Refuse` and preserves signed files, while `radix-module`'s live frontmatter scanner rejects `+++ signature` (exit `65`, bytes preserved, no store created).
- **`build -t wasm --package --deny-warnings` exit `64`**: Matches existing clean CLI flag usage refusal (before cache interaction); `check --deny-warnings` exits `65`.
- **No automatic background GC**: Publication enforces the `256 MiB` fail-open budget ceiling, but abandoned entries remain until `collect_garbage` is called or the store is deleted.
- **`interface_signature_edit` counter nuance**: In `J4`, `try_analyze_with_frontend_skip` returns diagnostics directly (`Err(...)`, exit `65`) before absorbing `preflight.modules_analyzed` counters; normalized diagnostics match clean builds verbatim.
- **No known false hits**: Across every empirical matrix (`B6`, `D5`, `G5`, `H6`, `J4`, and live tests at `72ca8a96`), **`0` false hits** were observed. All known gaps fail closed to the conservative cold path.

---

## 7. Transitions Tied to Canonical IR Work (`#195`–`#200`)

Per [canonical-ir-and-backend-ownership.md](canonical-ir-and-backend-ownership.md) and the live `crates/radix-program/src/ir_cache/` implementations, Epic #297 intentionally kept profile-specific keys where canonical IR migrations remain open (#195–#200). All six issues remain **OPEN**; below is the exact transition contract for each:

| Issue | Scope | Current v1 IR Cache State (at `72ca8a96`) | Transition / Unblocking Rule |
| :---: | --- | --- | --- |
| **#195** | LIR schema-1 reference, legacy envelope refusal, ABI/linker boundary, and plugin schema negotiation | `host_lir.rs` (`I4`, #360) keys host LIR explicitly on `host_profile = "clif-host"`, full `HostLirAbiProfile`, and `package_transport = false`. Matches the current `clif-host` stamp noted in [lir-wire-v1.md](lir-wire-v1.md) and [canonical-ir-and-backend-ownership.md](canonical-ir-and-backend-ownership.md). | Keep profile-specific `clif-host` keying until #195 reconciles the freshness stamp and ABI/linker boundary (the envelope and encoder are now target-free schema 1 and refuse legacy `(target ...)` with `CodecError::LegacyTargetField`). Re-key only with a schema/cache version bump. |
| **#196** | Canonical HIR without emitter preferences | Core HIR cache (`exact_hit.rs`, `policy_fingerprint.rs`) binds `host_float_widen` and `init_mode` inside `TierPolicy::Hir`. Dual export (`dual_export.rs`, `J2` #363) explicitly **refuses** widened (`host_float_widen = true`), non-eager, or reduced-carriage HIR. | Once #196 removes emitter preferences from canonical HIR, drop `host_float_widen` from the canonical derivation slot (keeping backward-incompatible cache schema separation for legacy entries). |
| **#197** | Canonical MIR integer range-edge contract and unified package/kernel preparation | `host_mir.rs` (`I1`/`I2`, #357–#358) binds `profile_id = "plain-host"`, `omit_mir_edge_guard` (`range_guard_i64_edges`), `infer_kernel_helpers`, `air_lanes_as_host`, `no_fuse`, and MIR schema `4`. Ineligible kernel/generic units stay cold. | Once #197 retires consumer-selectable guard omission and unifies package/kernel preparation, remove `omit_mir_edge_guard` branching and migrate `HostMirCacheKey` to the canonical MIR contract. |
| **#198** | Canonical AIR mathematical admission/materialization and transformed-graph caching | At `72ca8a96`, `standalone_air.rs` (`I3`, #359) cached only `StandaloneAirRoute::Standalone` + `AirMathPolicy::MaterializedExecutable`. **Superseded on `main`:** `standalone_air.rs` now uses `canonical-air-v2:` (profile schema `2`, [ir-cache-v2-release-gate-s2.md](ir-cache-v2-release-gate-s2.md)) to cache `StandaloneAirRoute::Standalone` (`Canonical`/`StrictModule`/`Library` admission modes) with `AirMathPolicy::AuthoredExact` and `AIR_TRANSFORM_SEQUENCE`, while refusing `StandaloneAirRoute::Package` and legacy `AirMathPolicy::MaterializedExecutable`. | Keep canonical authored/transformed AIR and consumer-projected graphs strictly disjoint in derivation keys and preserve proof-graph identity. |
| **#199** | Logical KIR boundary, hardware-free validation, v1 quarantine, and consumer-side physical planning | `package_kir.rs` (`I5`, #361) explicitly cites `#199` in code comments: keys remain profile-specific across `SUPPORTED_KIR_PROFILES` (`metal`, `metal4`, `nvptx-sm80`, `amdgcn-gfx942`, `wgsl`, `cranelift`) and record `HardwareFreeValidation` only (never GPU execution). | Keep per-profile KIR keys and v1 hardware-free validation semantics active until #199 separates logical KIR from consumer-side physical planning and quarantines legacy profile-bearing v1 documents. |
| **#200** | Shared five-tier canonical freshness inputs, cross-host byte comparison, and default cutover | `STORE_SCHEMA_VERSION = 1` shares `PackageInputFingerprint`, `EffectivePolicyFingerprint`, and `GenerationManifest` primitives, while per-tier keys (`HIR`/`MIR`/`AIR`/`LIR`/`KIR`) retain explicit tier-local profiles and producer identities. `FABER_IR_CACHE` remains opt-in. | Cross-host byte identity across all five tiers and any default cutover belong to #200 after #195–#199 settle canonical tier representations. |

---

## 8. Reproducible Verification Receipts (at `HEAD` = `72ca8a96`)

All commands below were executed on `72ca8a96` (schema HIR `169`) in a clean checkout with `--locked`:

### 8.1 Commands Executed in This Session

| Command | Observed Result | Duration |
| --- | --- | ---: |
| `cargo test --locked -p radix-program --lib ir_cache` | `test result: ok. 254 passed; 0 failed; 0 ignored; 0 measured; 692 filtered out` | `27.39s` *(test run; 3m31s incl. compile)* |
| `cargo test --locked -p faber --lib package::clif_build::tests::clif_mixed_mir` | `test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 730 filtered out` | `9.67s` *(test run; 2m29s incl. compile)* |

What those two commands cover on the final merged tree:
- `radix-program --lib ir_cache` exercises all shipped `ir_cache::*` modules together (`blob_store`, `generation_store`, `maintenance`, `input_fingerprint`, `policy_fingerprint`, `exact_hit`, `package_record`, `declaration_summary`, `semantic_digest`, `import_contract`, `package_checks`, `invalidation_plan`, `transport_reuse`, `frontend_skip`, `relocation`, `hir_validation`, `unit_reconstruct`, `lazy_reload`, `comptime_reads`, `template_deps`, `device_demand`, `diagnostic_replay`, `combined_invalidation`, `host_mir`, `standalone_air`, `host_lir`, `package_kir`, `projection`, `dual_export`, `standalone_export`) plus the `mir::mir_section_cache_tests` local plain-host MIR suite.
- `faber --lib package::clif_build::tests::clif_mixed_mir` exercises end-to-end mixed cached+fresh MIR relinking and native CLIF execution parity (colliding IDs & closures, reordered declarations, corrupt blob & dangling callee safe recovery).

### 8.2 Prior Milestone Verification Reports Linked from This Decision

- [ir-cache-cold-ablation-b6.md](ir-cache-cold-ablation-b6.md) (`B6`, #321, PR #493, rev `91ff4afe`, schema `168`)
- [ir-cache-noop-milestone-d5.md](ir-cache-noop-milestone-d5.md) (`D5`, #332, PR #491, rev `5625e49d`, schema `168`)
- [ir-cache-allowlist-g5.md](ir-cache-allowlist-g5.md) (`G5`, #349, PR #561, rev `ccf5f551`, schema `168`)
- [bfab-layout-study-h1.md](bfab-layout-study-h1.md) (`H1`, #350, PR #393, rev `59cda78a`, schema `168`)
- [bfab-v1-spec.md](bfab-v1-spec.md) (`H2`, #351, PR #432; vectors in [bfab-v1-vectors/manifest.json](bfab-v1-vectors/manifest.json))
- [bfab-production-decision-h6.md](bfab-production-decision-h6.md) (`H6`, #355, PR #500, rev `8f6fdf67`, schema `168`)
- [ir-cache-core-support-matrix-j4.md](ir-cache-core-support-matrix-j4.md) (`J4`, #365, PR #542, rev `67b312b1`, schema `168`)
- [canonical-ir-and-backend-ownership.md](canonical-ir-and-backend-ownership.md) (canonical IR direction, `#195`–`#200` context)
- [document-signing-v1.md](document-signing-v1.md) (normative `+++ signature` trailer specification)
- [lir-wire-v1.md](lir-wire-v1.md) (LIR wire schema 1 & `clif-host` boundary reference)

*(Note: Full release Wasm CLI sweeps from `B6`, `D5`, `H6`, `J4`, and `G5` were not re-run for this documentation-only reconciliation; their exact commands and outputs remain preserved in each linked report.)*
