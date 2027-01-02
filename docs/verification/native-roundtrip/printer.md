# Native Frontend B11 · HIR Printer & Document Reconstruction Inventory (`#5269`)

Phase B inventory for epic `#23` (`#4989`), mapping all Rust HIR-to-Faber printing,
checked re-emission, and document-reconstruction responsibilities to Phase F leaves
`#5038–#5045`.

| Field | Value |
| --- | --- |
| Issue | `faberlang/faber#5269` (Phase B · B11, under `#4989` / `#23`) |
| Recorded `origin/main` SHA | `3a46992891900a471f843ea20212d8cf8df988e2` |
| Phase A (`A6` / `#5192`) baseline SHA | `b1b97ed8c5d1377fdfcd2a953d422cb807ca735f` (`2,344` `corpus/reference` cases: `1,460` emitted, `884` expected rejects, `8` with `+++ faber test`, `4` test-only; `2,089` `en`, `255` `la`) |
| Tracked files inventoried | **`131` / `131`** (`71` in `crates/radix-hir-faber`, `60` in `crates/radix-format`) |
| Production `.rs` files | `21` (`radix-hir-faber`) + `6` (`radix-format`) = `27` |
| Test `.rs` files | `48` (`radix-hir-faber`) + `52` (`radix-format`: `14` `src/*_test.rs`, `1` `src/reemit_tests/mod.rs`, `29` `src/reemit_tests/*_test.rs`, `8` `tests/*.rs`) = `100` |
| Crate metadata/config files | `2` (`radix-hir-faber`) + `2` (`radix-format`) = `4` (`Cargo.toml`, `hygiene.toml` each) |
| Post-A commits in owned crates | `1` (`e8c7e0513` · `#5217`) |

> **Scope & judge isolation:** This is a read-only planning and omission inventory.
> The external pinned A6 judge (`crates/faber-corpus/src/native_roundtrip/normalize.rs`
> calling `faber_cli_core::commands::format::canonicalize_document_for_batch` →
> `radix-format` → `radix-hir-faber`) stays completely isolated from the future native
> candidate (`#5045`). Supplemental `corpus/behavior` and post-A `corpus/reference`
> cases are reported separately from the immutable `2,344`-case A6 denominator.

---

## 1. End-to-End Call Chain & Retirement Boundaries

```text
CLI / Tools / Harness
├── faber format [--preserve|--canonical|--compact|--common] [--width N] [--normalize-kernel-heads]
│     └── crates/faber-cli-core/src/commands/format.rs::format_single_doc_with_style
│           ├── format_sections.rs::{recover_section_layout, canonicalize_sections, check_signed_document_unchanged}
│           ├── radix::module::driver::reemit_faber  (re-export of radix_format::reemit_faber)
│           └── radix_hir_faber::wrap_faber_source + wrap_preserves_program (optional --width N)
├── faber convert (--to <locale>)
│     └── crates/faber-cli-core/src/commands/convert.rs -> commands/format.rs::convert_single_doc_with_pack
│           ├── radix_format::reemit_faber
│           ├── radix_format::reemit_faber_test_section
│           └── commands/format.rs::converted_source_for_write_with_sections_and_diagnostics
├── Tier-2 migration normalizers
│     └── crates/radix-services/src/migrate/tier2.rs::reemit_section / reemit_test_section
│           └── radix_format::reemit_faber_with_extra_contract
├── A6 / Phase B roundtrip harness & corpus checks
│     ├── crates/faber-corpus/src/native_roundtrip/reference.rs -> reemit_faber_staged_with_mode
│     ├── crates/faber-corpus/src/native_roundtrip/normalize.rs -> canonicalize_document_for_batch + reconstruct_document_for_batch
│     ├── crates/faber-corpus/src/external.rs::roundtrip_case_verdict -> reemit_faber
│     └── crates/faber-corpus/src/mesh/in_process_check.rs::check_roundtrip_source -> reemit_faber
└── Direct / test / tooling consumers
      ├── crates/radix-module/src/codegen/mod.rs (Target::HirFaber) -> codegen/faber/mod.rs::generate_from_analyzed
      ├── crates/radix-format/src/compile.rs::emit_from_analyzed (called by radix-program / radix-program-mir tests)
      ├── crates/radix/src/lib.rs (`pub use radix_format as faber_format`)
      ├── crates/radix-hygiene/tests/trap_text_english.rs (scans crates/radix-hir-faber/src)
      └── tools/charon-import/tests/scale_clif_test.fab (inspects radix_hir_faber::module::FaberCodegen::generate)
```

### Non-MVP Callers & Formats Blocking Retirement

Neither `crates/radix-hir-faber` nor `crates/radix-format` can be retired until every
shared caller and non-MVP mode below either switches to the native printer or is moved
to an explicit post-MVP owner:

| Caller / Format | Repo-Relative Entry | Why It Blocks Retirement |
| --- | --- | --- |
| `faber format` CLI (all 4 `FormatStyle` modes, `--width`, `HeaderOnly`, layout recovery, signed-doc guard) | `crates/faber-cli-core/src/commands/format.rs::cmd_format`, `format_single_doc_with_style` | Production CLI; MVP `#5038–#5045` targets `Canonical` / `width = None` raw bodies, not `Preserve`/`Compact`/`Common`, `--width`, `FormatDoc::HeaderOnly`, or `recover_section_layout`. |
| `faber convert` CLI (locale conversion + collision attribution) | `crates/faber-cli-core/src/commands/convert.rs`, `format.rs::convert_single_doc_with_pack` | Cross-locale emission (`en` ↔ `la` and pack-defined locales), frontmatter locale rewriting, and counterfactual collision probing (`collision.rs`). |
| Tier-2 structural migrations (`MIGRATION_NORMALIZE_KERNEL_HEADS`) | `crates/radix-services/src/migrate/tier2.rs::apply_tier2_normalizers` | Calls `radix_format::reemit_faber_with_extra_contract` with `session.config.normalize` and splices both program and `+++ faber test` sections. |
| `Target::HirFaber` module codegen dispatch | `crates/radix-module/src/codegen/mod.rs` → `crates/radix-module/src/codegen/faber/mod.rs::generate_from_analyzed` | Only target adapter allowed to read `HirPresentation` (enforced by `crates/radix-module/tests/backend_presentation_guard.rs`). |
| Direct trivia-free Latin emission | `crates/radix-format/src/compile.rs::emit_from_analyzed` | Used by `crates/radix-program/src/analyze_carried_package_multi_test.rs`, `crates/radix-program-mir/src/program_mir_tests/analyze_carried_package_test.rs`, and `hir_invalidation_matrix_test.rs`. |
| Public crate re-export | `crates/radix/src/lib.rs` (`pub use radix_format as faber_format`) | Exposes `FaberReemitResult`, `emit_from_analyzed`, `reemit_faber`, and `reemit_faber_test_section`. |
| Pinned A6 judge & corpus checks | `crates/faber-corpus/src/native_roundtrip/{reference,normalize}.rs`, `crates/faber-corpus/src/external.rs::roundtrip_case_verdict`, `crates/faber-corpus/src/mesh/in_process_check.rs::check_roundtrip_source` | Must remain pinned to Rust during Phase B/F comparison; `reference.rs` also depends on `ReemitGeneratorMode` probes. |
| Tooling / hygiene checks | `tools/charon-import/tests/scale_clif_test.fab`, `crates/radix-hygiene/tests/trap_text_english.rs` | Reference `crates/radix-hir-faber` directly for scale inspection and trap-text policy scans. |
| Non-Faber document sections & metadata | `crates/faber-cli-core/src/commands/format_sections.rs`, `format.rs::{reconstruct_document_for_batch,canonicalize_document_for_batch}` | Handles TOML frontmatter, `latex explain`, expected streams, `lean`, unknown sections, IR-only documents, and `E1978` signed-document protection. |

### `FormatStyle` Preservation Modes

All four mutually exclusive policies from `crates/radix-codegen-shared/src/format_style.rs`
are consumed across `radix-hir-faber` and `radix-format`:

| Mode | Where Enforced | Key Behavioral Differences |
| --- | --- | --- |
| `Preserve` (default in CLI `format_single_doc`) | `module.rs`, `decl.rs`, `stmt.rs`, `annotation.rs`, `types.rs`, `ops.rs`, `expr/{mod,calls,constructors,control,reduction}.rs`, `literal.rs`, `compile.rs::{check_structure,preserve_inline_comments}` | Keeps authored syntax distinctions (braced vs `∴`/`ergo` bodies when block end present, braced annotations, template sugar, strict inline-comment slot matching, `check_structure` parse inventory gate). |
| `Canonical` (pinned by A6 judge) | Same files + `compile.rs::preserve_inline_comments` (promotes inline comments to line comments via `promote_inline_comments`) | Explicit whitespace-irrelevant Faber; expands sugar (e.g. keeps empty `{}` on `@ cli` entries, avoids `Compact` shorthands, skips `check_structure` because surface counts intentionally change). |
| `Compact` | `decl.rs`, `stmt.rs`, `pattern.rs`, `expr/control.rs`, `types.rs` (`fused sugar`), `literal.rs` | Maximum shorthand sugar (`therefore`/`then` compact blocks, fused type spellings, glyph preferences). |
| `Common` | `stmt.rs::common_if_may_inline` (uses `format_width`), `annotation.rs`, `expr/control.rs`, `expr/calls.rs`, `decl.rs`, `pattern.rs` | Idiomatic middle ground; respects `format_width` when deciding whether inline `if … then` fits. |

---

## 2. Behavior Groups Mapped to `#5038–#5045`

Each group uses repo-relative Rust paths and symbols matching B4 conventions. Missing
evidence explicitly distinguishes **unobserved** (exists in Rust/tests, absent from A6
`corpus/reference`) from **unsupported** (intentionally refused or out of MVP scope).

### G01 · Module Lifecycle, State Tables, Literal Entry & Refusals → `#5038` (F1)

- **Rust path & symbols:**
  - `crates/radix-hir-faber/src/lib.rs` (crate root, re-exports `FaberCodegen`, `FaberOutput`, `empty_presentation`, `FormatStyle`, `KeywordSurface`, `wrap_faber_source`)
  - `crates/radix-hir-faber/src/module.rs::{FaberCodegen, FaberOutput, empty_presentation, FaberCodegen::generate, build_module_def_index, collect_bound_names, lane_protected_exprs_in_program, reject_unsupported_legacy_hir}`
  - `crates/radix-hir-faber/src/state.rs::{NormalizerSet, ImportedSpellings, ExprWitnessFlags, ExprSurfacePayload, ExprSurfaceWitnesses, LoopWitnesses, BindingWitnesses, DefWitnessFlags, DeclWitnesses, PresentationIndex, RenderState}`
  - `crates/radix-hir-faber/src/literal.rs` (shared literal payload and object-field spelling, including `FloatText`, `IntLiteralText`, string delimiter choice via backslash-aware scan, and `insere "path"` recovery)
  - `crates/radix-module/src/codegen/faber/mod.rs::{generate_from_analyzed, LocaleKeywordBridge}`
- **Observable decision / invariant:**
  - Replaces `PresentationIndex` and `ModuleDefIndex` atomically per `generate` call while retaining caller-installed `ImportedSpellings`, `ImportedLibraryMembers`, `NormalizerSet`, `format_style`, and `format_width`.
  - Runs `radix_codegen_shared::reject_hir_errors(hir)?` and `reject_unsupported_legacy_hir(hir)?` (rejects `HirExpressionKind::LegacySuspend(_)` with issue `legacy_cede_reached_faber_codegen`) before rendering; records only the first deferred `CodegenError` in `RenderState` and returns it instead of partial output.
  - Protects threaded (`filum`) bodies and `@ ... lane "air"` function/method bodies from `↤` collapse via `lane_protected_exprs_in_program`.
  - Emits declarations (skipping `def_id.is_builtin()`), reconstructs consecutive test suite wrappers, emits entry block (keeping empty `{}` on canonical `@ cli` entries per `#5118`), and appends program-end trivia.
  - `empty_presentation()` provides a trivia-free explicit-entry fallback sidecar; out-of-range arena IDs can panic rather than returning `CodegenError` (coherence is caller-enforced).
- **Existing case IDs / Rust tests:**
  - `corpus/reference/annotation/cli/cli.fab`, `corpus/reference/annotation/cape/receptio-air.fab`
  - `crates/radix-hir-faber/src/module_test.rs::{dot_glyph_emits_canonical_dot_operator, ordering_glyph_emits_canonical_inclusive_pair, emit_rejects_legacy_context_dependent_cede_hir, emit_accepts_current_yield_hir}`
  - `crates/radix-hir-faber/src/module_proof_test.rs::{generate_lifecycle_retains_config_and_replaces_presentation_atomically, deferred_error_latch_keeps_first_error_and_clears_on_next_generate}`
  - `crates/radix-hir-faber/src/state_proof_test.rs::{render_state_bfs_model_check_proves_latch_and_scope_orthogonality, witness_bitflags_keep_every_flag_bit_independent, presentation_index_builds_all_witness_buckets_from_sidecar}`
  - `crates/radix-hir-faber/src/rational_roundtrip_test.rs`, `crates/radix-format/tests/tacet_literal_roundtrip_test.rs`
- **Missing positive / negative evidence:**
  - **Unobserved in A6:** `LegacySuspend` rejection (`reject_unsupported_legacy_hir` — unreachable from current source parser because `cede` lowers to `Yield`), `deferred_error_latch` multi-error ordering, and `empty_presentation()` fallback path.
  - **Unsupported:** Arena-coherence validation (in-range IDs from unrelated arenas are silently accepted; out-of-range IDs panic) and full round-trip reconstruction of every original string escape sequence.
- **Production caller(s):** `radix-module::codegen::faber::generate_from_analyzed`, `radix-format::compile::{reemit_faber_staged_inner, emit_from_analyzed}`.
- **Smallest switchable unit & retirement blocker:** `FaberCodegen::generate` literal-return vertical slice (`state`, `module`, `literal`). Blocked from retiring Rust by `radix-module/src/codegen/mod.rs` (`Target::HirFaber`), `radix-format`, and `tools/charon-import/tests/scale_clif_test.fab`.

### G02 · Scoped Names, Surface/Locale Contract, Authored Types & Shapes → `#5039` (F2)

- **Rust path & symbols:**
  - `crates/radix-hir-faber/src/names.rs` (`collect_names`, ambiguity checks for local/imported variant qualification, `def_N` synthetic fallback)
  - `crates/radix-hir-faber/src/surface.rs::{KeywordSurface, FrameFamily, TypeBindingKind, InterfaceLibraryIdentity, InterfaceMemberKind}`
  - `crates/radix-hir-faber/src/types.rs` (`HirTypeForm` authored-type rendering, `HirTypeSite` lookup, builtin fault/frame family projection, fused `Compact` sugar, `malformed_type_form` → `CodegenError`)
  - `crates/radix-hir-faber/src/figura.rs` (`IndexId` shape, vector-width, bounded-capacity, and `RuntimeExtentId::ScalarBinding` spelling; records deferred `CodegenError` on unspellable runtime origins)
- **Observable decision / invariant:**
  - Resolves names purely from `DefId` maps (`names` + `ImportedSpellings`) and `KeywordSurface`; never re-runs resolution. Missing local definitions silently fall back to `def_N` (no diagnostic).
  - `LocaleKeywordBridge` in `radix-module/src/codegen/faber/mod.rs` forwards keyword, contextual-keyword, type-head, intrinsic, and `[[library_members]]` lookups; missing `type_surface` rows fall back to Latin or defensive `ignotum`.
  - Authored type-form witness mismatches, unexpected form args (`expect_no_form_args`), or alias-mismatch `DefId`s fail via `malformed_type_form` (`CodegenError`); `types.rs` preserves authored generic arguments, ranges, policy params, float params, and count types.
  - `figura.rs` spells semantic shape/capacity expressions without evaluating arithmetic and fails closed via `record_type_emission_error` when a runtime scalar origin lacks an emission-local name.
- **Existing case IDs / Rust tests:**
  - `corpus/reference/concept/tensor-affine-dimensions/affine-dimensions.fab`, `corpus/reference/operator-group/conversion/octeti-tensor-size-param.fab`, `corpus/reference/operator-group/conversion/octeti-tensor-size-param-la.fab`
  - `crates/radix-hir-faber/src/types_test.rs`, `types_form_test.rs`, `figura_test.rs`, `fault_family_roundtrip_test.rs`, `float_param_roundtrip_test.rs`, `float_constraint_emit_test.rs`, `policy_param_roundtrip_test.rs`, `count_types_roundtrip_test.rs`, `type_range_spacing_test.rs`, `instance_spacing_test.rs`, `intrinsic_projection_roundtrip_test.rs`, `library_member_projection_test.rs`, `assoc_size_projection_test.rs`
  - `crates/radix-format/src/imported_width_test.rs`, `imported_union_test.rs`, `imported_device_test.rs`, `text_bytes_view_test.rs`, `structured_point_axes_test.rs`, `provider_relative_import_test.rs`, `map_fields_test.rs`
- **Missing positive / negative evidence:**
  - **Unobserved in A6:** `def_N` missing-symbol fallback, `ignotum` missing-type-row fallback, and `malformed_type_form` / unspellable `RuntimeExtentId` negative paths (require constructed/mutated HIR in `#5039` tests).
  - **Unsupported:** Synthesizing `None` for missing intrinsic translations (the `LocaleKeywordBridge` always yields `Some` with canonical identity fallback).
- **Production caller(s):** `G01` (`module.rs`), `decl.rs`, `expr/*`, `pattern.rs`, `annotation.rs`.
- **Smallest switchable unit & retirement blocker:** `names.rs` + `types.rs` + `figura.rs` + `surface.rs`. Shared across all 4 `FormatStyle` modes and cross-locale `faber convert` projection.

### G03 · Operators, Scalar Expressions, Calls & `#5217` Superscript Powers → `#5040` (F3)

- **Rust path & symbols:**
  - `crates/radix-hir-faber/src/ops.rs` (printer precedence tiers, left-associative relaxation, word-operator lookup via `KeywordSurface`, fixed glyphs)
  - `crates/radix-hir-faber/src/expr/mod.rs::{write_expr, write_expr_prec}` (precedence-aware expression dispatch, `LegacySuspend` fallback to `write_legacy_cede_error`, `record_type_emission_error` for malformed nodes)
  - `crates/radix-hir-faber/src/expr/calls.rs::{superscript_power_exponent, superscript_power_magnitude, is_superscript_power_call, rounding_delimiters}` (method/free calls, receivers, indexing, glyph twins: extrema, inclusion, rounding, `sqrt`, `∜`, superscript integer powers)
- **Observable decision / invariant:**
  - Precedence reflects the **printed** form (e.g., witnessed glyph/method sugar is postfix even when HIR is an operator/block). Non-`Preserve` styles opportunistically emit glyph forms when receivers qualify.
  - **`#5217` invariant:** `superscript_power_exponent` matches **only** `self.interner.resolve(name) == "__faber_glyph_power:direct"` with `type_args.is_empty()`, `args.len() == 1`, unnamed/unspread/unmarkered arg, and an `Int` or integer-spelled `FloatText` literal (optionally negated). It ignores presentation `GLYPH` flags and `FormatStyle`, ensuring true superscript powers stay superscript while `.power(2)` / `.power(2.0)` and ordinary user methods named `__faber_glyph_power` stay method calls.
  - Preserves operand evaluation order (see `#5259` membership evaluation-order regression in §4).
- **Existing case IDs / Rust tests:**
  - `corpus/reference/operator-group/question-paren/chain-call.fab`, `corpus/reference/operator-group/question-paren/chain-call-order.fab`
  - **Supplemental (outside A6):** `corpus/behavior/potentia/direct-numeric-power-reject-marker-spoof-en/main.fab`, `direct-numeric-power-reject-marker-spoof-la/main.fab`, `user-method-glyph-power-name-en/main.fab`, `corpus/behavior/numerical-compositions/kernel-reduction-power-marker-spoof/main.fab`, `corpus/behavior/membership-glyph/eval-order-en/main.fab`
  - `crates/radix-hir-faber/src/expr/mod_test.rs`, `superscript_power_roundtrip_test.rs`, `receiver_paren_test.rs`, `comma_law_test.rs`, `shaped_compare_test.rs`, `inclusion_glyph_roundtrip_test.rs`, `guillemet_roundtrip_test.rs`, `coalesce_glyph_roundtrip_test.rs`, `type_check_emit_test.rs`, `callable_purity_emit_test.rs`
- **Missing positive / negative evidence:**
  - **Unobserved in A6:** `#5217` spoof-rejection and user-method `__faber_glyph_power` cases live only in `corpus/behavior` + `superscript_power_roundtrip_test.rs` (post-A, absent from A6 `corpus/reference`). `#5259` evaluation-order log regression is also in `corpus/behavior`.
  - **Unsupported:** Missing-child recovery in HIR (must fail closed rather than emit placeholder syntax).
- **Production caller(s):** `G01` (`module.rs`), `stmt.rs`, `decl.rs`, `expr/*`.
- **Smallest switchable unit & retirement blocker:** `ops.rs` + `expr/mod.rs` + `expr/calls.rs`. Blocked by `G01`/`G08` shared callers (`faber format`, `faber convert`).

### G04 · Statements, Control-Flow Expressions, Handlers, Closures & Patterns → `#5041` (F4)

- **Rust path & symbols:**
  - `crates/radix-hir-faber/src/stmt.rs` (statement sequences, block tails, `CompactBlockMode` gates, `common_if_may_inline` using `format_width`, `sit T ? ← e` discards, `await` arrow `↢`, compile-time `=`, destructuring runs, `debug`/`vide` deprecated output recovery)
  - `crates/radix-hir-faber/src/expr/control.rs` (`Block`, `Si`, `Handled`, `Trap`, `CallDefault`, `Discerne`, `Clausura`, `Scribe`, `Adfirma`, `Ad`, deferred error helper)
  - `crates/radix-hir-faber/src/pattern.rs` (match arms, bindings, aliases, variant patterns via `resolve_variant_spelling_for`, `elige`/`ceterum` recovery)
- **Observable decision / invariant:**
  - Prints block tails at most once; callers own braces, indentation, and structural-end trivia. Compact forms (`ergo`/`∴`, `then`) are suppressed when attached comments exist or when `FormatStyle::Common` exceeds `format_width`.
  - Preserves `requirit`/`reice` guard (`GUARD_SI`), `elige` (`ELIGE_EXPR`), `ceterum` (`MATCH_DEFAULT`), `closure then` (`CLOSURE_THEN`), and deprecated `debug` (`DEPRECATED_DEBUG_OUTPUT`) witnesses.
  - Protects `LaneProtectedExprCollector` bodies from `↤` collapse (`#5118`); empty arm lists emit nothing in `pattern.rs`.
- **Existing case IDs / Rust tests:**
  - `corpus/reference/annotation/cape/receptio-air.fab`
  - `crates/radix-hir-faber/src/stmt_test.rs`, `pattern_test.rs`, `closure_body_emit_test.rs`, `variant_emit_test.rs`, `vertical_spacing_test.rs`
  - `crates/radix-format/src/reemit_tests/{cape_roundtrip_test, conditional_roundtrip_test, return_thread_roundtrip_test, compile_time_local_roundtrip_test, praefixum_local_test, praefixum_implied_range_reemission_test, via_hint_test}.rs`
  - `crates/radix-format/tests/{common_style_test, open_and_direct_call_test, targeted_control_surface_test}.rs`
- **Missing positive / negative evidence:**
  - **Unobserved in A6:** `FormatStyle::Common` `format_width` inline-`if` overflow fallback (A6 runs `Canonical` with `width = None`) and `DEPRECATED_DEBUG_OUTPUT` emission recovery (verify via dedicated `#5041` test).
  - **Unsupported:** Pattern arity, binding validity, or exhaustiveness checks (assumed established upstream).
- **Production caller(s):** `G01` (`module.rs`), `decl.rs`, `expr/loops.rs`, `expr/reduction.rs`.
- **Smallest switchable unit & retirement blocker:** `stmt.rs` + `expr/control.rs` + `pattern.rs`. Blocked by `faber format` non-`Canonical` style modes (`Preserve`, `Compact`, `Common`) and `--width`.

### G05 · Loops, Ranges, Field Walks, Reductions, Scans & Sorts → `#5042` (F5)

- **Rust path & symbols:**
  - `crates/radix-hir-faber/src/expr/loops.rs` (`Loop`, `Dum`, `Itera`, `IteraLockstep`, `IteraCampi`, `IteraRange`, `Intervallum`, implied-range head clauses, `apud` range/labeled coordinates, `filum` chains, span-keyed field-walk projection; 4 `record_type_emission_error` sites for malformed loop/field-walk nodes)
  - `crates/radix-hir-faber/src/expr/reduction.rs` (`Reduction`, `CarriedReduce`, `Scan`, `Sort`, paired binder/body clauses, `axis_sugar` peeling of `ShapedConversion`/`Widen` wrappers for `mean` per `#5118`, `reduction_preludes` validation with issue-tagged `CodegenError`, `carried_reduce_malformed_nest`)
- **Observable decision / invariant:**
  - Recovers loop-head converted binders (`converted_binders`), scan binder conversions (`scan_binder_conversions`), `apud` range and labeled coordinates (`range_coordinates`, `labeled_coordinates`), and `fac omnia` / `filum` threading clauses.
  - Fails closed via `record_type_emission_error` when `reduction_preludes` cannot be faithfully re-emitted or when a `CarriedReduce` nest depth disagrees with declared levels (`carried_reduce_malformed_nest`).
  - Peels `ShapedConversion` and `Widen` wrappers when recovering axis `mean` sugar (`#5118`).
- **Existing case IDs / Rust tests:**
  - `corpus/reference/method/tensor/axis-int-mean.fab`, `corpus/reference/concept/host-lane-launch/computed-source.fab`, `corpus/reference/concept/host-lane-launch/tensor-map.fab`, `corpus/reference/keyword/itera-filum-control-flow/filum-control-flow.fab`, `corpus/reference/keyword/itera/apud-filum.fab`, `corpus/reference/keyword/itera/filum-nested.fab`, `corpus/reference/kernel/stepped-size-generics/stepped-size-generics.fab`, `corpus/reference/kernel/wrapping-u32-lane-hash.fab`
  - `crates/radix-hir-faber/src/{carried_reduce_emit_test, carried_reduce_lockstep_case_test, reducta_lockstep_case_test, reduction_prelude_emit_test, scan_binder_conversion_emit_test, itera_campi_emit_test, itera_conversio_emit_test, implied_range_emit_test, thread_clause_emit_test, fac_omnia_emit_test, space_reduction_roundtrip_test}.rs`
  - `crates/radix-format/src/reemit_tests/{carried_reduce_refusal_test, indexed_apud_emit_test}.rs`, `crates/radix-format/src/for_destructure_roundtrip_test.rs`
- **Missing positive / negative evidence:**
  - **Unobserved in A6:** `carried_reduce_malformed_nest` and `reduction_preludes` mismatch refusals (malformed HIR; covered only by Rust unit tests / `carried_reduce_refusal_test.rs`).
  - **Unsupported:** Semantic validation of lockstep range/source compatibility (belongs to typecheck / backend qualification; e.g. `E0734` cases are `[case.targets.faber] accepts = true`).
- **Production caller(s):** `G03` (`expr/mod.rs`).
- **Smallest switchable unit & retirement blocker:** `expr/loops.rs` + `expr/reduction.rs`. Blocked by shared `FaberCodegen` callers.

### G06 · Declarations, Constructors, Imports, Spaces, Annotations & Normalizers → `#5043` (F6)

- **Rust path & symbols:**
  - `crates/radix-hir-faber/src/decl.rs` (functions, classes/structs, interfaces, enums/`ordo`, spaces, type aliases, imports/re-exports, visibility, member modifiers, `MIGRATION_NORMALIZE_KERNEL_HEADS` head normalization, `FormatStyle` compact/canonical choices)
  - `crates/radix-hir-faber/src/annotation.rs` (normalized `HirAnnotation` records, raw-token annotation bodies, `@ faber deprecated`, bare vs braced spelling per `FormatStyle`, authored type-field ordinals)
  - `crates/radix-hir-faber/src/expr/constructors.rs` (`Verte`, typed zeros / `EMPTY_DENSE`, `Struct`, `Tuple`, `Array`, `Scriptum`, `Conversio`, `write_conversion_assign_via`, `TypeCheck`, inferred constructor `_`, `↤` collapse guards for inferred constructors and `HirConversionRoute::Enum` per `#5118`, `preserve_template_application_sugar`)
- **Observable decision / invariant:**
  - Preserves authored `ordo` enum variants, `space` declarations, associated-size fields (`ASSOCIATED_SIZE`), `kernel`/`nucleum` heads (`KERNEL_HEAD`, overridden when `MIGRATION_NORMALIZE_KERNEL_HEADS` is active), and per-module deprecations (`HirDeprecationTable`).
  - Guards non-`Preserve` `↤` collapse against inferred constructors (`_`), `HirConversionRoute::Enum`, and lane-protected bodies (`#5118`).
  - Emits template applications as postfix `"…"(args)` when non-`Preserve` or `surface.preserve_template_application_sugar()` is true; otherwise expands to `scriptum("…", …)`.
- **Existing case IDs / Rust tests:**
  - `corpus/reference/concept/mutabilitas/alias-copy-containers.fab`, `corpus/reference/conversio/ordo-conversio/ordo-conversio.fab`, `corpus/reference/existing-home/copia/filter-map.fab`, `corpus/reference/concept/space-opt-3-4/space-opt-3-4.fab`, `corpus/reference/concept/space-opt-5-5/space-opt-5-5.fab`
  - **Supplemental post-A (outside A6):** `corpus/reference/concept/space-opt-7-3/space-opt-7-3.fab` (`#5250`, replay separately)
  - `crates/radix-hir-faber/src/{annotation_test, public_import_binding_test, space_roundtrip_test}.rs`
  - `crates/radix-format/src/reemit_tests/{ad_annotation_roundtrip_test, capacity_roundtrip_test, field_modifier_roundtrip_test, import_target_reemit_test, inferred_set_cell_test, member_visibility_roundtrip_test, module_constant_roundtrip_test, ranged_list_roundtrip_test, ranged_policy_roundtrip_test, region_roundtrip_test, schema_test, vector_width_roundtrip_test}.rs`
  - `crates/radix-format/src/{standalone_kernel_format_test, space_refine_fingerprint_test}.rs`
- **Missing positive / negative evidence:**
  - **Unobserved in A6:** `MIGRATION_NORMALIZE_KERNEL_HEADS` Tier-2 normalization (`radix-services/src/migrate/tier2.rs`), `space-opt-7-3.fab` (post-A), and `FormatStyle::Compact` annotation/template reshapes.
  - **Unsupported:** Annotation contract validation (owned by `radix-semantic::lower::annotation`).
- **Production caller(s):** `G01` (`module.rs`), `radix-services::migrate::tier2`.
- **Smallest switchable unit & retirement blocker:** `decl.rs` + `annotation.rs` + `expr/constructors.rs`. Blocked by `radix-services::migrate::tier2` (`MIGRATION_NORMALIZE_KERNEL_HEADS`) and non-`Canonical` `faber format` styles.

### G07 · Trivia, Inline Comments, Wrapping, Test Siblings & Document Reconstruction → `#5044` (F7)

- **Rust path & symbols:**
  - `crates/radix-hir-faber/src/trivia.rs::{TriviaIndex, write_leading_trivia}` (comment-bearing runs and blank-line collapse to at most 1 blank line; newline-only runs absent from comment lookup)
  - `crates/radix-hir-faber/src/wrap.rs::wrap_faber_source` (opt-in lexical line wrapping using `unicode-width`, conservative line-sensitive protections for `@`, `columna`, `si`, `ex`, `via`, `redde`, math prefix words, statement commas, `HEAD_TOKENS = 3`, regex/brace delimiters; width `0` or lex errors return input byte-for-byte with no diagnostic)
  - `crates/radix-format/src/compile.rs::{preserve_inline_comments, promote_inline_comments, parse_inline_comment_inventory}` (reattaches parser-owned inline line comments; `Canonical` promotes inline comments to standalone lines; `Preserve` requires strict all-slot match)
  - `crates/radix-format/src/test_section.rs::{reemit_faber_test_section, reemit_faber_test_section_staged, build_test_section_context, strip_synthesized_self_import}` (builds sibling-program `ModuleImportContract`, merges checked `FileExportKind::Space` exports per `#5117` to avoid `E0578`, appends synthetic `./__faber_convert_self` selective import, filters non-error warnings anchored solely on that synthetic line, strips it by AST span, shifts diagnostic lines back to physical file lines)
  - **External callers (outside owned crates):** `crates/faber-cli-core/src/commands/format.rs::{cmd_format, format_single_doc_with_style, wrap_preserves_program, header_only_outcome, reconstruct_document_for_batch, canonicalize_document_for_batch, BatchFormatOutcome, BatchReconstructError}`, `crates/faber-cli-core/src/commands/format_sections.rs::{recover_section_layout, canonicalize_sections, check_signed_document_unchanged}`
- **Observable decision / invariant:**
  - Raw `radix-format` entries emit only a Faber body (no `+++ toml` frontmatter); document callers retain/reconstruct metadata and non-Faber sections.
  - **CLI vs batch contract:** On program-only documents, `canonicalize_document_for_batch` matches `faber format --canonical --stdout` byte-for-byte. On test-bearing documents (mixed and test-only), `canonicalize_document_for_batch` canonicalizes **both** `+++ faber` and `+++ faber test`, whereas CLI `faber format` leaves `+++ faber test` verbatim.
  - `reconstruct_document_for_batch` fails closed with `BatchReconstructError::MissingEmittedBody` if any present Faber section is omitted and `ProtectedContent` (`E1978`) if rewriting mutates a signed/protected document.
  - `canonicalize_document_for_batch` refuses `HeaderOnly` (`IR-only` or sectionless) and layout-recovery cases (`RecoveryRefused`), whereas CLI `faber format` attempts `recover_section_layout` and falls back to `FormatDoc::HeaderOnly`.
- **Existing case IDs / Rust tests:**
  - `corpus/reference/case/sections/{module-with-tests.fab, program-and-tests.fab, test-only-file.fab}`, `corpus/reference/keyword/spatium/space-in-test-section.fab` (plus 4 other `+++ faber test` cases in `corpus/reference`: `case/tensor/host-tensor-test.fab`, `keyword/genus/privata.fab`, `operator-group/store-rule/{store-overflow-trap.fab, store-rule-narrow-trap.fab}`)
  - `crates/radix-hir-faber/src/{trivia_test, wrap_test}.rs`
  - `crates/radix-format/src/test_section_test.rs::{reemit_test_section_converts_public_sibling_calls_from_en_to_la_and_back, reemit_test_section_allows_colocated_private_class_members, reemit_test_section_preserves_local_helper_shadowing_sibling_export, reemit_test_section_converts_test_only_document, reemit_test_section_returns_none_when_no_test_section_present, reemit_test_section_fails_closed_on_module_private_reach_with_physical_line, reemit_test_section_fails_closed_on_duplicate_test_sections, reemit_test_section_converts_public_space_corpus_fixture}`
  - `crates/radix-format/tests/faber_render_trivia.rs`
- **Missing positive / negative evidence:**
  - **Unobserved in A6:** `wrap_faber_source` and `wrap_preserves_program` (`width = None` in A6), `FormatDoc::HeaderOnly` / `recover_section_layout` / `E1978` signed-document refusal (outside `corpus/reference` happy path), `reemit_test_section_fails_closed_on_duplicate_test_sections`, `strip_synthesized_self_import` missing/multiple-import errors, and `promote_inline_comments` failure cases.
  - **Unsupported:** Unchecked line wrapping (CLI must re-run `reemit_faber` when wrapping mutates text; `wrap_faber_source` itself is not a semantic proof).
- **Production caller(s):** `faber-cli-core/src/commands/format.rs`, `faber-cli-core/src/commands/convert.rs`, `faber-corpus/src/native_roundtrip/normalize.rs`, `radix-services/src/migrate/tier2.rs`.
- **Smallest switchable unit & retirement blocker:** `trivia.rs` + `test_section.rs` + inline-comment pass (`#5044`). Blocked from retiring Rust by CLI `--width`, `HeaderOnly`, `recover_section_layout`, non-Faber section handling, and the pinned A6 judge (`normalize.rs`).

### G08 · Checked Re-Emission Driver, Meaning Fingerprint, Collision & Test Gates → `#5045` (F8)

- **Rust path & symbols:**
  - `crates/radix-format/src/lib.rs` (crate root, re-exports `compile`, `collision`, `test_gate`, `test_section` entry points; wires `radix_module::driver` and `codegen`)
  - `crates/radix-format/src/compile.rs::{FaberReemitResult, FaberReemitStage, ReemitGeneratorMode, StagedFaberReemitResult, reemit_faber, reemit_faber_staged, reemit_faber_staged_with_mode, reemit_faber_with_extra_contract, reemit_faber_staged_inner, revalidate_emitted_output, check_structure, imported_contract_spellings, own_kernel_template_admissions, merge_extra_contract, emit_from_analyzed}`
  - `crates/radix-format/src/meaning.rs::{meaning_fingerprint, first_meaning_difference, MeaningSegment, MeaningDifference, space_ref_debug}` (normalizes HIR clones, renumbers `DefId`/`HirId`/`InferVar`/`IndexVar` including `RuntimeExtentId` expression `HirId`s per `#5117`, aligns `Closure` `Option(Func)` vs `Func` per `#5117`, erases `HirSourceAnchorId`, applies `ALIAS_NORMALIZATIONS`, skips `def_id.is_builtin()`, sorts `space` lookup maps)
  - `crates/radix-format/src/collision.rs::{is_reserved_surface, candidates, renamed_source, attribute}` (counterfactual lexer-token-span probe, `MAX_CANDIDATES = 16`, prefix `faberCollisionProbe`, attributes `faber convert` failures to target-locale keyword collisions)
  - `crates/radix-format/src/test_gate.rs::{lex_parse, lex_parse_with_pack, canonical_format_once, canonical_format_once_with_session, assert_canonical_idempotent, assert_canonical_idempotent_with_session, assert_canonical_reparses, assert_canonical_reparses_with, assert_canonical_reparses_with_session}`
- **Observable decision / invariant:**
  - Forces `session.config.keep_authored_constants = true` and `session.config.target = Target::HirFaber` regardless of caller session target; merges `prepared.library_package_roots` locale packs into `effective_emit_pack` before emission (fails at `FaberReemitStage::Emit` with `LibraryLocalePackLoadFailed` on load failure).
  - Stages tracked explicitly: `Prepare → SourceAnalysis → Emit → CommentPreserve → Revalidate → Complete`. `ReemitGeneratorMode::{Disabled, InjectSentinel}` proves anti-cheat fail-closed behavior (`generator_invoked = false` / `generator_substituted = true`).
  - Revalidation (`revalidate_emitted_output_with_extra_contract_tracked`) re-analyzes output under `effective_emit_pack`, compares variant-path spelling multisets, authored-type-form fingerprints (note: expression-owned type sites are count-only and field sites are omitted), and `meaning_fingerprint`; `check_structure` runs **only** when `format_style.is_preserve()`.
  - `emit_from_analyzed` deliberately bypasses preparation, presentation, imports, comment preservation, and revalidation (Latin surface + `empty_presentation()`).
- **Existing case IDs / Rust tests:**
  - All `2,344` A6 `corpus/reference` cases exercise `reemit_faber_staged_with_mode` (`1,460` emitted, `884` expected rejects).
  - `crates/radix-format/src/meaning_test.rs::{format_index_expr_wraps_runtime_expression_hir_ids, closure_body_canonicalizer_peels_option_around_func_and_alias}`
  - `crates/radix-format/src/reemit_tests/{canonical_test, convert_collision_test, corpus_reemit_gate_test, driver_reemit_test, locale_fanout_test, locale_roundtrip_regression_test, lossless_reemit_test, reemit_fidelity_test}.rs`
  - `crates/radix-format/src/{canonical_style_test, compact_style_test}.rs`
  - `crates/radix-format/tests/{fhir_locale_roundtrip, format_norma_invariants_test, preserve_surface}.rs`
- **Missing positive / negative evidence:**
  - **Unobserved in A6:** `ReemitGeneratorMode::{Disabled, InjectSentinel}` (exercised in `crates/faber-corpus/src/native_roundtrip/reference_test.rs`), `collision.rs` counterfactual attribution (`faber convert` only; A6 runs same-locale), `emit_from_analyzed` (test-only callers), and `LibraryLocalePackLoadFailed` error path.
  - **Unsupported:** Runtime equivalence proof (`meaning.rs` compares normalized Debug text; unknown arena entries/recursive expansions emit sentinel strings rather than diagnostics). `check_structure` is disabled outside `Preserve`.
- **Production caller(s):** All callers listed in §1 (`faber format`, `faber convert`, `radix-services::migrate::tier2`, `faber-corpus`, `radix::faber_format`, `radix-program`/`radix-program-mir` tests).
- **Smallest switchable unit & retirement blocker:** Native `radix-frontend` candidate wired to B1 batch responses (`#5045`). Cannot retire `radix-format` until `faber format`, `faber convert`, `migrate::tier2`, `emit_from_analyzed`, `radix::faber_format`, and the pinned A6 judge all switch or decouple.

---

## 3. `#5217` True Superscript Powers vs Authored Calls

Commit `e8c7e0513` (`#5217`, closing `#5190`) is the **only** commit touching
`crates/radix-hir-faber` or `crates/radix-format` between `b1b97ed8c` and `3a4699289`.

| Layer | Path & Symbol | Behavior at `3a4699289` |
| --- | --- | --- |
| Parser / AST | `crates/radix-parser/src/expr/postfix.rs`, `crates/radix-syntax/src/ast.rs` | Genuine superscript postfix (`x²`, `x⁻¹²`, `x⁰`) produces `ExprKind::SuperscriptPower`; `GLYPH_POWER_METHOD` removed from parser so authored method calls never merge with superscripts in AST. |
| Lowering | `crates/radix-semantic-core/src/passes/shared.rs`, `crates/radix-semantic-lower/src/lower/expr.rs` | `GLYPH_POWER_MARKER` changed to lexically unspellable `"__faber_glyph_power:direct"`. Emitted exclusively by `lower_superscript_power`. |
| Printer (`#5040`) | `crates/radix-hir-faber/src/expr/calls.rs::superscript_power_exponent` | Matches **only** `"__faber_glyph_power:direct"` (zero type args, single plain arg of `Int` or integer-spelled `FloatText`, optional `Unary(Neg)`). Runs regardless of `GLYPH` presentation flag or `FormatStyle`. Ordinary `.power(2)`, `.power(2.0)`, and user-defined `.__faber_glyph_power(2)` print as method calls. |
| Printer Tests | `crates/radix-hir-faber/src/superscript_power_roundtrip_test.rs` | Verifies stripped presentation still prints superscript for `"__faber_glyph_power:direct"` (`seed⁻⁰`, callable-result/chained-call grouping) AND prints `seed.__faber_glyph_power(2)` for user-defined `__faber_glyph_power` with and without `ExprWitnessFlags::GLYPH`. |
| Supplemental Corpus (outside A6) | `corpus/behavior/potentia/{direct-numeric-power-reject-marker-spoof-en, direct-numeric-power-reject-marker-spoof-la, user-method-glyph-power-name-en}/main.fab`, `corpus/behavior/numerical-compositions/kernel-reduction-power-marker-spoof/main.fab` | Spoofed `x.__faber_glyph_power(n)` rejected (`E0547`); user-defined `__faber_glyph_power` method accepted and formatted as an ordinary method call. |

**Port obligation:** `#5040` (F3) and `#5045` (F8) must keep `"__faber_glyph_power:direct"`
distinct from spellable identifiers end to end, and include both positive superscript
cases and negative spoof/user-method cases separately from the A6 denominator.

---

## 4. Traced Examples (Covered vs Unobserved / Negative)

1. **Covered positive decision (in A6 `corpus/reference`):**
   - *Decision:* Sibling `+++ faber test` re-emission must analyze the sibling `+++ faber` program and merge checked `FileExportKind::Space` exports into `ModuleImportContract` before synthesizing `./__faber_convert_self` (otherwise semantic analysis fails with `E0578`).
   - *Source:* `crates/radix-format/src/test_section.rs::build_test_section_context`.
   - *Evidence:* `corpus/reference/keyword/spatium/space-in-test-section.fab` (`emitted` after `#5117`), `crates/radix-format/src/test_section_test.rs::reemit_test_section_converts_public_space_corpus_fixture`.
   - *Owning leaf:* `#5044` (F7).

2. **Unobserved / negative decision (absent from A6 `corpus/reference`):**
   - *Decision A (unsupported / unreachable HIR refusal):* Legacy context-dependent `HirExpressionKind::LegacySuspend` must fail before rendering with `CodegenError` issue `legacy_cede_reached_faber_codegen` rather than printing syntax.
   - *Source:* `crates/radix-hir-faber/src/module.rs::reject_unsupported_legacy_hir` and `crates/radix-hir-faber/src/expr/mod.rs::write_legacy_cede_error`.
   - *Evidence:* No A6 `corpus/reference` case produces `LegacySuspend` (source `cede` lowers to `Yield`). Covered solely by Rust tests `crates/radix-hir-faber/src/module_test.rs::emit_rejects_legacy_context_dependent_cede_hir` and `crates/radix-hir-faber/src/module_proof_test.rs`.
   - *Owning leaf:* `#5038` (F1) / `#5041` (F4) — add explicit constructed-HIR negative test when porting.
   - *Decision B (post-A supplemental positive/negative):* Authored user method named `__faber_glyph_power` must NOT print as superscript even when `ExprWitnessFlags::GLYPH` is set, while spoofed marker calls fail with `E0547`.
   - *Source:* `crates/radix-hir-faber/src/expr/calls.rs::superscript_power_exponent`.
   - *Evidence:* Absent from A6 `corpus/reference`; verified by `crates/radix-hir-faber/src/superscript_power_roundtrip_test.rs::formats_superscript_on_callable_result_and_chained_call` and supplemental `corpus/behavior/potentia/user-method-glyph-power-name-en/main.fab`.
   - *Owning leaf:* `#5040` (F3), verified end to end in `#5045` (F8).

---

## 5. Post-A Reconciliation (`b1b97ed8c` → `3a4699289`)

Command executed:
```sh
git log --oneline b1b97ed8c5d1377fdfcd2a953d422cb807ca735f..HEAD -- crates/radix-hir-faber crates/radix-format
```
Result:
- `e8c7e0513 frontend: prevent method calls from impersonating superscript powers (#5190) (#5217)`

Reconciliation against the `#4989` change list through `3a4699289`:

| Merged PR / SHA | Printer / Format Diff? | Impact on `#5038–#5045` | Evidence Bucket |
| --- | --- | --- | --- |
| `#5217` (`e8c7e0513`) | **Yes** (`expr/calls.rs`, `superscript_power_roundtrip_test.rs`) | Direct update to `"__faber_glyph_power:direct"` matching and tests (§3). | Supplemental (`corpus/behavior`, 4 files) — **separate from A6** |
| `#5250` (`609446521`) | No | Adds `corpus/reference/concept/space-opt-7-3/space-opt-7-3.fab` (replay target for `#5034`/`#5043`/`#5047`). | Supplemental post-A `corpus/reference` — **separate from A6** |
| `#5259` (`7bc19c357`) | No | Docs + `corpus/behavior/membership-glyph/eval-order-en/main.fab` confirming operand evaluation order preserved by printer (`#5040`). | Supplemental (`corpus/behavior`, 1 file) — **separate from A6** |
| `#5276` (`3a4699289`, after `230637892`) | No | Touches `radix-semantic-typecheck/src/typecheck/sort_expr.rs`, `radix-mir-lower/src/lower/sort_keys.rs`, and `6` `corpus/behavior/sort-triangle-*` files. No printer/format change. | Out of B11 scope (`#5030` / `#5047`) |
| `#5205`, `#5241`, `#5248`, other `#4989` PRs | No | Baseline publication, release smoke tests, backend/device/typecheck/MIR fixes. No edits to `radix-hir-faber` or `radix-format`. | Tracked by `#4989` / sibling B6–B10 inventories |

*(Note: `crates/radix-module/src/driver/qualify.rs::keeps_authored_form` gates `Target::HirFaber | Target::HirFhir` across 5 semantic checks documented in Phase A; unchanged since `b1b97ed8c`.)*

---

## 6. Unresolved Gaps & Owning Leaves

| Gap | Classification | Owning Leaf / Follow-Up |
| --- | --- | --- |
| `LegacySuspend` / `reject_hir_errors` / deferred error-latch negative coverage absent from A6 | Unobserved (negative) | `#5038` (F1) — constructed-HIR tests |
| `def_N`, `ignotum`, `malformed_type_form`, and unspellable `RuntimeExtentId` negative paths absent from A6 | Unobserved (negative) | `#5039` (F2) — constructed-HIR tests |
| `#5217` user-method lookalike & spoof refusals and `#5259` membership eval-order case absent from A6 | Unobserved in A6 (covered in `corpus/behavior`) | `#5040` (F3) & `#5045` (F8) — supplemental replay |
| `FormatStyle::{Preserve, Compact, Common}` & `--width` wrapping (`wrap_faber_source` + `wrap_preserves_program`) | Outside A6 (`Canonical`, `width = None`) | `#5041` (F4) / `#5044` (F7) — bounded post-MVP CLI switch follow-up before retiring `radix-hir-faber` |
| `DEPRECATED_DEBUG_OUTPUT` recovery and `Common` inline-`if` width fallback | Unobserved in A6 | `#5041` (F4) |
| `carried_reduce_malformed_nest` and `reduction_preludes` mismatch refusals | Unobserved (negative) | `#5042` (F5) — constructed-HIR tests |
| `MIGRATION_NORMALIZE_KERNEL_HEADS` Tier-2 normalizer & post-A `space-opt-7-3.fab` | Outside A6 | `#5043` (F6) + `radix-services::migrate` follow-up before retiring `radix-format` |
| `HeaderOnly`, `recover_section_layout`, `E1978` signed-doc refusal, duplicate `+++ faber test`, `strip_synthesized_self_import` errors, `promote_inline_comments` failures | Unobserved / outside A6 | `#5044` (F7) + CLI caller switch |
| `collision.rs` counterfactual attribution (`faber convert`), `ReemitGeneratorMode` probes, `LibraryLocalePackLoadFailed`, `emit_from_analyzed` | Outside A6 / test-only / non-MVP | `#5045` (F8) + separate `faber convert` / `radix-program` test follow-ups before retiring `radix-format` |
| Full `check_structure` parse-inventory gate runs only in `Preserve` mode | Unsupported in `Canonical` | Documented parity constraint in `#5045` (F8) |
| `radix-format/src/meaning.rs` compares normalized Debug text (sentinel fallback on unknown arena entries) | Unsupported as general equivalence proof | Pinned judge stays isolated in Rust during Phase B/F |

---

## 7. Complete Tracked-File Reconciliation (`131` / `131`)

Every file returned by `git ls-files -- crates/radix-hir-faber crates/radix-format` at
`3a46992891900a471f843ea20212d8cf8df988e2` is accounted for below (zero omitted).

### 7.1 `crates/radix-hir-faber` (`71` files: `2` meta, `21` prod, `48` test)

- **Metadata / config — Excluded from port (`2`):**
  `crates/radix-hir-faber/Cargo.toml`, `crates/radix-hir-faber/hygiene.toml`
- **Production modules (`21`):**
  - **G01 (`#5038`):** `src/lib.rs`, `src/module.rs`, `src/state.rs`, `src/literal.rs` (`4`)
  - **G02 (`#5039`):** `src/names.rs`, `src/surface.rs`, `src/types.rs`, `src/figura.rs` (`4`)
  - **G03 (`#5040`):** `src/ops.rs`, `src/expr/mod.rs`, `src/expr/calls.rs` (`3`)
  - **G04 (`#5041`):** `src/stmt.rs`, `src/expr/control.rs`, `src/pattern.rs` (`3`)
  - **G05 (`#5042`):** `src/expr/loops.rs`, `src/expr/reduction.rs` (`2`)
  - **G06 (`#5043`):** `src/decl.rs`, `src/annotation.rs`, `src/expr/constructors.rs` (`3`)
  - **G07 (`#5044`):** `src/trivia.rs`, `src/wrap.rs` (`2`)
- **Test modules (`48`, mapped to owning group):**
  - **G01 (`#5038`, `4`):** `src/module_test.rs`, `src/module_proof_test.rs`, `src/state_proof_test.rs`, `src/rational_roundtrip_test.rs`
  - **G02 (`#5039`, `13`):** `src/assoc_size_projection_test.rs`, `src/count_types_roundtrip_test.rs`, `src/fault_family_roundtrip_test.rs`, `src/figura_test.rs`, `src/float_constraint_emit_test.rs`, `src/float_param_roundtrip_test.rs`, `src/instance_spacing_test.rs`, `src/intrinsic_projection_roundtrip_test.rs`, `src/library_member_projection_test.rs`, `src/policy_param_roundtrip_test.rs`, `src/type_range_spacing_test.rs`, `src/types_form_test.rs`, `src/types_test.rs`
  - **G03 (`#5040`, `10`):** `src/callable_purity_emit_test.rs`, `src/coalesce_glyph_roundtrip_test.rs`, `src/comma_law_test.rs`, `src/expr/mod_test.rs`, `src/guillemet_roundtrip_test.rs`, `src/inclusion_glyph_roundtrip_test.rs`, `src/receiver_paren_test.rs`, `src/shaped_compare_test.rs`, `src/superscript_power_roundtrip_test.rs`, `src/type_check_emit_test.rs`
  - **G04 (`#5041`, `5`):** `src/closure_body_emit_test.rs`, `src/pattern_test.rs`, `src/stmt_test.rs`, `src/variant_emit_test.rs`, `src/vertical_spacing_test.rs`
  - **G05 (`#5042`, `11`):** `src/carried_reduce_emit_test.rs`, `src/carried_reduce_lockstep_case_test.rs`, `src/fac_omnia_emit_test.rs`, `src/implied_range_emit_test.rs`, `src/itera_campi_emit_test.rs`, `src/itera_conversio_emit_test.rs`, `src/reducta_lockstep_case_test.rs`, `src/reduction_prelude_emit_test.rs`, `src/scan_binder_conversion_emit_test.rs`, `src/space_reduction_roundtrip_test.rs`, `src/thread_clause_emit_test.rs`
  - **G06 (`#5043`, `3`):** `src/annotation_test.rs`, `src/public_import_binding_test.rs`, `src/space_roundtrip_test.rs`
  - **G07 (`#5044`, `2`):** `src/trivia_test.rs`, `src/wrap_test.rs`

*(Check: `2 + 21 + 48 = 71`.)*

### 7.2 `crates/radix-format` (`60` files: `2` meta, `6` prod, `52` test)

- **Metadata / config — Excluded from port (`2`):**
  `crates/radix-format/Cargo.toml`, `crates/radix-format/hygiene.toml`
- **Production modules (`6`):**
  - **G07 (`#5044`):** `src/test_section.rs` (`1`)
  - **G08 (`#5045`):** `src/lib.rs`, `src/compile.rs` (inline-comment helpers also cross-referenced in G07), `src/meaning.rs`, `src/collision.rs`, `src/test_gate.rs` (test-facing helper module compiled in `src/`) (`5`)
- **Top-level `src/*_test.rs` modules (`14`):**
  - **G02 (`#5039`, `7`):** `src/imported_device_test.rs`, `src/imported_union_test.rs`, `src/imported_width_test.rs`, `src/map_fields_test.rs`, `src/provider_relative_import_test.rs`, `src/structured_point_axes_test.rs`, `src/text_bytes_view_test.rs`
  - **G05 (`#5042`, `1`):** `src/for_destructure_roundtrip_test.rs`
  - **G06 (`#5043`, `2`):** `src/space_refine_fingerprint_test.rs`, `src/standalone_kernel_format_test.rs`
  - **G07 (`#5044`, `1`):** `src/test_section_test.rs`
  - **G08 (`#5045`, `3`):** `src/canonical_style_test.rs`, `src/compact_style_test.rs`, `src/meaning_test.rs`
- **`src/reemit_tests/` modules (`30`: `1` `mod.rs` + `29` `*_test.rs`):**
  - **Test module index (`1`):** `src/reemit_tests/mod.rs` (G08)
  - **G04 (`#5041`, `7`):** `src/reemit_tests/cape_roundtrip_test.rs`, `src/reemit_tests/compile_time_local_roundtrip_test.rs`, `src/reemit_tests/conditional_roundtrip_test.rs`, `src/reemit_tests/praefixum_implied_range_reemission_test.rs`, `src/reemit_tests/praefixum_local_test.rs`, `src/reemit_tests/return_thread_roundtrip_test.rs`, `src/reemit_tests/via_hint_test.rs`
  - **G05 (`#5042`, `2`):** `src/reemit_tests/carried_reduce_refusal_test.rs`, `src/reemit_tests/indexed_apud_emit_test.rs`
  - **G06 (`#5043`, `12`):** `src/reemit_tests/ad_annotation_roundtrip_test.rs`, `src/reemit_tests/capacity_roundtrip_test.rs`, `src/reemit_tests/field_modifier_roundtrip_test.rs`, `src/reemit_tests/import_target_reemit_test.rs`, `src/reemit_tests/inferred_set_cell_test.rs`, `src/reemit_tests/member_visibility_roundtrip_test.rs`, `src/reemit_tests/module_constant_roundtrip_test.rs`, `src/reemit_tests/ranged_list_roundtrip_test.rs`, `src/reemit_tests/ranged_policy_roundtrip_test.rs`, `src/reemit_tests/region_roundtrip_test.rs`, `src/reemit_tests/schema_test.rs`, `src/reemit_tests/vector_width_roundtrip_test.rs`
  - **G08 (`#5045`, `8`):** `src/reemit_tests/canonical_test.rs`, `src/reemit_tests/convert_collision_test.rs`, `src/reemit_tests/corpus_reemit_gate_test.rs`, `src/reemit_tests/driver_reemit_test.rs`, `src/reemit_tests/locale_fanout_test.rs`, `src/reemit_tests/locale_roundtrip_regression_test.rs`, `src/reemit_tests/lossless_reemit_test.rs`, `src/reemit_tests/reemit_fidelity_test.rs`
- **Integration `tests/*.rs` modules (`8`):**
  - **G01 (`#5038`, `1`):** `tests/tacet_literal_roundtrip_test.rs`
  - **G04 (`#5041`, `3`):** `tests/common_style_test.rs`, `tests/open_and_direct_call_test.rs`, `tests/targeted_control_surface_test.rs`
  - **G07 (`#5044`, `1`):** `tests/faber_render_trivia.rs`
  - **G08 (`#5045`, `3`):** `tests/fhir_locale_roundtrip.rs`, `tests/format_norma_invariants_test.rs`, `tests/preserve_surface.rs`

*(Check: `2 + 6 + 14 + 30 + 8 = 60`. Combined total: `71 + 60 = 131`.)*
