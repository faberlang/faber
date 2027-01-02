# Native Frontend B6 · Rust Behavior Inventory for Input, Diagnostics, Locale, and Scanning

- **Issue:** `faberlang/faber#5264` (Phase B of `#23`, under `#4989`)
- **Recorded `origin/main` SHA:** `3a46992891900a471f843ea20212d8cf8df988e2`
- **Pinned A6 baseline SHA (immutable):** `b1b97ed8c5d1377fdfcd2a953d422cb807ca735f` (`2,344` `corpus/reference` cases: `1,460` `emitted`, `884` `expected_reject`; `2,089` `en`, `255` `la`; `8` with `+++ faber test`, `4` test-only)
- **Status:** Inventory only. No production freeze, no compiler edits, no executed parity claims, no changes to A6 denominator or Phase A report.
- **Owning downstream leaves:** `#5007` (C3), `#5008` (C4), `#5009` (C5), `#5010` (C6), `#5012` (D1), `#5013` (D2), plus bounded follow-ups named below.

## Join Keys & Scope Rules

- Join B4 observations to this inventory by `(owner_leaf, rust_path, symbol_or_group, case_id)`.
- Primary tracked scope (`git ls-files` at `3a46992891900a471f843ea20212d8cf8df988e2`): **`62` tracked files** across `crates/radix-diagnostics` (`17`), `crates/radix-semantic-catalog` (`6`), `crates/radix-locale` (`7`), `crates/radix-lexer` (`29`), `crates/radix-module/src/driver/file_frontmatter.rs` (`1`), `crates/radix-module/src/driver/frontmatter.rs` (`1`), and `locale/registry.toml` (`1`).
- Companion tests inspected for evidence outside the primary 62-file list: **`8` frontmatter test files** (`crates/radix-module/src/driver/file_frontmatter_test.rs`, `frontmatter_license_test.rs`, `frontmatter_literal_test.rs`, `frontmatter_locale_test.rs`, `frontmatter_registry_test.rs`, `frontmatter_signing_vectors_test.rs`, `frontmatter_test.rs`, `crates/radix-module/tests/frontmatter_signature_test.rs`).
- Companion context inspected for caller/pack accuracy (not owned for porting here): `crates/radix-module/src/driver/source.rs`, `crates/radix-module/src/driver/mod.rs`, `crates/radix-module/src/diagnostics/{convert,render}.rs`, `crates/faber-package/src/package/embedded_locale.rs`, `crates/faber-package/build.rs`, `crates/radix-program-core/src/source_files.rs`, `locale/{en,la}/pack.toml`, `native/norma/locale/*/pack.toml`.
- Evidence status uses two distinct labels:
  - **Unobserved:** Implemented in Rust and supported, but absent from A6 `corpus/reference` (may have Rust unit tests or require supplemental cases).
  - **Unsupported:** Intentionally refused, retired, or not part of the authored-form contract.

## Summary Counts

| Crate / Area | Tracked Files | Prod `.rs` | Test `.rs` | Meta / Build / TOML | Behavior Groups |
| --- | ---: | ---: | ---: | ---: | --- |
| `crates/radix-diagnostics` | 17 | 9 | 6 | 2 | G1–G6 |
| `crates/radix-semantic-catalog` | 6 | 4 | 0 | 2 | G7–G8 |
| `crates/radix-locale` | 7 | 2 | 2 | 3 | G9–G13 |
| `crates/radix-lexer` | 29 | 12 | 15 | 2 | G14–G21 |
| `crates/radix-module/src/driver/{file_frontmatter,frontmatter}.rs` | 2 | 2 | 0 (8 companion) | 0 | G22–G24 |
| `locale/registry.toml` | 1 | 0 | 0 | 1 | G11 |
| **Total (primary scope)** | **62** | **29** | **23** | **10** | **24 groups** |

## Catalog Identity vs. Localized Rendering Boundary

This boundary is strict and must stay separated in the native port (`#5007` vs. `#5009` and follow-up rendering leaves):

| Concern | Authoritative Rust Location | Contract | Owning Leaf |
| --- | --- | --- | --- |
| **Catalog identity & registry** | `crates/radix-diagnostics/src/registry.rs` (`DiagnosticId`, `DIAGNOSTIC_CODES`, `RETIRED_DIAGNOSTIC_CODES`, `DEPRECATION_SPECS`), `diagnostic.rs` (`Diagnostic`, `DiagnosticArg`, `Severity`, `DiagnosticPhase`, `LexErrorKind`, `ParseErrorKind`, `SemanticErrorKind`, `WarningKind`, `PhaseErrorKind`), `span.rs` (`Span`) | `2,148` active codes (`2,061` Error, `75` Warning, `12` Info) and `17` retired codes. Flat `[EWI]nnnn` identity is independent of locale, prose, and `DiagnosticPhase`. `Diagnostic::diagnostic_identity(code, _args)` returns `code` verbatim without localization. | `#5007` (C3) |
| **Legacy phase-catalog identity** | `crates/radix-semantic-catalog/src/catalog_syntax.rs` (`LEX_ERROR_KINDS`, `PARSE_ERROR_KINDS`, `lex_spec`, `parse_spec`), `catalog_semantic.rs` (`SEMANTIC_ERROR_KINDS`, `WARNING_KINDS`, `PERFORMANCE_WARNINGS`, `semantic_spec`), `lib.rs` (`all_diagnostic_specs`) | Maps typed error kinds to stable `LEX`/`PARSE`/`SEM`/`WARN` codes (used by `convert_from_lex_error` and by Phase A's `outcome.rs` phase table). | `#5007` (C3) |
| **Localized template rendering** | `crates/radix-locale/src/lib.rs` (`LocalePack::render_diagnostic_text`, `render_template`, `placeholder_value`, `template_placeholder_spelling`), `crates/radix-module/src/diagnostics/render.rs` | Substitutes `{name}`, `{?name\|prefix\|suffix}`, `{{` literal brace, legacy `promissum`/`cursor` compatibility keys on non-`en`/`la` packs, `ComplexityBudgetExceeded` top-contributors formatting, and `ComptimeForbidden` `ad` keyword projection. Missing flat row on a flat-code pack yields `"[locale pack missing row: {flat_code}]"`. | Bounded follow-up (after `#5007` + `#5009`) |
| **Packless plain-text rendering** | `crates/radix-diagnostics/src/render_plain.rs` (`render_plain`, `render_plain_with_interactive`, `retains_packless_prose`), `crates/radix-semantic-catalog/src/catalog_syntax.rs` (`lex_message`, `parse_message`, `parse_help`, `parse_help_for_id`), `catalog_semantic.rs` (`semantic_help`) | Packless text renderer with bidi/control sanitization (`U+XXXX`) and optional interactive bidi isolation (`U+2068`/`U+2069`). Retains prose only for uncoded, non-flat/envelope `Codegen`, or envelope `PKG` diagnostics. | Bounded follow-up (rendering/CLI) |
| **Shared legacy spec metadata** | `crates/radix-diagnostics/src/spec.rs` (`LOCALE002`–`LOCALE005`, `WARN043`–`WARN044`, `PKG001`, `GAS001`, `INFO001`, `ENGINE001`–`ENGINE002`) | Carries `#![allow(dead_code)]`; static fallback codes and generic English help only. | `#5007` (C3) for identity codes; rendering follow-up for help prose |

## Behavior Groups

### 1. Diagnostics Foundation (`crates/radix-diagnostics` → `#5007` C3 & follow-ups)

#### G1 · Span, Source Context, and Multibyte Offset Safety
- **Paths & symbols:** `crates/radix-diagnostics/src/span.rs` (`Span::{new, merge, len, is_empty}`); `crates/radix-diagnostics/src/diagnostic.rs` (`nearest_char_boundary`, `offset_to_line`, `get_line_at_offset`, `MAX_SOURCE_LINE_CHARS`, `Diagnostic::with_source_context`, `display_location`); tests `src/lib_test.rs`, `src/diagnostic_test.rs`.
- **Observable decision / invariant:**
  - `Span` is half-open `u32` byte range (`start <= end`, checked only by `debug_assert!` in `Span::new`; public fields and serde bypass). `Default` is `0..0`.
  - `nearest_char_boundary(source, offset)` clamps `offset` to `source.len()` and steps backward while `!source.is_char_boundary(offset)`. Never panics for oversized or interior-UTF-8 byte offsets.
  - `offset_to_line` counts preceding LF bytes (CR alone ignored), returns `1` on empty input, saturates at `u32::MAX`, and maps EOF after trailing `\n` to the final physical line (not an extra blank line).
  - `get_line_at_offset` returns empty string at EOF after trailing `\n` (intentional divergence from `offset_to_line`!), retains `\r` in CRLF, and clips at `MAX_SOURCE_LINE_CHARS = 400` Unicode scalars with trailing `…` without splitting UTF-8.
  - `display_location` prefers `file:line`, falling back to `file:start_byte` with no byte suffix distinguishing them.
- **Evidence:** Rust tests `span_merge_covers_both`, `offset_to_line_is_one_based_and_advances_after_newline`, `offset_to_line_clamps_past_eof_to_physical_length`, `get_line_at_offset_returns_whole_short_line_unclipped`, `get_line_at_offset_clips_multi_megabyte_line_at_documented_cap`, `source_context_line_never_exceeds_physical_source_length`.
- **Missing evidence:** **Unobserved** in A6: interior-UTF-8 byte offset clamping and `offset > source.len()` in `with_source_context`; trailing-LF divergence between `offset_to_line` and `get_line_at_offset`. Add co-located data-only tests in `#5007`.
- **Destination leaf:** `#5007` (C3).
- **Production callers:** `crates/radix-module/src/diagnostics/convert.rs` (all `convert_from_*`), `crates/radix-parser`, `crates/radix-semantic-*`, `crates/radix-format`, `crates/radix-services`, `crates/faber-device-runtime`, `crates/faber-emitter-protocol`. Total: `266` prod files reference `radix_diagnostics`.
- **Smallest switchable unit / retirement blocker:** `Span` + offset helpers can be mirrored independently in `native/radix-diagnostics/src/span.fab`, but Rust cannot retire until all 266 prod consumers (parser, semantic, MIR, codegen, device, CLI) move.

#### G2 · Diagnostic Record, Phase Taxonomies, Named Args, and Envelope Refinement
- **Paths & symbols:** `crates/radix-diagnostics/src/diagnostic.rs` (`Diagnostic`, `DiagnosticArg`, `Severity`, `DiagnosticPhase`, `LexErrorKind`, `ParseErrorKind`, `WarningKind`, `SemanticErrorKind`, `SemanticErrorKind::is_permissive_check_downgrade`, `PhaseErrorKind`, `Diagnostic::{new, from_id, from_id_bridged, from_id_bridged_with_message, error, warning, with_*, io_error, codegen_error, refine_envelope_id, effective_code, lookup_key, display_label, is_error, issue}`, `parse_arg_value`, `diagnostic_identity`, `io_artifact`, `refine_codegen_envelope_reason`, `PACKAGE_ENVELOPE_REASONS`, `refine_package_envelope_reason`); `crates/radix-diagnostics/src/lib.rs` (`swift_air_lane_not_yet`); tests `src/diagnostic_test.rs`, `src/registry_test.rs`.
- **Observable decision / invariant:**
  - Builders do **not** validate catalog membership, arg uniqueness, or agreement between `severity`, `phase`, `code`, and `error_kind`.
  - Duplicate `DiagnosticArg` names are allowed; `issue()` and `parse_arg_value()` return the **first** match (empty string counts as present).
  - `with_args` / `with_arg("issue", ...)` runs `refine_envelope_id()`, which promotes specific `OperandTypesInvalid`, `CodegenSourceReemissionFailed` (`E0002`), and `PackageBuildFailed` (`E0470`) envelope issues to registered flat IDs (removing `"issue"` on exact match, falling back to `CodegenUnsupportedNotYet` / `PackageFeatureNotYet` on `*_not_yet`).
  - `Diagnostic::io_error` emits uncoded `DiagnosticPhase::Io` error classifying artifact by basename (`faber.toml` → `manifest`, `pack.toml` → `locale pack`, `.fab`/`.proba` → `source file`, else `file`) and omitting the full path from prose.
  - `is_permissive_check_downgrade` returns `true` only for `VariableUndefined`, `TypeUndefined`, `FunctionUndefined`, `MemberUndefined`, `ImportAbsent`.
  - `swift_air_lane_not_yet` matches `E1667` with `lane = "air"` and `target = "swift"`.
- **Evidence:** A6 `884` `expected_reject` records (English `740`, Latin `144`), e.g. `reject/functio/inline-comment-unfinished-expression-reject.fab` (`E0085`), `reject/wrong-locale-keyword/functio-en.fab` (`E0411`); Rust tests `io_error_keeps_file_context_without_rendering_path_in_message`, `io_error_names_the_artifact_kind_for_each_file_class`, `swift_air_lane_gap_requires_exact_identity_and_arguments`, `bridged_constructors_and_envelope_refinement_emit_flat_ids`, `diagnostic_builder_attaches_code_and_span`.
- **Missing evidence:** **Unobserved** in A6: duplicate `DiagnosticArg` first-match precedence, `with_bridged_id` stripping legacy `"issue"`, `io_error` artifact classification branches, and changed-argument mismatch check (explicitly tested in `#5007` + `#5011`). **Unsupported:** arbitrary unvalidated codes in strict B1 encoding.
- **Destination leaf:** `#5007` (C3) for core record, enums, and lex/parse identities; backend/package envelope refinement tables stay with their owning phases / bounded follow-up.
- **Production callers:** Same broad fan-out (`266` prod files); `crates/radix-module/src/diagnostics/convert.rs`, `crates/faber-corpus/src/native_roundtrip/outcome.rs`.
- **Smallest switchable unit / retirement blocker:** Data model (`diagnostic.fab`) is independently testable against B1 records; Rust retirement blocked by all non-migrated producers.

#### G3 · Central Flat Code Registry, Groups, and Deprecation Lifecycle
- **Paths & symbols:** `crates/radix-diagnostics/src/registry.rs` (`DiagnosticEntry`, `DiagnosticId`, `DIAGNOSTIC_CODES`, `RETIRED_DIAGNOSTIC_CODES`, `DEPRECATION_SPECS`, `lookup_by_code`, `is_flat_diagnostic_code`, `is_retired_code`, `diagnostics_in_group`); `crates/radix-diagnostics/src/deprecation.rs` (`DiagnosticGroups`, `DeprecationCategory`, `MigrationId`, `MIGRATION_*`, `DeprecationOutcome`, `DeprecationLifecycle`, `DeprecationSpec`, `deprecation_outcome`, `deprecation_lifecycle`); `crates/radix-diagnostics/src/edition.rs` (`Edition`, `EditionParseError`); tests `src/registry_test.rs`, `src/deprecation_test.rs`, `src/edition_test.rs`.
- **Observable decision / invariant:**
  - `2,148` active codes (`2,061` Error, `75` Warning, `12` Info) sorted strictly by ASCII `[EWI]nnnn` for binary search; `17` retired codes never reused; gapless per prefix.
  - `Edition` total order: `Balbus (0) < Hyginus (1)`; exact lowercase parsing (`from_str` rejects years, uppercase, whitespace).
  - `DeprecationSpec` drives `Info` (suppressible) before `retired` and unsuppressible `Error` at `edition >= retired`; `Purged` when `edition >= purged`. `6` entries currently in `DEPRECATION_SPECS` (`ImportBindingRetired`, `IoFormDeprecated`, `LocaleSpellingDeprecated`, `DeprecatedApiUse`, `RadixAnnotationDeprecated`, `KernelAnnotationHeadRetired`).
  - `DiagnosticGroups` bitset: `DEPRECATED`, `FUTURE_INCOMPAT`, `PERF`, `STYLE`, `ALL` (wildcard matches all non-error entries).
- **Evidence:** Rust tests `every_entry_has_valid_code_format_matching_severity_and_sorted_order`, `active_and_retired_codes_are_disjoint_and_gapless_per_prefix`, `lookup_and_id_accessors_round_trip_for_every_entry`, `diagnostic_groups_bitset_operations_and_parsing`, `deprecation_outcome_and_lifecycle_cover_active_deprecated_retired_and_purged`, `edition_order_and_progression_are_consistent`, `edition_parse_rejects_years_uppercase_and_unknown_names`.
- **Missing evidence:** **Unobserved** in A6: `Hyginus`-edition hard-retirement transitions for `DEPRECATION_SPECS`, `Purged` state (no live code currently sets `purged: Some(...)`), and `is_flat_diagnostic_code` boundary rejections (`"E0000"`, length != 5).
- **Destination leaf:** `#5007` (C3) for lex/parse subset + `Edition` identity; full 2,148-code registry populates incrementally with each owning pass.
- **Production callers:** `crates/radix-module/src/diagnostics/`, `crates/radix-lexer/src/glyphs.rs`, `crates/radix-locale/src/lib.rs`, `scripta/check-diagnostic-registry.py`.
- **Smallest switchable unit / retirement blocker:** Per-code entries added incrementally; `registry.rs` cannot retire until Stage-1 Rust tools and `scripta/` gates migrate.

#### G4 · Shared Legacy Spec Metadata (`spec.rs`)
- **Paths & symbols:** `crates/radix-diagnostics/src/spec.rs` (`DiagnosticSpec`, `locale_suggestion_spec`, `locale_unknown_spec`, `mixed_script_identifier_spec`, `locale_spelling_deprecated_spec`, `deprecated_api_use_spec`, `radix_annotation_deprecated_spec`, `package_diagnostic_spec`, `generic_air_specialization_spec`, `serialized_by_backend_spec`, `host_interpreter_spec`, `lane_interpreter_spec`).
- **Observable decision / invariant:** Static code + optional generic English help pairs (`LOCALE002`–`005`, `WARN043`–`044`, `PKG001`, `GAS001`, `INFO001`, `ENGINE001`–`002`). `#![allow(dead_code)]` marks migration leftovers; some remain re-exported through `radix-semantic-catalog::all_diagnostic_specs`.
- **Evidence:** Re-exported in `crates/radix-semantic-catalog/src/lib.rs` (note: `locale_spelling_deprecated_spec`, `deprecated_api_use_spec`, `radix_annotation_deprecated_spec` are **omitted** from `all_diagnostic_specs()`).
- **Missing evidence:** **Unobserved** gap/drift: verify whether `LOCALE005`/`WARN043`/`WARN044` omission from `all_diagnostic_specs()` is intentional (legacy codes superseded by flat `I0008`–`I0010`).
- **Destination leaf:** Bounded follow-up under `#4990` / `#5007` (do not blindly port dead legacy specs).
- **Production callers:** `crates/radix-semantic-catalog/src/{lib,catalog}.rs`, `crates/radix-module/src/diagnostics/convert.rs`.
- **Smallest switchable unit / retirement blocker:** Retire once flat `[EWI]nnnn` codes replace all remaining `LOCALE`/`PKG`/`GAS`/`INFO`/`ENGINE` string lookups.

#### G5 · Structured Source Fixes & Safe Splicing (`fix.rs`)
- **Paths & symbols:** `crates/radix-diagnostics/src/fix.rs` (`FixApplicability`, `TextEdit`, `FixValidationError`, `DiagnosticFix`, `validate_edits`, `validate_edits_against`, `apply_edits`); test `src/fix_test.rs`.
- **Observable decision / invariant:** Atomic byte-range edit validation and splicing. Rejects `Empty`, `ReversedSpan`, `OverlappingEdits` (including identical `start` offsets), `OutOfBounds`, and **`NonCharBoundary`** (interior multibyte UTF-8 scalar). Admits adjacent edits (`first.end == second.start` with `first.start < second.start`) and unsorted inputs. Fails closed without partial mutation.
- **Evidence:** Rust tests (9): `single_edit_applies_replacement_in_place`, `unsorted_disjoint_edits_apply_in_ascending_byte_order`, `adjacent_edits_and_trailing_insertion_are_admitted`, `deletion_and_insertion_edits_work`, `empty_edit_list_is_rejected`, `reversed_span_is_rejected`, `overlapping_and_same_offset_edits_are_rejected`, `out_of_bounds_and_non_utf8_boundary_edits_are_rejected`, `diagnostic_builder_attaches_and_replaces_fixes`.
- **Missing evidence:** **Unobserved** in A6: A6 does not execute `faber migrate --write` or validate `TextEdit` splicing.
- **Destination leaf:** Bounded follow-up (migration/tooling fix-it application; `#5007` only needs the data carrier if fixes travel in diagnostics).
- **Production callers:** `crates/radix-lexer/src/glyphs.rs` (`LexAdvisory::fix`), `crates/radix-module/src/diagnostics/convert.rs`, `faber migrate`.
- **Smallest switchable unit / retirement blocker:** Pure helper module; no lexer/parser blocking caller for the splicing logic itself.

#### G6 · Packless Plain-Text Rendering (`render_plain.rs`)
- **Paths & symbols:** `crates/radix-diagnostics/src/render_plain.rs` (`render_plain`, `render_plain_with_interactive`, `retains_packless_prose`, `severity_name`, `plain_header`, `display_snippet`, `sanitize_snippet_text`, `sanitize_diagnostic_text`, `is_bidi_control`).
- **Observable decision / invariant:** Renders `Diagnostic` without `LocalePack`/`ariadne`. Escapes control and bidi characters in snippets as `U+XXXX` (message/help escape bidi only, preserving newlines/tabs). Wraps snippet in `U+2068`/`U+2069` isolates when `interactive = true`. Retains base prose only when `effective_code` is `None`, non-flat/envelope `Codegen`, or envelope `PKG` (`PackageBuildFailed`, `PackageFeatureNotYet`, `DeviceDescriptorInvalid`).
- **Evidence:** No dedicated `render_plain_test.rs` in `crates/radix-diagnostics/src/`; matched indirectly by `crates/radix-module/src/diagnostics/render_test.rs`.
- **Missing evidence:** **Unobserved** in `radix-diagnostics` unit tests and A6 (A6 records structured records, not rendered terminal text).
- **Destination leaf:** Bounded follow-up (CLI/rendering outside `#5007` data contract).
- **Production callers:** `crates/radix-module/src/diagnostics/render.rs`, `crates/faber-emitter-protocol`.
- **Smallest switchable unit / retirement blocker:** Standalone formatter over `Diagnostic`; blocked only by CLI/protocol consumers.

### 2. Phase Diagnostic Catalogs (`crates/radix-semantic-catalog` → `#5007` C3 & follow-ups)

#### G7 · Syntax & Semantic Code Maps (`catalog_syntax.rs`, `catalog_semantic.rs`, `catalog.rs`, `lib.rs`)
- **Paths & symbols:** `crates/radix-semantic-catalog/src/lib.rs` (`all_diagnostic_specs`); `src/catalog.rs` (`arg_value`, `quote_arg`, re-export `DiagnosticSpec`, `locale_suggestion_spec`); `src/catalog_syntax.rs` (`LEX_ERROR_KINDS`, `PARSE_ERROR_KINDS`, `lex_spec`, `parse_spec`); `src/catalog_semantic.rs` (`SEMANTIC_ERROR_KINDS`, `WARNING_KINDS`, `PERFORMANCE_WARNINGS`, `semantic_spec`).
- **Observable decision / invariant:**
  - Maps `6` `LexErrorKind` variants → `LEX001`–`004`, `LEX006`–`007` (`LEX005` gap preserved).
  - Maps `33` `ParseErrorKind` variants → `PARSE000` (lexer bridge), `PARSE001`–`002`, `PARSE010`–`019`, `PARSE020`–`027`, `PARSE030`–`036`, `PARSE040`–`042`, `PARSE050`, `PARSE060`.
  - Maps `48` non-warning `SemanticErrorKind` variants → `SEM*`, `49` `WarningKind` variants → `WARN*`, plus `5` `PERFORMANCE_WARNINGS` scoped to device-intent code.
  - Exhaustive matches guarantee dispatch coverage, **not** inventory slice completeness (`LEX_ERROR_KINDS`, `PARSE_ERROR_KINDS`, `SEMANTIC_ERROR_KINDS`, `WARNING_KINDS`).
  - `arg_value`/`quote_arg` use exact-name, first-match lookup with no escaping or sanitization.
- **Evidence:** Directly consumed by Phase A `crates/faber-corpus/src/native_roundtrip/outcome.rs` (lines 784–788) to derive authoritative `PhaseFamily` for all `884` A6 `expected_reject` cases; tested in `crates/radix-module/src/diagnostics/catalog_test.rs`.
- **Missing evidence:** **Unobserved** in `radix-semantic-catalog` itself (zero unit test files inside the crate; relies on `radix-module::diagnostics::catalog_test.rs`).
- **Destination leaf:** `#5007` (C3) for `LEX`/`PARSE` maps; `#5007` + owning pass leaves for `SEM`/`WARN`.
- **Production callers:** `crates/radix-semantic-core/src/lib.rs`, `crates/radix-semantic/src/lib.rs`, `crates/radix-module/src/diagnostics/convert.rs`, `crates/faber-corpus/src/native_roundtrip/outcome.rs`.
- **Smallest switchable unit / retirement blocker:** Phase A's `outcome.rs` and `convert.rs` share these tables; do not retire until flat `[EWI]nnnn` phase tables replace legacy `LEX`/`PARSE`/`SEM`/`WARN` codes.

#### G8 · Direct English Message & Help Rendering (`catalog_syntax.rs`, `catalog_semantic.rs`)
- **Paths & symbols:** `crates/radix-semantic-catalog/src/catalog_syntax.rs` (`lex_message`, `parse_message`, `parse_help_for_id`, `parse_help`, `keyword_or_english`, and per-category helpers); `src/catalog_semantic.rs` (`AIR_PURITY_HELP`, `semantic_help`, and per-category helpers).
- **Observable decision / invariant:** Direct English prose fallback independent of `LocalePack`. Key invariants: `ParseErrorKind::LexError` always returns `None` (never reconstructs `LexErrorKind` from Debug text); `ParameterInvalid` returns `None`; `StatementInvalid`/`PatternInvalid` return `None` for unknown `issue` instead of falling back to issue-less prose; `parse_help_for_id` bridges `IsValueLiteralNamesEquality` → `est_value_literal_names_equality` when `issue` is absent.
- **Evidence:** Indirectly covered by `crates/radix-module/src/diagnostics/catalog_test.rs` and `render_test.rs`.
- **Missing evidence:** **Unobserved** in A6 (A6 stores identity/args, not rendered English prose). Several `catalog_syntax` helpers (`invalid_parameter_message`, `invalid_parameter_help`) intentionally return `None` (unimplemented/stubbed).
- **Destination leaf:** Bounded follow-up (rendering/explain). Not part of `#5007` non-localized identity contract.
- **Production callers:** `crates/radix-module/src/diagnostics/` (re-exported via `radix-semantic` / `radix-semantic-core`).
- **Smallest switchable unit / retirement blocker:** Can remain Rust-side until packless/explain rendering migrates.

### 3. Reader Locale Packs & Registry (`crates/radix-locale`, `locale/registry.toml` → `#5009` C5 & follow-ups)

#### G9 · Policy-Word & Specialization Lookup (`radix-locale/src/lib.rs`)
- **Paths & symbols:** `crates/radix-locale/src/lib.rs` (`conversion_policy_word`, `reduction_policy_word`, `sort_policy_word`, `SpecializedOperatorPolicy`, `OperatorPolicySlot`, `SpecializedPolicyLookup`, `specialized_operator_policy`, `specialized_conversion_policy`).
- **Observable decision / invariant:** Resolves NFKC-normalized reader spellings via `pack.keyword_latin_key` to `ConversionPolicy`, `HirReductionOp`, or `HirSortDirection`. During specialization, also accepts canonical Latin keys (`summa`, `factum`, `maxima`, `minima`, `ascendens`, `descendens`) because typechecking canonicalizes witnesses before specialization. Unresolved holes yield `Unresolved`; unknown words yield `IncompatibleWord`.
- **Evidence:** Indirectly exercised by A6 generic policy cases, e.g. `corpus/reference/reject/conversion-policy-param/{en,la}/main.fab` and `corpus/reference/keyword/scan/scan-via-policy-en.fab`.
- **Missing evidence:** **Unobserved** in `radix-locale` unit tests: crossed-locale policy-word negative where an `en` pack sees a non-canonical `la` policy word outside the 4 canonical reduction / 2 sort witness keys.
- **Destination leaf:** `#5009` (C5) for forward word lookup; specialization callers belong to `#5035`/`#5036` (typecheck/specialize leaves).
- **Production callers:** `crates/radix-semantic-core`, `crates/radix-semantic-typecheck`, `crates/radix-program-core`.
- **Smallest switchable unit / retirement blocker:** `pack.keyword_latin_key` is switchable in C5; policy-word helpers depend on `radix-hir` / `radix-types` enums.

#### G10 · `LocalePack` Loading, Sharding, Inheritance, Validation, and `KeywordPack` Trait
- **Paths & symbols:** `crates/radix-locale/src/lib.rs` (`LOCALE_PACK_SCHEMA_VERSION = 2`, `LocalePack`, `LocalePackData`, `LocalePackMetadata`, `KeywordBinding`, `TypeBinding`, `IntrinsicBinding`, `LibraryMemberKey`, `DeprecatedSpelling*`, `TypeBindingKind`, `FrameTypeKind`, `RelationalTypeKind`, `LlmArtifacts`, `LocalePackIssue`, `LocalePackLoadError`, `LocalePack::{from_toml_str, from_toml_path, from_local_toml_path, keyword_token_kind, keyword_latin_key, keyword_suggestion, type_binding_kind, type_latin_key, has_latin_fallback, keyword_surface, contextual_keyword_surface, contextual_keyword_aliases, type_surface, keyword_fallbacks, type_fallbacks, library_member_*, defines_library_identity, from_library_members_str, from_library_members_path, merge_library_members_from, deprecated_*, intrinsic_surface, intrinsic_canonical, sermo_view_method_canonical, fallback_count}`, `KeywordSurface`, `latin_locale_pack`, `latin_type_surface`, `validate_locale_pack`, `validate_library_member_pack`, `merge_inherited_pack`, `merge_diagnostic_shards`, `read_diagnostic_shard`, `suggestion_key`, `format_locale_pack_load_error`, `type_binding_kind_for_key`, `impl radix_lexer::KeywordPack for LocalePack`); tests `src/locale_suggestion_test.rs`, `src/locale_diagnostics_test.rs`.
- **Observable decision / invariant:**
  - `schema_version = 2` required (omitted defaults to `2`; others fail with `UnsupportedSchemaVersion`).
  - Directory packs (`<id>/pack.toml`) automatically merge sorted `<id>/diagnostics/*.toml` shards (currently used by `locale/he/diagnostics/01..08-*.toml` and `locale/staging/ja/diagnostics/01-*.toml`). Duplicate codes across `pack.toml`/shards or unexpected top-level shard keys fail closed. Nested `[diagnostics.<CODE>.issues.*]` tables are rejected by the flat schema.
  - `inherits = "la"` declares fallback policy **without** loading/merging Latin rows. Non-`la` parents load recursively with canonicalized path cycle detection.
  - Exact lookup caches are NFKC-normalized at construction; public map mutation does **not** refresh caches.
  - `defines_library_identity`: a non-`la` pack that declares any member row for an `InterfaceLibraryIdentity` is **total** for that library (unmapped members are not installed and undeclared canonical aliases are refused).
  - `keyword_suggestion`: exact accent/width-folded match (`suggestion_key`) only — **no** edit-distance guessing, retired declaration keywords (`static`/`generis`) and retired membership keywords (`between`/`within`/`inter`/`intra`) never suggested.
  - `KeywordPack` impl exposes only declared rows (no emit-side Latin fallback).
  - `from_toml_path` checks exemplar path existence before inheritance; `from_toml_str` and `from_library_members_*` do no filesystem exemplar checks.
  - **Uncalled/risk note:** `LocalePack::keyword_token_kind` is declared on `KeywordPack` but not called by `radix-lexer/src/scan.rs` (the scanner calls `keyword_latin_key` instead).
- **Evidence:** A6 `2,089` `en` + `255` `la` cases (e.g. `reject/wrong-locale-keyword/functio-en.fab`, `reject/wrong-locale-keyword/sit-en.fab`); Rust tests `bundled_reader_packs_validate` (validates all 14 installed packs), `nested_issues_table_is_rejected_by_flat_pack_schema`, `latin_scaffold_covers_registered_diagnostic_codes_and_fault_codes`, `accent_and_width_variants_suggest_the_keyword`, `typos_are_not_guessed`, `retired_declaration_keyword_is_never_suggested`, `retired_membership_keywords_are_never_suggested`, `duplicate_library_member_surface_is_rejected_in_owner_scope`, `formatted_load_error_names_its_validation_issues`.
- **Missing evidence:** **Unobserved** in A6: the `12` translated installed packs (`ar`, `de`, `es`, `fr`, `he`, `hi`, `pt-BR`, `ru`, `th-TH`, `vi`, `zh-Hans`, `zh-Hant`), shard merging (`he`), inheritance cycle rejection, `from_local_toml_path`, and `suggestion_key` on NFKC collision edge cases (raw-spelling validator does not catch two distinct raw spellings collapsing under NFKC).
- **Destination leaf:** `#5009` (C5) for sealed `en`/`la` pack loading, bidirectional lookup, and crossed-locale negative; translated packs, shards, validation suite, and `keyword_suggestion` are bounded follow-ups.
- **Production callers:** `crates/radix-module/src/driver/mod.rs` (`resolve_frontmatter_locale_pack`, `load_frontmatter_pack_from_root`, `default_code_pack`, `resolve_peeled_lex_pack`), `crates/faber-package/build.rs`, `crates/faber-package/src/package/embedded_locale.rs`, `crates/radix-program-core/src/source_files.rs` (`resolve_locale_pack`), `crates/radix-format`, `crates/radix-hir-faber`, `crates/faber-explain`, `crates/faber-clif-std`, `crates/faber-stdlib-bundle`.
- **Smallest switchable unit / retirement blocker:** C5 can supply `en` and `la` lookup independently of Rust; retiring `radix-locale` is blocked by all 14 installed packs, `faber-package/build.rs`, `faber-explain`, and `radix-hir-faber`.

#### G11 · Installed Locale Registry, Norma Pack Lookup, and Pack Selection Precedence
- **Paths & symbols:** `locale/registry.toml` (`schema_version = 1`, `14` entries); `crates/radix-locale/build.rs` (compile-time parser/validator emitting `INSTALLED_LOCALE_SPECS`); `crates/radix-locale/src/lib.rs` (`EMBEDDED_LOCALE_REGISTRY_TOML`, `LOCALE_REGISTRY_SCHEMA_VERSION`, `LocaleRole`, `LocaleRegistryEntry`, `LocaleRegistry::{all_ids, core_ids, translated_ids, non_latin_ids, detectable_ids, ebnf_ids}`, `load_locale_registry_from_str`, `InstalledLocaleSpec`, `installed_locale_registry`, `workspace_locale_root`, `workspace_locale_pack_path`, `library_locale_pack_path`, `load_library_locale_pack`, `merge_library_locale_packs`).
- **Observable decision / invariant:**
  - **Supported readers at production cutover (`14` installed packs, all `detectable = true`):**
    - Core (`2`): `en` (`render_ebnf = true`), `la` (`render_ebnf = false`).
    - Translated (`12`, all `render_ebnf = true`): `ar`, `de`, `es`, `fr`, `he`, `hi`, `pt-BR`, `ru`, `th-TH`, `vi`, `zh-Hans`, `zh-Hant`.
    - Staging (excluded from `locale/registry.toml`): `locale/staging/ja/pack.toml` (not installed, not detectable, not embedded).
  - **Norma lookup (`14` packs):** `native/norma/locale/<id>/pack.toml` exists for every one of the 14 installed IDs (`ar`, `de`, `en`, `es`, `fr`, `he`, `hi`, `la`, `pt-BR`, `ru`, `th-TH`, `vi`, `zh-Hans`, `zh-Hant`), loaded via `load_library_locale_pack` / `merge_library_locale_packs`.
  - **Locale selection precedence** (`crates/radix-module/src/driver/mod.rs:resolve_peeled_lex_pack`, `resolve_frontmatter_locale_pack`, `default_code_pack`; `crates/radix-program-core/src/source_files.rs:resolve_locale_pack`):
    1. Explicit session/CLI selection (`locale_pack_explicit == true`, even when `locale_pack == None` bare Latin) wins unconditionally — bypasses frontmatter `locale` validation!
    2. Frontmatter `locale` key: non-string → `NotAString` (`E0090`) / `frontmatter_locale_type`; empty or path-separator/`..`/`.` → `InvalidId` (`E0087`); symlink escaping `locale_root` → `OutsideRoot` (`E0091`); missing root with no loader → `NoRoot` (`E0089`); load failure → `LoadFailed` (`E0088`).
    3. Non-explicit session pack (`config.locale_pack`).
    4. Product default `DEFAULT_CODE_LOCALE_ID` (`"en"`). Fails with error if unloadable — never falls back silently to Latin.
  - **Root vs. embedded loader:** If `config.locale_root` contains `<id>/pack.toml`, it is authoritative (even if malformed). Otherwise falls back to `config.locale_pack_loader` (`faber_package::package::load_embedded_locale_pack`). Root loads are memoized per canonical path with `(mtime, len)` invalidation; failures are never cached.
  - **Stale comment drift noted (do not edit in this PR):** `locale/registry.toml` header comment cites `crates/faber/build.rs` for postcard embedding; actual embedder is `crates/faber-package/build.rs`.
- **Evidence:** Rust tests in `crates/radix-module/src/driver/frontmatter_locale_test.rs` (`compile_rejects_unknown_frontmatter_locale`, `compile_rejects_frontmatter_locale_without_locale_root`, `compile_rejects_frontmatter_locale_with_parent_traversal`, `compile_rejects_frontmatter_locale_empty`, `compile_rejects_frontmatter_locale_absolute_path`, `compile_rejects_frontmatter_locale_with_path_separator`, `compile_rejects_non_string_frontmatter_locale`, `root_pack_loads_refresh_when_the_pack_file_changes`, `select_detected_locale_prefers_highest_hits_and_breaks_ties_deterministically`) and `crates/radix-module/src/locale_test/library_test.rs` (Norma fragment checks). A6 covers `en` (`2,089`) and `la` (`255`) only.
- **Missing evidence:** **Unobserved** in A6: all `12` translated readers, `locale_pack_explicit = true` overriding invalid frontmatter `locale`, symlink-escape `OutsideRoot` (`E0091`), and `LOCALE002` auto-detection tie-breaking across packs.
- **Destination leaf:** `#5009` (C5) for `en`/`la` + Norma fragments; 12 translated readers + auto-detection + filesystem root memoization are bounded follow-ups before retiring `radix-locale`.
- **Production callers:** `crates/radix-module/src/driver/mod.rs`, `crates/radix-program-core/src/source_files.rs`, `crates/faber-package/build.rs`, `crates/faber-explain/src/{explain,explain_grammar}.rs`, `scripta/locale-pack-tool.py`, `scripta/verify-dev-kit`.
- **Smallest switchable unit / retirement blocker:** Cannot retire `locale/registry.toml` or `radix-locale/build.rs` until every consumer (`faber-package`, `faber-explain`, `scripta/`) reads a single shared source of truth.

#### G12 · Diagnostic Template Rendering & Postcard Image Codec (`radix-locale/src/lib.rs`)
- **Paths & symbols:** `crates/radix-locale/src/lib.rs` (`DiagnosticTemplate`, `RenderedDiagnosticText`, `TemplateField`, `DiagnosticTemplateRenderError`, `LocalePack::{render_diagnostic_text, render_template, render_template_placeholder, template_placeholder_spelling}`, `LOCALE_PACK_IMAGE_VERSION = 4`, `LocalePackImage`, `LocalePackImageError`, `LocalePack::{to_image, from_image, from_postcard}`); `crates/faber-package/src/package/embedded_locale.rs` (`load_embedded_locale_pack`, `EmbeddedLocaleError`).
- **Observable decision / invariant:**
  - Flat-code path skips template lookup for `CodegenUnsupportedNotYet`, `CodegenSourceReemissionFailed` (with `phase = Codegen` and `issue`), `PackageFeatureNotYet`, and `PackageBuildFailed` (with `issue`) so backend detail prose survives.
  - Missing flat template row on a pack that has any flat row yields `"{base} [locale pack missing row: {flat_code}]"`.
  - Postcard decoding checks `image_version == 4` first, then `metadata.schema_version == 2`, rebuilding caches via `rebuild_surfaces()`. **Important:** image reconstruction trusts row validity and does **not** re-run `validate_locale_pack`, inheritance, or exemplar checks.
- **Evidence:** Rust tests in `crates/faber-package/src/package/embedded_locale_test.rs` (roundtrip + stale `image_version`); `crates/radix-module/src/driver/frontmatter_locale_test.rs` (`locale_unknown_diagnostics_render_through_the_en_pack`).
- **Missing evidence:** **Unobserved** in A6 (no template rendering in A6). Unclosed `{`, missing required placeholder, legacy `promissum`/`cursor` compatibility keys, `ComplexityBudgetExceeded` top-contributors ranking, and `UnsupportedPackSchema` error branch lack A6 coverage.
- **Destination leaf:** Bounded follow-up (template rendering + embedded binary packaging). Not required by `#5007` (non-localized records) or `#5009` (lookup).
- **Production callers:** `crates/radix-module/src/diagnostics/render.rs`, `crates/faber-cli-core/src/test_command.rs`, `crates/faber-package/src/package/embedded_locale.rs`, `crates/faber-package/build.rs`.
- **Smallest switchable unit / retirement blocker:** Image format (`LOCALE_PACK_IMAGE_VERSION = 4`) is owned by `faber-package/build.rs`; keep Rust codec authoritative until packaging migrates.

#### G13 · Numeric Method-Twin Tables (`radix-locale/src/numeric_twins.rs`)
- **Paths & symbols:** `crates/radix-locale/src/numeric_twins.rs` (`BINARY_TWINS` [10], `UNARY_TWINS` [2], `IN_PLACE_BINARY_TWINS` [6], `IN_PLACE_UNARY_TWINS` [2], `binary_twin_name`, `unary_twin_name`, `in_place_binary_twin_name`, `in_place_unary_twin_name`).
- **Observable decision / invariant:** Maps `HirBinOp`/`HirUnOp` to canonical Latin `IntrinsicId` method keys shared between semantic normalization and Faber re-emission.
- **Evidence:** Indirectly covered by A6 arithmetic/method cases; no unit test file inside `radix-locale`.
- **Missing evidence:** **Unobserved** directly in `radix-locale` tests (confirm parity via B8/B10/B11).
- **Destination leaf:** Bounded follow-up alongside HIR normalization / emitter leaves (`#5029`/`#5040`), not `#5009`.
- **Production callers:** `crates/radix-hir-faber`, `crates/radix-semantic-core`.
- **Smallest switchable unit / retirement blocker:** Pure 72-line lookup table; retire with its `radix-hir-faber` / `radix-semantic-core` callers.

### 4. Lexer, Cursor, Interner, Keywords, and Literals (`crates/radix-lexer` → `#5010` C6, `#5012` D1, `#5013` D2)

#### G14 · Per-Unit Interner, Byte Cursor, and Token Vocabulary
- **Paths & symbols:** `crates/radix-lexer/src/cursor.rs` (`Cursor::{new, pos, peek, peek_next, advance, eat, eat_while, is_eof, slice}`, test-only `rest`); `crates/radix-lexer/src/scan.rs` (`Interner::{new, intern, intern_normalized, intern_raw, intern_exact, resolve, lookup, strings, to_string_table, from_strings, from_string_table}`); `crates/radix-lexer/src/token.rs` (`Token`, `Symbol(u32)`, `MathAtom`, `TokenKind` [`267` variants]); tests `src/cursor_test.rs`, `src/token_test.rs`, `tests/property_test.rs`.
- **Observable decision / invariant:**
  - `Cursor` advances by UTF-8 scalar width (`u32` byte offset); callers **must** keep source length `<= u32::MAX` (no runtime guard in `Cursor::new` or `lex`). `Cursor::slice` panics on reversed, out-of-bounds, or non-char-boundary offsets (debug assertions + Rust string indexing).
  - `Interner` deduplicates exact stored bytes in insertion order (`Vec<String>` + `FxHashMap<String, Symbol>`). `intern()` applies NFKC (identifiers); `intern_raw()` preserves exact bytes (literals/comments). Both share one map — an identifier and raw payload with identical stored bytes share a `Symbol`. `from_strings` silently deduplicates duplicates (compacting later indices). No global interner.
  - `resolve(sym)` panics on out-of-bounds and **does not detect** a foreign table's in-range handle.
- **Evidence:** Rust tests `advance_tracks_utf8_byte_offsets`, `lookahead_does_not_advance_cursor`, `slice_and_rest_use_cursor_positions`, `eat_while_consumes_matching_prefix_only`, `span_merge_covers_both_inputs`, `math_atoms_lex_as_their_own_tokens`, `lexer_produces_well_formed_token_stream`, `edge_case_inputs_do_not_panic`; A6 exercises Unicode tokens across `2,344` files.
- **Missing evidence:** **Unobserved** in A6: cross-unit symbol isolation (two successive files must not resolve each other's IDs), empty input / one-past-end boundary check, and `u32::MAX` guard (unsupported/unchecked in `Cursor`). Note: `Cursor::rest` is test-only (`#[cfg(test)]`).
- **Destination leaf:** `#5010` (C6).
- **Production callers:** `579` prod files import `radix_lexer` (broadest dependency in the frontend).
- **Smallest switchable unit / retirement blocker:** `symbol.fab`, `cursor.fab`, `token.fab` are independently switchable as C6 library API for `#5022`; retiring Rust `token.rs`/`Interner` waits on the entire compiler pipeline.

#### G15 · Public Lexer Entry Points & `KeywordPack` Boundary
- **Paths & symbols:** `crates/radix-lexer/src/lib.rs` (`RATIONAL_TYPE_KEY`, `RETIRED_VAR_WORDS`, `KeywordSurfaceMode`, `lex`, `LexOptions`, `lex_with_options`, `lex_with_locale_pack`, `MATH_PREFIX_KEYS` [17], `OUTPUT_STATEMENT_KEYS` [4], `ANNOTATION_FIELD_{RATIO,FINIS,FORMA,METHODUS}`, `KeywordPack`, `DeprecatedSpellingEntry`, `DeprecatedSpellingUseKind`, `DeprecatedSpellingUse`, `LexResult`, `LexError`, `LocaleSuggestion`, `MixedScriptAdvisory`).
- **Observable decision / invariant:**
  - `KeywordSurfaceMode::from_pack_id`: `None | Some("la")` → `RegistryDirect`; any other ID (including empty/unknown) → `PackAuthoritative`.
  - Every completed run appends `TokenKind::Eof`, even when `errors` is non-empty. `LexResult::success()` checks only `errors.is_empty()` (advisories never flip `success()`).
  - `lex()` does not strip frontmatter or enforce `u32::MAX`.
  - Side tables: `reader_keyword_latin_keys`, `reader_math_prefix_keys`, `reader_keyword_surfaces`, `reader_type_latin_keys`, `reader_type_surfaces`, `reader_deprecated_keywords`, `reader_deprecated_types`, `authored_int_spellings`.
- **Evidence:** All `2,344` A6 cases run through `lex_with_options` / `lex_with_locale_pack`.
- **Missing evidence:** **Unobserved** in A6: `KeywordSurfaceMode::PackAuthoritative` with an empty or unknown pack ID; `lex()` (no-pack) direct entry point (`git grep` shows only `radix-semantic/src/test_support.rs` calls unconfigured `lex` paths — production callers use `lex_with_locale_pack` [`28` sites] and `lex_with_options` [`29` sites]).
- **Destination leaf:** `#5012` (D1) & `#5009` (C5 for `KeywordPack`).
- **Production callers:** `crates/radix-format`, `crates/radix-ide`, `crates/faber-cli-core`, `crates/faber-package`, `crates/faber-corpus`, `crates/radix-module`.
- **Smallest switchable unit / retirement blocker:** `lex_with_options` is the real production seam; `lex` is mostly test/internal.

#### G16 · Keyword Registry & Cross-Locale Foreign Surface Tables
- **Paths & symbols:** `crates/radix-lexer/src/keywords.rs` (`KeywordScope`, `KeywordOwner`, `KeywordKind`, `KeywordId` [`241` variants], `KeywordSpec`, `KeywordGroupSpec`, `KEYWORD_GROUP_SPECS`, `KEYWORD_SPECS`, `keyword_specs`, `keyword_group_specs`, `lookup_keyword_spec`, `lookup_keyword_spec_by_id`, `keyword_token_kind`, `keyword_spelling_for_token`, `keyword_allowed_as_ident`, `is_retired_nan_value_spelling`, `FOREIGN_ANNOTATION_*_SURFACES`, `lookup_foreign_annotation_*`); `crates/radix-lexer/src/foreign_surfaces.rs` (`FOREIGN_KEYWORD_SURFACES`, `FOREIGN_TYPE_SURFACES`, `FOREIGN_IMPORT_FIELD_SURFACES`, `lookup_foreign_*_surfaces`, `retired_carrier_type_keyword`, `retired_int_type_word`); test `src/keywords_test.rs` (40 tests).
- **Observable decision / invariant:**
  - All keywords lex as `TokenKind::Ident` (never reserved keyword tokens); recorded Latin keys in `reader_keyword_latin_keys` let the parser claim grammar slots while keeping identifier payloads localized.
  - Tokenless contextual keywords (`pro`, reduction/sort/scan/policy words, `retro`, `thread`, `nonnumerus`) have `token_kind = None` and are resolved via `keyword_latin_key` or `RegistryDirect` parser fallback.
  - `foreign_surfaces.rs` (`2,985` lines) supports symmetric wrong-locale sealing diagnostics (`E0411`, `E0438`, `E0450`, `E0355`) across non-Latin packs.
- **Evidence:** A6 `reject/wrong-locale-keyword/functio-en.fab` (`E0411`), `reject/wrong-locale-keyword/sit-en.fab`; Rust tests in `keywords_test.rs` (`registry_texts_are_unique`, `every_registered_keyword_token_round_trips_through_registry`, `contextual_keywords_are_identifier_like_only_for_owners`, `retired_predicate_sic_and_prae_words_are_not_registry_rows`, etc.).
- **Missing evidence:** **Unobserved** in A6: foreign surface lookup for the `12` translated packs (only `en`/`la` appear in A6); `retired_carrier_type_keyword` / `retired_int_type_word` across non-`en`/`la` packs.
- **Destination leaf:** `#5012` (D1) for active keyword identity lookup; `foreign_surfaces.rs` wrong-locale sealing tables are a bounded follow-up (data generated/synced with `#5009` + parser).
- **Production callers:** `crates/radix-locale/src/lib.rs`, `crates/radix-parser`, `crates/radix-hir-faber`, `crates/radix-semantic-*`.
- **Smallest switchable unit / retirement blocker:** Active `KeywordId` / `KEYWORD_SPECS` can land in D1; `foreign_surfaces.rs` depends on all 12 translated packs.

#### G17 · Operators, Edition-Gated Deprecated Glyphs, Trivia, Comments, and Newlines
- **Paths & symbols:** `crates/radix-lexer/src/glyphs.rs` (`CanonicalGlyphToken`, `DeprecatedGlyphSpec`, `LexAdvisory`, `GlyphLexAction`, `DEPRECATED_GLYPHS` [7 entries: `·`, `⤒`, `⤓`, `ᵀ`, `≠`, `≤`, `≥`], `lookup_deprecated_glyph`, `lookup_retired_glyph_spec`, `classify_deprecated_glyph`, `OPERATOR_GLYPHS`); `crates/radix-lexer/src/scan.rs` (`INLINE_COMMENT_ISSUE`, `Lexer::{scan_token, scan_operator, emit_line_break, scan_line_break, scan_hash_comment, scan_slash, pipe_follows_expression, token_ends_expression}`); tests `src/glyphs_test.rs` (4), `src/scan_test.rs` (228 total; see G18–G20 too).
- **Observable decision / invariant:**
  - All `7` `DEPRECATED_GLYPHS` currently have `retired: Some(Edition::Balbus), purged: None` (emit `TokenKind::RetiredGlyph` in both `Balbus` and `Hyginus`; soft advisory path is ready for future `Hyginus`-retired glyphs; `Purged` path falls through to unexpected-char error).
  - Single-codepoint non-ASCII operators (`OPERATOR_GLYPHS`) scanned before identifiers; modifier letters `'⊺'`, `'ⅈ'`, `'π'` intercepted before NFKC; `'ᵀ'`, `'ᵗ'`, `'ⅈ'` split identifiers (`is_ident_continue` also excludes `'·'`).
  - ASCII operator recoveries: `&&` → `UnexpectedCharacter` + recovers as `et` word; `||` after expression → `UnexpectedCharacter` + recovers as `aut` word; `~` → `AsciiOperatorRetired` + recovers as `BitwiseNot`; `??` → `AsciiOperatorRetired` + recovers as `Coalesce`; `|` after `sit`/`varia`/`fixum` + ident → `AsciiOperatorRetired` + recovers as `Cup`.
  - Line breaks: `\n`, `\r`, and `\r\n` each emit one `TokenKind::Newline` and reset `line_has_code = false`.
  - `#` comments: `LineComment` when `!line_has_code`, `InlineLineComment` when `line_has_code` (parser reports `E0085`). Trailing whitespace trimmed from interned symbol, preserved in span.
  - C-style `//` and `/* */` emit `CStyleLineComment` (`E0082`), `CStyleBlockComment` (`E0081`), or `UnterminatedCStyleBlockComment` (`E0083`) + `TokenKind::Error`.
  - **Precedence invariant:** `previous_token_is_regex_type_word()` runs *before* C-style `//` check so `regex //` reports `EmptyRegexLiteral` (`E0062`), not a line comment.
- **Evidence:** A6 `reject/functio/inline-comment-unfinished-expression-reject.fab` (`E0085`), `reject/tensor/dot-glyph-retired-reject.fab` (`E0396`), `reject/tensor/dot-glyph-retired-unspaced-reject.fab` (`E0396`), `reject/bang-eq/neq-retired.fab` (`E0404`); Rust tests `simulated_edition_transition_emits_canonical_with_advisory_before_retired_and_tombstone_at_retired`, `purged_glyph_stops_emitting_tombstone_and_live_table_respects_purge_horizon`, `operator_glyphs_are_unique_active_non_ascii_tokens`, `rejects_c_style_line_comment`, `rejects_c_style_block_comment`, `rejects_unterminated_c_style_block_comment`.
- **Missing evidence:** **Unobserved** in A6: `GlyphLexAction::Canonical` pre-retirement advisory path (no live glyph currently has `edition < retired`), `GlyphLexAction::Purged` tombstone expiry, ASCII `&&`/`||`/`~`/`??` error-recovery tokens, and `\r`-only line break. **Unsupported:** C-style comments (`//`, `/* */`), retired glyphs (`·`, `⤒`, `⤓`, `ᵀ`, `≠`, `≤`, `≥`).
- **Destination leaf:** `#5012` (D1).
- **Production callers:** `crates/radix-parser`, `crates/radix-format`, `crates/radix-ide`, `crates/radix-module/src/diagnostics/convert.rs` (`convert_from_lex_advisory`).
- **Smallest switchable unit / retirement blocker:** `native/radix-lexer/src/scan.fab` switches cleanly once literal entry point (`#5013`) is paired behind the same `lex_with_options` facade.

#### G18 · Identifiers, Normalization, Mixed-Script Advisories, Homoglyphs, Bidi, and Confusables
- **Paths & symbols:** `crates/radix-lexer/src/scan.rs` (`HOMOGLYPH_ISSUE`, `Lexer::{scan_identifier, keyword_or_ident, emit_bidi_control_error, check_bidi_controls_in_range}`, `mixed_script_names`, `is_japanese_group_script`, `homoglyph_suggestion`, `diagnostic_char`, `is_trojan_bidi_control`, `is_bidi_control`, `is_ident_start`, `is_ident_continue`); `crates/radix-lexer/src/confusables.rs` (`lookup_prototype`, `confusable_skeleton`); `crates/radix-lexer/src/confusables_table.rs` (`UNICODE_SECURITY_VERSION = "16.0.0"`, `PROTOTYPE_POOL`, `CONFUSABLE_ENTRIES`); tests `src/bidi_test.rs` (7), `src/script_advisory_test.rs` (18), `src/confusables_test.rs` (4).
- **Observable decision / invariant:**
  - Identifiers follow Unicode XID start/continue + `_`, excluding `'ᵀ'`, `'ᵗ'`, `'ⅈ'`, `'·'` from continuation. NFKC-normalized once before lookup and interning.
  - `_` emits `TokenKind::Underscore` (never keyword lookup).
  - Trojan Source bidi controls (`U+202A..=U+202E`, `U+2066..=U+2069`) are rejected **everywhere** — code, comments, and delimited literals — each emitting `BidiControlCharacter` at its exact UTF-8 byte span. Non-Trojan directional controls (`U+061C`, `U+200E`, `U+200F`) are escaped in `diagnostic_char` and sanitized in `render_plain`, but **not** rejected as Trojan bidi controls in comments/literals (note: RTL Arabic/Hebrew source is accepted).
  - Mixed-script screening ignores `Common`, `Inherited`, `Unknown`; groups `Han + Hiragana + Katakana` as one Japanese writing system. Emits non-fatal `MixedScriptAdvisory` (`LOCALE004`) without rejecting the identifier.
  - Hardcoded `homoglyph_suggestion` hints for `•`, `∙`, `∘`, `‖`, `∥`, `⟂`, `⩽`, `⩾`, `⪯`, `⪰`, `⨆`, `⨅`, `✔`, `✘`, `⊧`, `⋯`, plus `'ᵗ'`/`'⊤'` → `"⊺"`.
  - `confusable_skeleton` implements UTS #39 Section 4 (NFD → `MA` table → NFD) over Unicode 16.0.0 `confusables.txt`.
- **Evidence:** Rust tests in `bidi_test.rs` (all 9 Trojan controls in code, comments, and literals; multiple controls report separate spans; Arabic RTL accepted), `script_advisory_test.rs` (Japanese group clean, Hangul NFC/Jamo equal, Hebrew clean, Turkish dotted/dotless distinct, Slavic/Nordic/Romanian NFC/NFD equal, Cyrillic homoglyph advises), `confusables_test.rs` (table sorted/complete, idempotent, cross-script confusables match).
- **Missing evidence:** **Unobserved** in A6: Trojan bidi rejections (no A6 reject file triggers `BidiControlCharacter`), mixed-script advisories, homoglyph hints, and UTS #39 confusable warnings (all verified only via Rust unit tests today).
- **Destination leaf:** `#5012` (D1) for identifier scanning, Trojan bidi rejection, and homoglyph hints; `confusables.rs` / `confusables_table.rs` (`1,442` lines) and `mixed_script_names` are bounded follow-ups (table-data + semantic scope check).
- **Production callers:** `radix-lexer::scan`, `radix-semantic-passes` (confusable scope check), `radix-module/src/diagnostics/convert.rs` (`convert_from_mixed_script_advisory`, `convert_from_locale_suggestion`).
- **Smallest switchable unit / retirement blocker:** Identifier + bidi scan lands in D1; `confusables_table.rs` is standalone data reusable across Rust/Faber.

#### G19 · Numeric Literals (Decimal, Float, Radix, BigInt, Superscript)
- **Paths & symbols:** `crates/radix-lexer/src/scan.rs` (`Lexer::{clean_numeric_text, has_non_zero_significand, scan_radix_int, emit_big_integer, scan_number, scan_superscript_int}`, `superscript_digit_value`); tests `src/unsigned_integer_test.rs` (15), `src/scan_test.rs` (subset).
- **Observable decision / invariant:**
  - Radix prefixes `0x`/`0X`, `0b`/`0B`, `0o`/`0O`; trailing invalid ASCII alphanumeric tails are consumed into one error token so they never leak as separate tokens.
  - `_` separators are stripped without placement validation; non-plain integers (radix-prefixed or `_`-separated) and all `BigInteger` tokens record authored spelling in `authored_int_spellings[(start, end)]`.
  - `.` starts a float only when followed by an ASCII digit (preserving member access after integers).
  - Decimal floats emit `FloatText { value: f64, text: Symbol }` (retaining decimal text for exact-decimal consumers). `clean.parse::<f64>()` infinity → `FloatOverflow` (`E0071`); `0.0` with non-zero significand → `FloatUnderflow` (`E0072`); nonzero subnormals pass; `0e-400` passes.
  - Integers `<= u64::MAX` → `Integer(u64)`; valid digits `> u64::MAX` → `BigInteger(Symbol)`.
  - Superscript exponents `⁻? [⁰¹²³⁴⁵⁶⁷⁸⁹]+`: malformed (`⁻`, `⁻⁻²`, `²⁻³`) → `InvalidSuperscriptExponent`; `> u64::MAX` → `SuperscriptExponentOverflow`. ASCII `^` is not a superscript operator.
- **Evidence:** A6 `operator-group/superscript-power/superscript-power.fab` (`emitted`), numeric/decimal/radix cases across `corpus/reference/literal/` and `corpus/reference/operator-group/`; Rust tests in `unsigned_integer_test.rs` (`i64::MAX + 1`, `u64::MAX`, `u64::MAX + 1` → `BigInteger`, authored prefix/case/underscore preservation, malformed radix).
- **Missing evidence:** **Unobserved** in A6: `FloatOverflow` (`E0071`), `FloatUnderflow` (`E0072`), `0e-400` true zero vs underflow, `InvalidSuperscriptExponent`, `SuperscriptExponentOverflow`, and malformed `0x`/`0b`/`0o` tails (no A6 lex-error fixtures found for `E0071`–`E0077`).
- **Destination leaf:** `#5013` (D2).
- **Production callers:** `crates/radix-parser`, `crates/radix-format` (reads `authored_int_spellings`), `crates/radix-semantic-typecheck`.
- **Smallest switchable unit / retirement blocker:** `native/radix-lexer/src/literal.fab` switches cleanly once wired behind D1's scanner dispatch.

#### G20 · Quoted, Template, Byte, Guillemet, and Regex Literals & Escape Decoders
- **Paths & symbols:** `crates/radix-lexer/src/scan.rs` (`Delimiter`, `Lexer::{finish_delimited_literal, check_literal_escapes, skip_escaped_char, skip_single_line_escape, scan_regex_body, previous_token_is_regex_type_word, scan_ascii_string, scan_backtick_string, scan_byte_string, scan_string, scan_guillemet_block_string}`); `crates/radix-lexer/src/string_literal.rs` (`TextusLiteralError`, `TextDelimiter`, `decode_textus_literal`, `try_decode_textus_literal`, `first_invalid_escape`, `NEWLINE_GLYPH = '↵'`, `GuillemetDecode`, `canonical_backtick_payload`, `canonical_guillemet_payload`, `encode_textus_literal`, `guillemet_raw_safe`, `unicode_escape`); `crates/radix-lexer/src/ascii_literal.rs` (`AsciiLiteralError`, `decode_ascii_literal`); `crates/radix-lexer/src/byte_literal.rs` (`OctetiLiteralError`, `decode_hex_bytes`); tests `src/string_literal_test.rs` (32), `src/ascii_literal_test.rs` (17), `src/byte_literal_test.rs` (9).
- **Observable decision / invariant:**
  - Single-line `"..."` and `'...'` recover at `\n`/`\r` (emitting `NewlineInStringLiteral` `E0064` / `NewlineInAsciiLiteral` `E0063`) or EOF (`E0070` / `E0065`). `skip_single_line_escape` prevents `\` before `\n`/`\r` from turning a single-line literal multiline.
  - Terminated `"..."` and `` `...` `` validate escapes via `first_invalid_escape` (`E0078` covering the **whole** literal span, not payload-relative offset). `backtick` validates **before** `canonical_backtick_payload` rewrites `↵` → `\u{21B5}` so `\↵` still emits `E0078`.
  - Guillemets `«...»`: backslash-raw (no `E0078`), balanced nesting depth (`inner_opens` stack reports `E0067` at the unmatched **inner** `«` span on unterminated depth >= 2), leading-newline dedent against closing line's whitespace prefix, then `↵` expansion and short-string re-encoding. Under-indented interior line emits `GuillemetIndentMismatch` (`E1915`) and keeps verbatim text.
  - Byte literals `|...|`: arbitrary contents until `|`, newlines allowed, backslashes inert; hex validation belongs to `byte_literal::decode_hex_bytes` (ignores ASCII whitespace even inside nibble pairs; invalid char checked before odd digit count).
  - Regex literals `/.../`: opened only when immediately preceded (no trivia skipped) by pack's `regex` type word or `_`, and not preceded by `.`. Empty `//` → `E0062`; unterminated → `E0069`; slash inside `[...]` still closes body.
  - Escape decoders are strictly separate from scanning: `decode_textus_literal` is permissive (preserves unknown pairs and decodes all three escaped delimiters); `decode_ascii_literal` rejects non-ASCII scalars and raw controls except `\t`, `\r`, `\n` (but allows escaped `\u{00}`..`\u{7F}`).
- **Evidence:** A6 `literal/textus/escapes.fab`, `existing-home/guillemet/guillemet-quotes.fab`, `existing-home/block-string/block-string.fab`, `existing-home/ascii/ascii.fab`, `conversio/regex/{regex-carrier,regex-compile}.fab`, `keyword/list-b8/octeti.fab`; Rust tests in `string_literal_test.rs` (32), `ascii_literal_test.rs` (17), `byte_literal_test.rs` (9).
- **Missing evidence:** **Unobserved** in A6: paired invalid literals for `E0062`–`E0070`, `E0078`, `E1915` (under-indented guillemet), nested-unterminated guillemet at depth >= 3 (inner-open span), `\↵` inside backtick template, and byte-literal odd/invalid-hex errors.
- **Destination leaf:** `#5013` (D2).
- **Production callers:** `radix-lexer::scan` (delimiter scanning), `radix-semantic-typecheck` / `radix-semantic-lower` / `radix-mir-lower` (literal decoding via `ascii_literal`, `byte_literal`, `string_literal`).
- **Smallest switchable unit / retirement blocker:** Scanner literal methods (`literal.fab`) switch with D1; public decoder modules (`ascii_literal`, `byte_literal`, `string_literal`) have downstream semantic/MIR callers.

#### G21 · Repository Census Guard Tests (No Corpus Equivalent)
- **Paths & symbols:** `crates/radix-lexer/src/range_word_census_test.rs` (15 fns: `no_corpus_fab_file_has_a_zero_start_range_head`, `no_norma_fab_file_has_a_zero_start_range_head`, etc.); `crates/radix-lexer/src/regex_literal_census_test.rs` (10 fns: `no_corpus_fab_file_lexes_an_inline_regex_literal`, `no_norma_fab_file_lexes_an_inline_regex_literal`, etc.).
- **Observable decision / invariant:** Repo-wide regression ratchets scanning `corpus/` and `native/norma/` `.fab` files for retired zero-start range heads and inline regex literals (excluding frozen acceptance receipts and literal exemplars).
- **Evidence:** Rust tests only (no single A6 case ID; they inspect the whole corpus tree).
- **Missing evidence:** Not a compiler behavior — **tooling ratchet**; no port into `native/radix-lexer` runtime.
- **Destination leaf:** Bounded follow-up (retain in Rust / `scripta/` CI gate until retirement).
- **Production callers:** None (`#[cfg(test)]` only).
- **Smallest switchable unit / retirement blocker:** Test-only; zero production callers.

### 5. Document Splitting & File Frontmatter (`crates/radix-module/src/driver/{file_frontmatter,frontmatter}.rs` → `#5008` C4 & follow-ups)

#### G22 · Source Document Splitting, Multiplicity, Literal-Aware Markers, and Test-Only Files
- **Paths & symbols:** `crates/radix-module/src/driver/frontmatter.rs` (`BASE64_SECTION_CAP = 64 KiB`, `SECTION_SPECS` [11 formats: `toml`, `license`, `latex`, `faber`, `text`, `json`, `jsonl`, `base64`, `sexp`, `lean`, `signature`], `section_rank`, `section_marker_lines`, `StreamSection`, `ExplainSection`, `TestSection`, `LicenseSection`, `SignatureSection`, `SexpIrKind`, `SexpIrAnalysisRole`, `LeanSectionKind`, `SectionFormat`, `SectionStream`, `SectionWarning`, `IrSection`, `LeanSection`, `DocumentSection`, `SplitFrontmatter`, `FrontmatterError` [23 variants], `normalize_section_text`, `stream_section_text`, `split_frontmatter`, `MarkerLines`, `LiteralState`); companion caller `crates/radix-module/src/driver/source.rs` (`peel_raw_source`, `source_load_diagnostic`, `frontmatter_error_diagnostic_id`, `section_warning_diagnostics`); tests `crates/radix-module/src/driver/frontmatter_test.rs` (61), `frontmatter_license_test.rs` (10), `frontmatter_literal_test.rs` (14), `frontmatter_registry_test.rs` (1), `frontmatter_signing_vectors_test.rs` (1), `crates/radix-module/tests/frontmatter_signature_test.rs` (10).
- **Observable decision / invariant:**
  - Leading UTF-8 BOM (`U+FEFF`) rejected (`ByteOrderMark` / `E0453`).
  - Optional `#!...` shebang on line 1 peeled before section recognition so `+++ toml` or legacy `+++` may open on line 2 with exact offsets.
  - All returned slices borrow original UTF-8 bytes; offsets are `u32` (overflow → `SourceTooLarge` / `E0462`).
  - Literal-state tracking runs **only** inside Faber sections (code-first, `+++ faber`, `+++ faber test`, and program after legacy `+++`): open backtick templates and balanced `«…»` hide `+++` lines as payload; single-line `"…"`/`'…'` and `#` comments do not carry state across lines.
  - Single-blank-line separator dropped before each next marker; extra trailing blank lines kept. Before the first `+++ signature` marker, the **Single-EOL Separator Law** strips exactly one EOL (`\n` or `\r\n`) so unsigned prefix bytes are recovered verbatim.
  - Multiplicity: `toml`/`latex explain` at-most-once; `faber` (`""`, `"test"`), `license` (per type), `stream` (shared group across `text`/`json`/`jsonl`/`base64` per `stdin`/`stdout`/`stderr`), `sexp` (`hir`/`air`/`mir`/`kir`/`lir`), `lean` (`model`/`proof`) unique-by-subname; `signature` repeatable and **terminal-only** (any non-signature section after one → `SectionAfterSignature`).
  - Base64 streams require `sha256:<64 hex>` verified against decoded bytes (`Base64HashMissing` `E0452`, `Base64HashMismatch` `E0451`, `InvalidBase64` `E0457`); >64 KiB or >76-col line emit non-fatal `SectionWarning`s.
  - **Missing vs. empty program:** Marker-free empty file sets `has_program = true, body = ""`. Once markers appear, `MissingProgram` (`E0461`) requires `+++ faber`, `+++ faber test`, or an `sexp` IR section; `EmptyProgram` (`E0455`), `EmptyTest` (`E0456`), `EmptySexpIrSection`, `EmptyLeanSection`, `EmptyLicenseSection` refuse whitespace-only bodies.
  - `SexpIrKind::analysis_role`: only `Hir` is `Used`; `Air`/`Mir`/`Kir`/`Lir` are `Ignored` by source analysis.
  - **Note (drift/mapping nuance):** `frontmatter_error_diagnostic_id` maps `FrontmatterError::UnknownName { format: "sexp", .. }` to `MalformedSectionMarker` (`E0459`), not `UnknownSectionName` (`E0467`).
  - **All 4 A6 reference test-only documents** (verified on disk at `3a46992891900a471f843ea20212d8cf8df988e2`; all have `+++ toml` then `+++ faber test` and no `+++ faber`):
    1. `corpus/reference/case/sections/test-only-file.fab`
    2. `corpus/reference/case/tensor/host-tensor-test.fab`
    3. `corpus/reference/operator-group/store-rule/store-overflow-trap.fab`
    4. `corpus/reference/operator-group/store-rule/store-rule-narrow-trap.fab`
  - **4 mixed program+test A6 documents** (8 total with `+++ faber test`):
    - `case/sections/module-with-tests.fab`, `case/sections/program-and-tests.fab`, `keyword/genus/privata.fab`, `keyword/spatium/space-in-test-section.fab`.
- **Evidence:** A6 covers all `4` test-only docs (`stage = test_only`, `emitted`), all `4` mixed docs (`emitted`), `1` license doc (`case/sections/license-sections.fab`), `222` `+++ latex explain` docs, `3` `+++ base64` docs (`case/sections/base64-streams.fab`, `keyword/scan/scan-via-policy-en.fab`, `operator-group/therefore/capture-self.fab`), and `1,325` `text`/`json`/`jsonl` stream docs. All `23` `FrontmatterError` variants are covered by the 6 companion Rust test files (`97` test functions).
- **Missing evidence:** **Unobserved** in A6: malformed frontmatter boundary rejections (`E0451`–`E0468`, `SectionAfterSignature`, `SignedDocumentImmutable`) — none exist in `corpus/reference` (all 2,344 A6 files parse cleanly past `peel_raw_source`). Note: `SubnamePolicy`/`DigestPolicy`/`MarkerParser::Generic` carry `#[allow(dead_code)]` for future registry entries (uncalled in current syntax).
- **Destination leaf:** `#5008` (C4).
- **Production callers:** `split_frontmatter` (`47` prod files), `peel_raw_source` (`39` prod files) across `faber-cli-core`, `faber-corpus`, `faber-explain`, `faber-ir-driver`, `faber-package`, `radix-format`, `radix-ide`, `radix-lsp`, `radix-module`, `radix-program*`, `radix-services`.
- **Smallest switchable unit / retirement blocker:** `native/radix-frontend/src/document.fab` is independently testable against all 4 test-only + mixed + stream + malformed-header cases; Rust retirement blocked by 47 callers (`faber-explain`, `radix-lsp`, `radix-services`, IR caches).

#### G23 · TOML Frontmatter Table & Version Constraints (`file_frontmatter.rs`)
- **Paths & symbols:** `crates/radix-module/src/driver/file_frontmatter.rs` (`FileFrontmatter`, `parse_file_frontmatter`, `FaberVersion`, `FaberVersionReq`, `cmp_version`, `parse_semver_component`); test `crates/radix-module/src/driver/file_frontmatter_test.rs` (16 fns).
- **Observable decision / invariant:**
  - Schema-free `toml::Table` wrapper: unknown keys survive cloning and serialization; empty/whitespace-only TOML yields an empty table.
  - Most accessors conflate absent and wrong-type values as `None`; `locale_result()`, `edition_result()`, `faber_version_result()`, and `routes_result()` explicitly distinguish `None` (absent) vs `Some(Err(...))` (wrong type / invalid key or scope).
  - `FaberVersion`: strict `major.minor.patch` (no whitespace, signs, or leading zeros).
  - `FaberVersionReq`: exact (`"1.34.0"`), minimum (`"1.34.0 ‥ ∞"` / `"1.34.0 … ∞"`), half-open (`‥`, `lower < upper`), inclusive (`…`, `lower <= upper`). ASCII `..`/`...` and reversed/empty ranges return `None`.
- **Evidence:** A6 parses `+++ toml` headers on corpus files; Rust test `file_frontmatter_test.rs` (16 tests covering all accessors, `locale_result`, `edition_result`, `faber_version_result`, `FaberVersionReq`).
- **Missing evidence:** **Unobserved** in A6: malformed TOML (`E0458`), non-string `locale`/`edition`/`faber`, invalid `[routes]` table (`frontmatter_routes_invalid`), and invalid `FaberVersionReq` ranges.
- **Destination leaf:** `#5008` (C4).
- **Production callers:** `crates/radix-module/src/driver/source.rs` (`peel_raw_source`), `crates/radix-module/src/driver/mod.rs`, `crates/faber-cli-core`, `crates/faber-ir-driver`.
- **Smallest switchable unit / retirement blocker:** Coupled with G22 in `document.fab`; retirement blocked by `source.rs`, `faber-cli-core`, `faber-ir-driver`.

#### G24 · In-Place IR & Lean Section Splicers (`frontmatter.rs`)
- **Paths & symbols:** `crates/radix-module/src/driver/frontmatter.rs` (`body_after_hir_splice`, `splice_hir_section`, `splice_hir_cache_section`, `body_after_lean_model_splice`, `splice_lean_model_section`, `body_after_air_splice`, `splice_air_section`, `body_after_lir_splice`, `splice_lir_section`, `refuse_signed_splice`).
- **Observable decision / invariant:** Inserts or replaces `+++ sexp {hir,air,lir}` or `+++ lean model` in canonical rank order while preserving bytes outside the replaced section; terminates body with `\n` when appending at EOF without trailing newline. **Refuses** mutating any document carrying a `+++ signature` trailer (`SignedDocumentImmutable`).
- **Evidence:** Rust tests in `crates/radix-module/src/driver/frontmatter_test.rs` and `crates/radix-module/tests/frontmatter_signature_test.rs` (`splicers_refuse_signed_documents`).
- **Missing evidence:** **Unobserved** in A6 (A6 does not write IR/Lean sections back into `.fab` files).
- **Destination leaf:** Bounded follow-up (IR-cache/writer tooling, outside C4 read-only `document.fab` split).
- **Production callers:** `crates/radix-program-core/src/{library,norma_precompile}.rs`, `crates/radix-program-mir/src/lower_package.rs`, `crates/radix-program/src/fhir.rs`, `crates/radix-services/src/portable_{hir,air,lir}.rs`, `crates/faber-ir-driver/src/emitter_plugin.rs`.
- **Smallest switchable unit / retirement blocker:** Separate write-side utility; not needed for `#5008` reading.

## Traced End-to-End Decisions

### Covered Decision (A6 Positive / Reject Trace)
- **Inline `#` comment after operator (`E0085`, phase `lex`):**
  - Source case: `corpus/reference/reject/functio/inline-comment-unfinished-expression-reject.fab` (`locale = "en"`, `expected_reject`, `diagnostics = ["E0085"]`, reclassified to `lex` in `#5129`).
  - Lexer: `crates/radix-lexer/src/scan.rs` (`Lexer::scan_hash_comment` sees `self.line_has_code == true` after `1 +` → emits `TokenKind::InlineLineComment(sym)`).
  - Parser/conversion: Parser emits `InlineHashAfterCode` (`E0085`) carrying `LexErrorKind::InlineComment` / `INLINE_COMMENT_ISSUE` (`"inline_hash_after_code"`); `crates/radix-module/src/diagnostics/convert.rs` (`convert_from_lex_error`) maps via `catalog_syntax::lex_spec(LexErrorKind::InlineComment)` → `LEX007` and attaches `DiagnosticId::InlineHashAfterCode` (`E0085`), `DiagnosticPhase::Lex`, and original-buffer `Span`.
  - Registry: `crates/radix-diagnostics/src/registry.rs` (`DiagnosticId::InlineHashAfterCode`, `"E0085"`, `Severity::Error`).
  - Owning leaves: **`#5012` (D1)** produces `InlineLineComment` + `line_has_code` invariant; **`#5007` (C3)** represents `E0085` identity + `DiagnosticPhase::Lex` + `Span`.

### Previously Unobserved / Negative Decisions
1. **Under-indented guillemet block string & nested unmatched `«` (`E1915`, `E0067`):**
   - Rust path: `crates/radix-lexer/src/scan.rs` (`Lexer::scan_guillemet_block_string`), `crates/radix-lexer/src/string_literal.rs` (`canonical_guillemet_payload` → `GuillemetDecode::UnderIndented { line }`).
   - Observable invariant: Balanced `«…»` nesting keeps an `inner_opens` stack so EOF at depth >= 2 reports `E0067` at the **unmatched inner `«`**, not the outer opener; leading-newline payload with an interior line indented less than (or with different whitespace than) the closing `»` line reports `E1915` and keeps verbatim text.
   - A6 status: **Unobserved** (`0` A6 cases trigger `E0067` or `E1915`).
   - Owning leaf: **`#5013` (D2)** — add paired nested-unterminated and under-indented guillemet tests (co-located + supplemental corpus fixtures).
2. **Invalid multibyte UTF-8 offset in diagnostic context vs. edit splicing:**
   - Rust path: `crates/radix-diagnostics/src/diagnostic.rs` (`nearest_char_boundary`, `offset_to_line`, `get_line_at_offset`) vs. `crates/radix-diagnostics/src/fix.rs` (`validate_edits_against` → `FixValidationError::NonCharBoundary`).
   - Observable invariant: Context extraction **clamps and snaps down** to a valid scalar boundary without panicking; edit splicing **fails closed** with `NonCharBoundary` (and `Cursor::slice` panics on non-boundary offsets).
   - A6 status: **Unobserved** (`0` A6 cases supply interior-UTF-8 or past-EOF offsets).
   - Owning leaf: **`#5007` (C3)** for span/context clamping; bounded migration follow-up for `fix.rs` splicing.
3. **Signed document immutability & terminal-only `+++ signature` (`FrontmatterError::SectionAfterSignature`, `SignedDocumentImmutable`):**
   - Rust path: `crates/radix-module/src/driver/frontmatter.rs` (`SectionCollector::section`, `refuse_signed_splice`).
   - Observable invariant: Any non-signature section after `+++ signature` fails closed; all IR/Lean splicers refuse signed documents.
   - A6 status: **Unobserved** (covered only by `crates/radix-module/tests/frontmatter_signature_test.rs`).
   - Owning leaf: **`#5008` (C4)** for read-side terminal-only refusal; bounded IR-cache follow-up for splicers.

## Post-A6 Reconciliation (`b1b97ed8c5d1377fdfcd2a953d422cb807ca735f..3a46992891900a471f843ea20212d8cf8df988e2`)

### Direct Diff on B6-Owned Paths
```text
git log --oneline b1b97ed8c5d1377fdfcd2a953d422cb807ca735f..HEAD -- \
  crates/radix-diagnostics crates/radix-semantic-catalog crates/radix-locale \
  crates/radix-lexer crates/radix-module/src/driver/file_frontmatter.rs \
  crates/radix-module/src/driver/frontmatter.rs locale/registry.toml
```
- **Result: `0` commits.** Also `0` commits touched `locale/`, `native/norma/locale/`, `crates/radix-module/src/driver/*frontmatter*`, or `crates/radix-program-core/src/frontmatter*` in this range.

### Reconciliation Against Full `#4989` Change List (`37` Repo Commits, incl. `2` After `230637892`)
| Commit(s) / PR(s) | Touches B6 paths? | Disposition & Owner |
| --- | --- | --- |
| `#5217` (`e8c7e0513`, superscript powers) | **No** (changed `radix-parser`, `radix-syntax`, `radix-semantic-lower`, `radix-hir-fhir`, emitters, grammar — not `radix-lexer`) | Lexer already emitted `TokenKind::SuperscriptInt` at A6; parser/lower guard belongs to `#5014`/`#5016`/`#5026`/`#5028`/`#5036`/`#5040` (B7/B8/B10/B11). Keep supplemental superscript method-call cases separate from A6. |
| `#5244`, `#5245`, `#5250`, `#5252`, `#5253`, `#5254`, `#5255`, `#5256`, `#5259`, `#5261`, `#5274` (`230637892`) | **No** | Typecheck/query/lower/sort/MIR/device work owned by B8–B10 and `#5022`/`#5029`–`#5036`/`#5043`/`#5047`. Any new `behavior`/`device` `.fab` files stay outside A6 denominator. |
| `#5212`, `#5213`, `#5215`, `#5249`, `#5251`, `#5262`, `#5270` | **No** | MIR/emit-rust work. |
| `#5196`, `#5211`, `#5257` | **No** | Device tests/coverage. |
| `#5206`–`#5210`, `#5214`, `#5216`, `#5240`, `#5246`, `#5248` | **No** | WGSL/KIR/emit-rust/tooling work. |
| `#5205`, `#5241` | **No** | Phase A baseline publication & release smoke checks. |
| **After `230637892`:** `#5275` (`73d2ccae8`, spaces calibration docs) | **No** | Documentation + `corpus/reference/concept/space-opt-7-4/space-opt-7-4.fab` (post-A6 reference file; keep separate from immutable A6 `2,344` denominator) + device walkthrough test. |
| **After `230637892`:** `#5276` (`3a4699289`, tuple-valued triangle sort keys) | **No** | Changed `radix-mir-lower/src/lower/sort_keys.rs`, `radix-semantic-typecheck/src/typecheck/sort_expr.rs`, and 6 new `corpus/behavior/sort-triangle-*` files. Owned by B9/B10 (`#5030`/`#5031`/`#5033`/`#5047`); supplemental, not A6. |

## Tracked File Reconciliation (62 / 62 Primary Files Accounted For)

Every file returned by `git ls-files` for the primary scope maps to a behavior group or an explicit exclusion:

- **`crates/radix-diagnostics` (17/17):**
  - `Cargo.toml`, `hygiene.toml` — crate manifest / hygiene config (excluded from behavior groups: build/lint metadata).
  - `src/lib.rs` → G2; `src/span.rs` → G1; `src/diagnostic.rs` → G1, G2; `src/registry.rs` → G3; `src/deprecation.rs` → G3; `src/edition.rs` → G3; `src/spec.rs` → G4; `src/fix.rs` → G5; `src/render_plain.rs` → G6.
  - Tests: `src/lib_test.rs` → G1; `src/diagnostic_test.rs` → G1, G2; `src/registry_test.rs` → G2, G3; `src/deprecation_test.rs` → G3; `src/edition_test.rs` → G3; `src/fix_test.rs` → G5.
- **`crates/radix-semantic-catalog` (6/6):**
  - `Cargo.toml`, `hygiene.toml` — crate manifest / hygiene config (excluded: build/lint metadata).
  - `src/lib.rs`, `src/catalog.rs` → G7; `src/catalog_syntax.rs`, `src/catalog_semantic.rs` → G7, G8.
- **`crates/radix-locale` (7/7):**
  - `Cargo.toml`, `hygiene.toml` — crate manifest / hygiene config (excluded: build/lint metadata).
  - `build.rs` → G11; `src/lib.rs` → G9, G10, G11, G12; `src/numeric_twins.rs` → G13.
  - Tests: `src/locale_suggestion_test.rs`, `src/locale_diagnostics_test.rs` → G10.
- **`crates/radix-lexer` (29/29):**
  - `Cargo.toml`, `hygiene.toml` — crate manifest / hygiene config (excluded: build/lint metadata).
  - `src/lib.rs` → G15; `src/cursor.rs` → G14; `src/token.rs` → G14; `src/scan.rs` → G14, G17, G18, G19, G20; `src/keywords.rs` → G16; `src/foreign_surfaces.rs` → G16; `src/glyphs.rs` → G17; `src/confusables.rs`, `src/confusables_table.rs` → G18; `src/string_literal.rs`, `src/ascii_literal.rs`, `src/byte_literal.rs` → G20.
  - Tests: `src/cursor_test.rs`, `src/token_test.rs`, `tests/property_test.rs` → G14; `src/keywords_test.rs` → G16; `src/glyphs_test.rs` → G17; `src/scan_test.rs` → G17, G18, G19, G20; `src/bidi_test.rs`, `src/script_advisory_test.rs`, `src/confusables_test.rs` → G18; `src/unsigned_integer_test.rs` → G19; `src/string_literal_test.rs`, `src/ascii_literal_test.rs`, `src/byte_literal_test.rs` → G20; `src/range_word_census_test.rs`, `src/regex_literal_census_test.rs` → G21.
- **`crates/radix-module/src/driver/` (2/2):**
  - `file_frontmatter.rs` → G23; `frontmatter.rs` → G22, G24.
- **Registry (1/1):**
  - `locale/registry.toml` → G11.

*(Excluded explicitly with reasons: the 8 crate `Cargo.toml`/`hygiene.toml` metadata files carry no runtime behavior; `locale/staging/ja/pack.toml` is outside `locale/registry.toml` and unshipped; `crates/radix-module/src/driver/source.rs` and `crates/radix-module/src/diagnostics/{convert,render}.rs` are caller context outside B6's primary list and mapped as callers only.)*

## Unresolved Gaps & Owning Leaves

1. **Multibyte offset clamping vs. edit failure** — `#5007` (C3) + migration follow-up (add interior-UTF-8 & past-EOF tests).
2. **Legacy `spec.rs` omission check** (`LOCALE005`/`WARN043`/`WARN044` absent from `all_diagnostic_specs()`) — bounded follow-up under `#4990`.
3. **12 translated reader packs + shard merging (`he`) + `LOCALE002` auto-detection** — bounded follow-up after `#5009` (C5); only `en` and `la` appear in A6.
4. **`locale/registry.toml` comment drift** (names `crates/faber/build.rs` instead of `crates/faber-package/build.rs`) — bounded docs/config cleanup.
5. **Packless rendering (`render_plain.rs`, `catalog_syntax`/`catalog_semantic` prose) & localized template rendering (`LocalePack::render_diagnostic_text`)** — bounded rendering follow-up outside `#5007`/`#5009`.
6. **Pre-retirement `GlyphLexAction::Canonical` / `Purged` paths & ASCII operator recoveries (`&&`, `||`, `~`, `??`)** — `#5012` (D1) supplemental tests.
7. **Trojan bidi, mixed-script, homoglyph, and UTS #39 confusables** — `#5012` (D1) for bidi/homoglyphs; bounded follow-up for `confusables_table.rs` (1,442L) and mixed-script screening.
8. **Malformed numeric & quoted literals (`E0062`–`E0078`, `E1915`, `InvalidSuperscriptExponent`, `SuperscriptExponentOverflow`, `\↵` backtick, byte-literal odd/invalid hex)** — `#5013` (D2) supplemental tests.
9. **Malformed frontmatter boundaries (`E0451`–`E0468`, `SectionAfterSignature`, `SignedDocumentImmutable`, `sexp` unknown-name mapping to `E0459`)** — `#5008` (C4) supplemental tests; IR/Lean splicers (`G24`) are a separate write-side follow-up.
10. **Uncalled/stubbed Rust items to confirm before porting:** `KeywordPack::keyword_token_kind` (unused by `scan.rs`), `invalid_parameter_message`/`invalid_parameter_help` (always `None`), `SubnamePolicy`/`DigestPolicy`/`MarkerParser::Generic` (`#[allow(dead_code)]` in `frontmatter.rs`), `Cursor::rest` (`#[cfg(test)]`).
11. **Independent omission check:** Before freezing `#5007`–`#5010` and `#5012`–`#5013`, each port owner re-checks upstream changes after `3a46992891900a471f843ea20212d8cf8df988e2` and confirms individual Rust branches at freeze time.
