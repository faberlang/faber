# Native Frontend B7 · Syntax & Parser Inventory (`radix-syntax`, `radix-parser`)

This document is the Phase B inventory for GitHub issue **`#5265`** (Epic `#23`, coordination `#4989`). It maps every tracked file, production behavior group, refusal, fallback, recovery path, and test sibling in `crates/radix-syntax` and `crates/radix-parser` to the native parser leaves **`#5014`–`#5021`**, cross-checking `grammar/sources/source.fg`, `#5217` (`SuperscriptPower`), production callers, and post-Phase-A changes.

> **Scope & evidence boundary:** Pure documentation inventory. No compiler edits, no Cargo builds/tests, and no claims of implemented native parity. A6 (`docs/verification/native-roundtrip.md` at `b1b97ed8c5d1377fdfcd2a953d422cb807ca735f`) remains immutable (`2,344` cases: `1,460` `emitted`, `884` `expected_reject`). Supplemental fixtures (including `#5217`'s four `corpus/behavior/` files) are kept strictly separate from A6. Because B4 (`#5004`) runs in parallel, this document records verified source/test evidence and directly inspected corpus fixtures without asserting unverified B4 join totals.

## Provenance & File Counts

| Field | Value |
| --- | --- |
| Recorded `origin/main` SHA | `3a46992891900a471f843ea20212d8cf8df988e2` |
| Phase A (`#4988` / A6) baseline SHA | `b1b97ed8c5d1377fdfcd2a953d422cb807ca735f` |
| `#4989` reviewed SHA reconciled through | `2306378923750b25228bd9be72fd2f2564913c30` → `3a46992891900a471f843ea20212d8cf8df988e2` |
| `crates/radix-syntax` tracked files | `15` (`2` config/manifest, `9` production, `4` unit test files, `36` `#[test]` fns) |
| `crates/radix-parser` tracked files | `151` (`2` config/manifest, `30` production, `1` `#[cfg(test)]` helper module, `115` unit test files / `1,638` `#[test]` fns, `3` integration test files / `27` `#[test]` fns) |
| **Total tracked files reconciled** | **`166` / `166`** (`0` omitted) |
| Note on `decl_testsuite.rs` | **Production** module (`#[path = "decl_testsuite.rs"]` in `crates/radix-parser/src/decl.rs:43`), not a test file |
| Note on `test_support.rs` | **`#[cfg(test)]`** helper module (`crates/radix-parser/src/lib.rs:2913-2915`), not production |

---

## Destination Leaves (`#5014`–`#5021`)

| Leaf | Title |
| --- | --- |
| `#5014` | Native frontend D3 · Introduce indexed syntax nodes, source anchors and parser recovery |
| `#5015` | Native frontend D4 · Parse type heads, generic arguments and shape syntax |
| `#5016` | Native frontend D5 · Parse expression precedence, calls and postfix operations |
| `#5017` | Native frontend D6 · Parse collections, closures, ranges and pattern operands |
| `#5018` | Native frontend D7 · Parse declarations, annotations and import contracts |
| `#5019` | Native frontend D8 · Parse control flow, statement blocks and loop clauses |
| `#5020` | Native frontend D9 · Complete specialized reference heads and test-section parsing |
| `#5021` | Native frontend D10 · Audit the complete native parser against the reference inventory |

Affected downstream leaves for `#5217` (named explicitly below): `#5026` (E5 · resolve identifiers, nominal types and member spellings), `#5028` (E7 · lower expressions, statements, patterns and control flow), `#5036` (E15 · preserve kernel, purity and execution-region diagnostics), and `#5040` (F3 · print operators, scalar expressions and calls).

---

## Smallest Complete Parser Entry & Production Caller Switch Boundary

### Smallest Independently Switchable Entry

- **Entry function:** `radix_parser::parse_with_options(lex_result: LexResult, options: ParseOptions) -> ParseResult` in `crates/radix-parser/src/lib.rs:406` (with default wrapper `radix_parser::parse` at `crates/radix-parser/src/lib.rs:379` delegating with `ParseOptions::default()`).
- **Re-export facade:** `crates/radix-module/src/parser/mod.rs:25` (`pub use radix_parser::*;`).
- **Contract:** Consumes an intact EOF-terminated `LexResult` (with reader keyword/type identity maps and `Interner`). On any lexer error, returns `program: None` and bridges lexical errors into `ParseResult::errors` preserving `PhaseErrorKind::Lex(...)`. Otherwise returns `Some(Program)` alongside syntax, comment-placement, and budget errors plus side-channel fields (`deprecated_spellings`, `deprecated_radix_annotations`, `syntax_deprecations`) and `Program::shaped_operator_spans`. Non-fatal lexer advisories are **not** copied into `ParseResult`.
- **Lower-level unswitched constructor:** `Parser::new(tokens, interner, options)` (`crates/radix-parser/src/lib.rs:491`) + `Parser::parse_program(&mut self)` (`crates/radix-parser/src/lib.rs:874`) is registry-direct and bypasses reader-locale maps; not called by production compilation callers.

### Every Production Caller That Must Switch With `parse` / `parse_with_options`

| Caller path | Entry called | Side-channel fields consumed | Re-export route |
| --- | --- | --- | --- |
| `crates/radix-module/src/driver/mod.rs:3508` | `parser::parse_with_options` | `deprecated_spellings` (`:3515`), `deprecated_radix_annotations` (`:3518`), `syntax_deprecations` (`:3521`) | `crate::parser` |
| `crates/radix-module/src/program/compile.rs:5120` | `crate::parser::parse_with_options` | `program`, `interner` (`:5128`) | `crate::parser` |
| `crates/radix-module/src/diagnostics/convert.rs:16` | `crate::parser::ParseError` | error conversion only | `crate::parser` |
| `crates/radix-program-core/src/library.rs:2073` | `parser::parse_with_options` | `program`, `errors`, `interner` | `radix_module::parser` |
| `crates/radix-program-core/src/source_files.rs:822` | `radix_module::parser::parse_with_options` | `syntax_deprecations` (`:839`), `shaped_operator_spans` (`:569` stub) | `radix_module::parser` |
| `crates/radix-program/src/analyze.rs:1382` | `radix_module::parser::parse_with_options` | `program`, `errors`, `interner` | `radix_module::parser` |
| `crates/radix-format/src/compile.rs:950` | `radix_parser::parse` | `program`, `errors`, `interner` | **direct `radix_parser`** |
| `crates/radix-format/src/test_gate.rs:71` | `parser::parse` | `program`, `errors`, `interner` | `crate::parser` |
| `crates/radix-format/src/test_section.rs:260,280,475` | `crate::parser::parse_with_options` | `program`, `errors`, `interner` | `crate::parser` |
| `crates/radix-services/src/check.rs:403,869` | `crate::parser::parse_with_options` | `deprecated_spellings` (`:881`), `deprecated_radix_annotations` (`:889`), `syntax_deprecations` (`:898`) | `crate::parser` |
| `crates/radix-services/src/inspect.rs:351,867` | `crate::parser::parse` | `ParseResult`, `ParseError` | `crate::parser` |
| `crates/radix-services/src/migrate/norma_to_faber.rs:18` | `radix_parser::parse_with_options` | `program`, `errors`, `interner` | **direct `radix_parser`** |
| `crates/radix-services/src/migrate/splice.rs:164,283` | `crate::parser::parse_with_options` | `program`, `errors`, `interner` | `crate::parser` |
| `crates/radix-services/src/migrate/tier1.rs:89` | `crate::parser::parse_with_options` | `syntax_deprecations` (`:99`), `deprecated_spellings` (`:106`), `deprecated_radix_annotations` (`:114`) | `crate::parser` |
| `crates/radix-services/src/migrate/tier2.rs:211` | `crate::parser::parse_with_options` | `program`, `errors`, `interner` | `crate::parser` |
| `crates/radix-services/src/migrate/verify.rs:50` | `crate::parser::parse_with_options` | `program`, `errors`, `interner` | `crate::parser` |
| `crates/radix-ide/src/index.rs:3338` | `radix_module::parser::parse_with_options` | `program`, `errors`, `interner` | `radix_module::parser` |
| `crates/radix-lsp/src/index.rs:563` | `radix_module::parser::parse_with_options` | `program`, `errors`, `interner` | `radix_module::parser` |
| `crates/faber-cli-core/src/commands/shell.rs:355` (`split_top_level_imports`, called from `wrap_inline_statements` at `:501`) | `radix::module::parser::parse` | `program` (`StmtKind::Import` `decl.span`, falls back to `split_top_level_imports_recovering` when `program` is `None`; ignores `errors`, `interner`, and deprecation side channels) | `radix::module::parser` |
| `crates/faber-cli-core/src/commands/check_air.rs:198` (`advisory_rows` at `:174`) | `radix::module::parser::parse` | `program`, `errors` (returns `None` if non-empty), `interner` (ignores deprecation side channels) | `radix::module::parser` |
| `crates/faber-package/src/source_probe.rs:33` (`source_declares_cli_entry`, reached from `crates/faber-cli-core/src/commands/run.rs:903` and `crates/faber-device-cli/src/run_cmd.rs:1308`) | `radix::module::parser::parse` | `program` (top-level `statement.annotations`), `interner` (`AnnotationKind::Cli(_)` and canonical `AnnotationKind::Braced` name `"cli"`; ignores `errors` and deprecation side channels) | `radix::module::parser` |
| `crates/faber-corpus/src/sibling.rs:241` (`source_imports_with_spans`, called from `qualify_embedded_imports` at `:162`) | `radix::module::parser::parse` | `program` (`StmtKind::Import` `import.path` + `statement.span`), `errors` (returns `Err` if non-empty), `interner` (ignores deprecation side channels) | `radix::module::parser` |

**Test-only caller:** `crates/radix-semantic/src/test_support.rs:34` (`use radix_parser::parse;`).

**Manifest-only `Cargo.toml` dependencies (no direct `radix_parser::` or `radix::module::parser::` call in production source):** `crates/faber/Cargo.toml`, `crates/faber-device-cli/Cargo.toml` (reaches `source_declares_cli_entry` indirectly via `faber-package` at `crates/faber-device-cli/src/run_cmd.rs:1308`), `crates/faber-device-runtime/Cargo.toml`, `crates/faber-ir-driver/Cargo.toml`, `crates/radix-device-core/Cargo.toml`, `crates/radix-kir-builders/Cargo.toml`, `crates/radix-kir-lane/Cargo.toml`, `crates/radix-kir-lower/Cargo.toml`, `crates/radix-kir-plan/Cargo.toml`, `crates/radix-mir-lower/Cargo.toml`, `crates/radix-mir-monomorphize/Cargo.toml`, `emitters-rs/cuda/Cargo.toml`. *(Note: `crates/faber-cli-core/Cargo.toml` and `crates/faber-package/Cargo.toml` are active production callers via the `radix::module::parser` facade above; `crates/faber-corpus/Cargo.toml` reaches it through `radix`.)*

### Shared Callers Preventing Retirement of `radix-syntax`

Switching the parser alone **cannot** retire `crates/radix-syntax`, because non-parser crates import shared value types and AST definitions directly:

- **HIR / type / locale layers:** `crates/radix-types`, `crates/radix-locale` (`ConversionPolicy`), `crates/radix-hir`, `crates/radix-hir-faber` (`TypeFormLevel`, `CallablePosture`, `GenericParamKind`, `SpaceConstraintPolarity`, `JsonValue`, etc.), `crates/radix-hir-fhir` (`GenericParamKind`, `CallablePosture`).
- **Semantic layers:** `crates/radix-semantic`, `crates/radix-semantic-borrow`, `crates/radix-semantic-core`, `crates/radix-semantic-facts`, `crates/radix-semantic-kernel`, `crates/radix-semantic-lower`, `crates/radix-semantic-passes`, `crates/radix-semantic-typecheck`.
- **KIR / MIR / tooling:** `crates/radix-kir` (re-exports `radix_syntax::KernelTier` at `crates/radix-kir/src/lib.rs:320`), `crates/radix-kir-oracle`, `crates/radix-mir-lower` (`GenericParamKind`, `NumericParamKind`, `JsonValue`, `FieldModifier`), `crates/radix-mir-monomorphize`, `crates/proba` (`DescribeDecl`, `Program`, `StmtKind`, `TestCase`, `TestModifier`), `crates/radix-format`, `crates/radix-module`, `crates/radix-services`.
- **Rust target emitters:** `emitters-rs/c`, `emitters-rs/go`, `emitters-rs/python`, `emitters-rs/rust`, `emitters-rs/swift`, `emitters-rs/ts`.

`radix-module/src/driver/target_policy.rs:251` also matches `ExprKind` directly (`scan_rust_expr`), so any new syntax variant (such as `ExprKind::SuperscriptPower` in `#5217`) must update that caller alongside `radix-syntax`, `radix-parser`, and `radix-semantic-lower`.

---

## Behavior Groups (`G1`–`G14`)

Evidence vocabulary:
- **`unobserved`** — valid or reachable Rust behavior with no verified A6 `corpus/reference` case in this inventory (may still have Rust unit/integration tests or supplemental `corpus/behavior/` tests).
- **`unsupported`** — intentionally refused, retired, or tombstoned surface (negative contract).

### G1 · Syntax Core, Spans, Trivia & Built-in Type Heads (`#5014`)

- **Paths & symbols:**
  - `crates/radix-syntax/src/lib.rs` (public re-exports, doc contracts)
  - `crates/radix-syntax/src/ast.rs` (`213` `pub struct` / `pub enum` definitions; `Program`, `Stmt`, `StmtKind`, `Expr`, `ExprKind`, `SuperscriptPowerExpr`, `TypeExpr`, `Pattern`, `NodeId`, `JsonValue`, `KernelTier`, `ConversionPolicy`, `GenericParamKind`, `NumericParamKind`)
  - `crates/radix-syntax/src/span.rs` (`Spanned` impls for `Program`, `Stmt`, `Expr`, `Ident`, `TypeExpr`, `Annotation`)
  - `crates/radix-syntax/src/trivia.rs` (`Trivia`, `CommentLine`, `Newline`)
  - `crates/radix-syntax/src/type_heads.rs` (`SyntaxBuiltinTypeHead`)
- **Observable decision / invariant:** Pure-data untyped AST carrying parser-local `NodeId`s, half-open source byte `Span`s (not char offsets), and lexer-interner `Symbol`s. `Spanned` copies stored ranges without bounds validation. `SyntaxBuiltinTypeHead` classifies compiler-owned built-in type heads once at the parser wall while preserving the authored identifier for shadowing and diagnostics. `Trivia` retains line-leading `#` comments and individual line breaks (`LF`/`CRLF`/`CR`).
- **Existing tests / cases:** `crates/radix-syntax/src/ast_test.rs` (`4`), `crates/radix-syntax/src/span_test.rs` (`2`); exercised across all `2,344` A6 cases indirectly via `radix-parser`.
- **Missing evidence:**
  - *Unobserved:* Direct `Spanned` invariants on synthetic/empty spans and `CommentLine` trailing-trim / CR-vs-CRLF byte-extent checks are Rust-only (`span_test.rs`).
- **Destination leaf:** `#5014` (`#5015` for `SyntaxBuiltinTypeHead` mapping).
- **Production callers:** `radix-parser`, `radix-semantic-*`, `radix-hir*`, `radix-format`, `radix-module`, `radix-types`, `radix-locale`, `radix-kir*`, `radix-mir-*`, `proba`, `emitters-rs/*`.
- **Switchable unit / retirement blocker:** Cannot retire independently; shared value types (`KernelTier`, `ConversionPolicy`, `GenericParamKind`, `NumericParamKind`, `JsonValue`, `FieldModifier`) block removal even after parser switch.

### G2 · Annotation Keys, Braced Views & Promotion (`#5014`, `#5018`)

- **Paths & symbols:**
  - `crates/radix-syntax/src/annotation_keys.rs` (`AnnotationFamily`, `AnnotationFieldKey`)
  - `crates/radix-syntax/src/braced_annotation.rs` (`BracedView`, `BracedAnnotationError`, `braced_family_is`, `braced_cli_nomen{,_strict}`, `braced_imperium_nomen{,_strict}`, `braced_optio_view{,_strict}`, `braced_operandus_view{,_strict}`)
  - `crates/radix-syntax/src/annotation_promotion.rs` (`AnnotationView`, `braced_{nondum,radix_lane,radix_typus,verte}_view{,_strict}`, `deprecation_view_strict`, `diagnostic_directive_view_strict`, `faber_kernel_view_strict`, `shader_contract_from_stmt`, `nondum_from_stmt`, `radix_lane_from_stmt`, `verte_from_stmt`, `verte_rust_methodus`, `annotation_has_protecta`, `braced_has_named_field`)
- **Observable decision / invariant:** Pure-English typed annotation family/key enums backed by `KeywordId`. Permissive `Option` views intentionally conflate unrelated annotations with malformed payloads; strict views return `AnnotationView::Malformed` / `BracedView::Malformed` so semantic checks reject recognized bad directives instead of silently skipping them. Every braced lookup takes the first matching field and ignores unknown fields and later duplicates.
- **Existing tests / cases:** `crates/radix-syntax/src/annotation_keys_test.rs` (`4`); A6 includes `corpus/reference/annotation/cli/cli.fab` and `corpus/reference/annotation/cape/receptio-air.fab` (both `emitted` after `#5118`).
- **Missing evidence:**
  - *Unobserved:* Permissive-vs-strict divergence on duplicate/unknown braced fields and `Malformed` views has no dedicated unit test file in `radix-syntax` (covered indirectly via semantic callers).
- **Destination leaf:** `#5018` (with core enum definitions aligned in `#5014`).
- **Production callers:** `radix-semantic-core` (`radix_lane.rs`, `radix_contract.rs`), `radix-semantic-lower` (`lower/annotation.rs`), `radix-semantic-passes` (`cli.rs`).
- **Switchable unit / retirement blocker:** Co-switched with annotation lowering (`#5018` / `#5028`); shared semantic consumers prevent retirement until semantic reads native AST/HIR.

### G3 · AST Visitor Traversal & Documented Gaps (`#5014`)

- **Paths & symbols:** `crates/radix-syntax/src/visit.rs` (`Visitor`, `MAX_VISIT_DEPTH`, `DepthExceeded`, `walk_stmt`, `walk_expr`, `walk_superscript_power_expr`, `walk_type_expr`, `walk_map_expr`, `walk_shaped_conversio_expr`, `walk_space_{decl,expr,axis,constraint,method}`; crate-internal `walk_program`, `walk_block`).
- **Observable decision / invariant:** Read-only structural walk with thread-local guarded depth (`MAX_VISIT_DEPTH`). Reentrant walks share the active depth counter. Default `Visitor::on_depth_exceeded` is a silent no-op — pruned subtrees are skipped without failing the walk. `#5217` added `ExprKind::SuperscriptPower` → `walk_superscript_power_expr` (`visit.rs:695,791`).
- **Documented omissions / partial paths (`visit.rs:143,186,245,829,1185,1398`):**
  - `Program.region` and `Program.end_trivia` are **not** visited.
  - `BlockStmt.end_trivia` and brace spans are **not** visited.
  - Annotations, trivia, declaration modifiers, and `EnumDecl` payloads are omitted.
  - Bare object field names and string keys in object literals are **not** visited.
  - `TypeExpr` `nullable`, `mode`, `form`, and `iuncta_label` metadata are **not** visited.
  - `TypeParam` kind is **not** visited.
- **Existing tests / cases:** `crates/radix-syntax/src/visit_test.rs` (`26`).
- **Missing evidence:**
  - *Unobserved:* `visit_test.rs` does not appear to have a dedicated `SuperscriptPower` traversal assertion after `#5217` (follow-up check for `#5014` / `#5021`).
- **Destination leaf:** `#5014`.
- **Production callers:** `radix-parser/src/claim.rs`, `radix-semantic-lower/src/passes/resolve/lower_types.rs` (test), and semantic inspection passes.
- **Switchable unit / retirement blocker:** Shared helper inside `radix-syntax`; audit omitted fields explicitly before native AST walkers assume completeness.

### G4 · Parser Entry, Token Cursor, Resource Budgets, Recovery & Errors (`#5014`)

- **Paths & symbols:**
  - `crates/radix-parser/src/lib.rs` (`parse`, `parse_with_options`, `ParseOptions`, `ParseResult`, `Parser`, `Parser::new`, `Parser::parse_program`, `MAX_PARSE_DEPTH = 32`, `MAX_PARSE_OPERATORS = 512`, `SpeculationMark`, `synchronize`, `charge_fold`, `nested`, `parse_leading_trivia`, `parse_inline_comment`, `parse_block_end_trivia`, `parse_thread_lane_directive`)
  - `crates/radix-parser/src/error.rs` (`ParseError`, `ParseErrorKind`, `Display`, `Error`)
  - `crates/radix-parser/src/deprecation.rs` (`SyntaxLifecycleOutcome`, `evaluate_deprecation_spec`, `checkpoint`, `restore`, `evaluate_syntax_deprecation`, `record_retired_glyph`, `record_words_pages_retired`)
  - `crates/radix-parser/src/c_family_recovery.rs` (`parse_ascii_eq_initializer`, `at_retired_var_decl`, `parse_retired_var_decl`, `parse_assignment_tail`, `eq_ascii_pair`, `compound_assign_pair`, `at_ascii_range_dots`, `parse_range_kind`)
- **Observable decision / invariant:**
  - Lexer errors short-circuit to `program: None` while keeping `PhaseErrorKind::Lex(...)` on bridged `ParseError`s.
  - Depth (`MAX_PARSE_DEPTH = 32`) and expression fold (`MAX_PARSE_OPERATORS = 512`) budgets fail closed and set `budget_exhausted`; bare `restore` does **not** refund fold charges or budget exhaustion, while `speculate` restores `SpeculationMark` (excluding interning).
  - Edition-gated lifecycle (`SoftDeprecated` / `RetiredTombstone` / `Purged`) deduplicates by `(span, DiagnosticId)` on both `syntax_deprecations` and `errors`. Diagnostics without `DeprecationSpec` default to `RetiredTombstone`.
  - Recovery paths (`parse_retired_var_decl`, `parse_ascii_eq_initializer`, compound assignment `+=`/`-=`/`*=`/`/=`/`%=`, ASCII `=` / `..` / `...` / `..=`) append errors **and still return `Ok(...)` syntax** — callers must check `ParseResult::success()`, never `Result::is_ok()` alone.
  - **Uncalled / bypassed note:** `Parser::new` is registry-direct and unused by production compilation callers (they all call `parse`/`parse_with_options`).
  - **Note on `DiagnosticId::InlineHashAfterCode` & `CommentPlacementInvalid`:** phase-table alignment fixed in `#5129` (`E0085` → `lex`; `E0396`, `E0404` → `parse`).
- **Existing tests / cases:** `deprecation_test.rs` (`9`), `nesting_budget_test.rs` (`19`), `non_trivia_index_test.rs` (`1`), `emitted_issue_rows_test.rs` (`2`), `expected_issue_test.rs` (`1`), `ascii_habit_test.rs` (`22`), `comparison_ascii_retired_test.rs` (`7`), `dot_glyph_retired_test.rs` (`5`), `neq_glyph_retired_test.rs` (`3`), `ordering_glyph_retired_test.rs` (`8`), `range_keyword_retired_test.rs` (`4`), `mod_test.rs` (`284`, mixed).
- **Missing evidence:**
  - *Unsupported (negative, Rust-tested):* Retired C-family habits (`var`, `=`, `+=`, `..`, `...`, `..=`), `Purged` tombstone expiry, and budget exhaustion (`nesting_too_deep`, `expression_too_long`).
  - *Unobserved in A6:* Edition `Purged` horizon behavior and `SpeculationMark` refund invariants are Rust-only (`deprecation_test.rs`, `nesting_budget_test.rs`).
- **Destination leaf:** `#5014`.
- **Production callers:** All `22` callers listed in the switch-boundary table above (`2` direct `radix_parser`, `19` `parse`/`parse_with_options` via `crate::parser` / `radix_module::parser` / `radix::module::parser`, and `1` `ParseError` conversion caller at `crates/radix-module/src/diagnostics/convert.rs:16`).
- **Switchable unit / retirement blocker:** **Smallest complete switchable unit** is `parse_with_options` (plus `parse` wrapper and `ParseResult` side channels). Must switch together with `radix-module/src/parser/mod.rs` and the two direct `radix_parser` callers (`radix-format/src/compile.rs`, `radix-services/src/migrate/norma_to_faber.rs`).

### G5 · Post-Parse Comment Ownership & Claim Accounting (`#5014`)

- **Paths & symbols:** `crates/radix-parser/src/claim.rs` (`INVALID_COMMENT_PLACEMENT_ISSUE`, `check`, `claimed_comment_spans`).
- **Observable decision / invariant:** Runs at the end of `Parser::parse_program` **only when `!self.budget_exhausted`**. Walks retained trivia carriers explicitly + via `radix_syntax::Visitor`. Unclaimed `InlineLineComment` tokens become `DiagnosticId::InlineHashAfterCode` (`LEX007`, inserted before recovery errors so callers see the lexical cause first); unclaimed `LineComment` tokens become `DiagnosticId::CommentPlacementInvalid`. Inherited gap: inherits `Visitor`'s no-op `on_depth_exceeded` hook and skips bare object field names / string keys and branch-link/member trivia reachable only through expressions.
- **Existing tests / cases:** `claim_test.rs` (`20`), `comment_preservation_test.rs` (`21`), `inline_comment_test.rs` (`11`), `line_start_comment_test.rs` (`5`), `enum_union_trivia_test.rs` (`9`).
- **Missing evidence:**
  - *Unsupported:* Mid-line `#` inline comments (`LEX007`) and unclaimed line-start comments.
  - *Unobserved:* Budget-exhausted skip path and depth-pruned comment loss (no A6 case deliberately exhausts `MAX_PARSE_DEPTH` while checking comments).
- **Destination leaf:** `#5014`.
- **Production callers:** Invoked internally by `Parser::parse_program` (`crates/radix-parser/src/lib.rs:912`).
- **Switchable unit / retirement blocker:** Internal to `parse_program`; ships inside `#5014`.

### G6 · Type Heads, Generics, Shapes & Conversion Targets (`#5015`)

- **Paths & symbols:**
  - `crates/radix-parser/src/types.rs` (`parse_conversion_target_type`, `parse_space_type`, `parse_type`, `parse_type_before_name`, `parse_is_type_rhs`, `width_element_type_expr`, `finish_tuple_type_args_list`, `parse_record_type_argument`, `parse_type_argument`, `parse_explicit_type_argument`, `parse_shape`, `parse_shape_expr`)
  - `crates/radix-parser/src/decl_generic_errors.rs` (`type_param_after_size_error`, `generic_param_after_via_error`)
- **Observable decision / invariant:** Builds `TypeExpr` with `nullable = false`, explicit `mode: Option<TypeMode>`, `form: TypeFormLevel`, `iuncta_label`, and `builtin_head: Option<SyntaxBuiltinTypeHead>`. Intersection binds tighter than union; flattening refuses to erase `mode` or `nullable` wrappers. `(` in type position starts a function type, never a grouped type. Enforces `atomic` single-element, named `iuncta` arity/duplicate labels, `heap` arity/direction, generic parameter suffix ordering (`type` → `size` → `via`), and retired spelling diagnostics (`words`/`pages` angle syntax, numeric wrappers, wrong-locale type words). **Depth-guard caveat (`types.rs` module doc):** intersection-tail recursion does not charge `MAX_PARSE_DEPTH`.
- **Existing tests / cases:** `types_test.rs` (`100`), `types_diagnostic_test.rs` (`6`), `latin_type_seal_test.rs` (`36`), `est_type_classification_test.rs` (`10`), `generic_float_param_test.rs` (`5`), `generic_integer_param_test.rs` (`16`), `numeric_wrapper_retired_test.rs` (`9`), `pages_test.rs` (`3`), `words_test.rs` (`3`), `size_extent_test.rs` (`6`), `assoc_size_projection_test.rs` (`3`), `contract_bound_test.rs` (`5`), `slot_helpers_test.rs` (`12`), `underscore_name_test.rs` (`9`). A6 examples: `corpus/reference/operator-group/conversion/octeti-tensor-size-param.fab` (`en`), `octeti-tensor-size-param-la.fab` (`la`), `corpus/reference/concept/tensor-affine-dimensions/affine-dimensions.fab`.
- **Missing evidence:**
  - *Unsupported:* Wrong-locale Latin type sealing (`latin_type_seal_test.rs`), retired `words`/`pages` angle syntax, retired numeric wrappers, `TypeParamAfterSize`, `GenericParamAfterVia`.
  - *Unobserved:* Unbounded intersection-tail depth caveat has no A6 corpus fixture.
- **Destination leaf:** `#5015`.
- **Production callers:** `decl.rs`, `expr.rs`, `pattern.rs`, `stmt.rs` (via `Parser`).
- **Switchable unit / retirement blocker:** Internal subgrammar of `Parser`; cannot retire independently of `parse_with_options`.

### G7 · Expression Precedence, Primary Constructors, Conditionals, Blocks & JSON Island (`#5016`)

- **Paths & symbols:**
  - `crates/radix-parser/src/expr.rs` (module wiring, `PostfixFamily`, `PostfixPayload`)
  - `crates/radix-parser/src/expr/precedence.rs` (`parse_expression`, `parse_head_identifier_assignment`, `parse_expression_before_block`, `parse_space_member_expr`, `parse_space_axis_domain`, `with_block_brace_barred`, `binary_expr`, `parse_assignment`, `parse_assignment_open`, `parse_copy_into`, `parse_or`, `parse_and`)
  - `crates/radix-parser/src/expr/primary.rs` (`parse_primary`, `is_record_constructor_surface`, `parse_record_constructor`, `is_point_constructor_surface`, `parse_point_constructor`, `try_parse_qualified_typed_constructor`, `try_parse_complex_call_constructor`)
  - `crates/radix-parser/src/expr/arguments.rs` (`parse_optional_closure_signature`, `parse_argument_list`, `parse_argument_marker`, `parse_value_marker`, `parse_axis_marker`, `parse_array_elements`, `parse_construction_source`, `parse_object_fields`)
  - `crates/radix-parser/src/expr_conditional.rs` (`parse_ternary`, `parse_ubi_condition`, `ungrouped_ubi_conditional_refusal`, `retired_question_colon_ahead`, `at_retired_sic_conditional`)
  - `crates/radix-parser/src/expr_blocks.rs` (`parse_comptime_expr`, `parse_embed_expr`, `parse_trap_expr`)
  - `crates/radix-parser/src/expr_json.rs` (`parse_json_literal`, `parse_json_object_members`, `parse_json_key`, `parse_json_value`, `parse_json_array_value`, `parse_json_negative_number`)
- **Observable decision / invariant:**
  - Left-associative binary folds (`binary_expr`), right-associative assignment (`←`, `↤`, `↞`), `ubi c ergo a secus b` and `c ✓ a ✗ b` conditionals tracked via `Parser::conditionals` interval to reject nested conditionals (`ConditionalNested`) and ungrouped prefix conditionals (`ConditionalUngrouped`); `ubi` is contextual (call-shaped `ubi(x)` stays a call when no `ergo` follows).
  - Retired spellings emit migration diagnostics: `? :` (`ConditionalQuestionColonRemoved`), 8-locale `sic` table (`ConditionalSicRemoved`), `praefixum(...)` parenthesized form (`ComptimeExpressionFormRetired`), `sparge` inside construction literals, retired complex call constructor, ASCII `<`/`>` comparisons, keyword membership/prefix `not`.
  - **JSON island refusal (`expr_json.rs:146-170`):** keys must be quoted strings; `true`/`false`/`null` match wire spellings literally (independent of Faber locale); integer magnitudes convert to `i64` **before** negation, so `-9223372036854775808` (`2^63`) is **refused** (`JsonIntegerUnderflow`), and `BigInteger` tokens are always rejected in JSON.
  - `insere "path"` is infallible after caller lookahead and performs no filesystem I/O. `capta { ... }` attaches no `cape`/`dum` tail (those belong to `fac`).
- **Existing tests / cases:** `expr_test.rs` (`117`), `tests/parser_expr_diagnostics.rs` (`3`), `tests/parser_ubi_conditional.rs` (`21`), `conditional_glyph_test.rs` (`7`), `ternary_removed_test.rs` (`4`), `coalesce_glyph_test.rs` (`13`), `big_integer_literal_test.rs` (`5`), `infinity_literal_test.rs` (`4`), `regex_literal_test.rs` (`4`), `tacet_literal_test.rs` (`2`), `nihil_binding_test.rs` (`6`), `math_atom_test.rs` (`3`), `math_word_test.rs` (`14`), `radical_glyph_test.rs` (`2`), `rounding_glyph_test.rs` (`3`), `inclusion_glyph_test.rs` (`5`), `membership_glyph_test.rs` (`10`), `membership_retired_test.rs` (`6`), `format_operator_test.rs` (`8`), `conversio_binary_operator_test.rs` (`3`), `shaped_conversion_test.rs` (`5`), `construction_source_test.rs` (`6`), `construction_spread_removed_test.rs` (`4`), `complex_constructor_retired_test.rs` (`3`), `typed_zero_test.rs` (`9`), `call_marker_test.rs` (`13`), `value_marker_test.rs` (`13`), `generic_call_test.rs` (`32`), `via_hint_test.rs` (`19`), `praefixum_test.rs` (`2`), `insere_test.rs` (`8`), `await_boundary_test.rs` (`20`), `name_hole_test.rs` (`13`), `lt_divert_regression_test.rs` (`10`), `max_min_disambiguation_test.rs` (`5`), `sum_disambiguation_test.rs` (`3`). A6 examples: `corpus/reference/reject/conversion-via-glyph-{assign,value}-{en,la}/main.fab`, `corpus/reference/operator-group/question-paren/chain-call{,-order}.fab`.
- **Missing evidence:**
  - *Unsupported:* `JSON` `-2^63` (`JsonIntegerUnderflow`), `BigInteger` in JSON, Faber keywords inside JSON island (`JsonFaberKeywordValue`), retired 8-locale `sic` conditionals, retired `praefixum(...)`, retired `? :` with multi-line then-branch (`retired_question_colon_ahead`).
  - *Unobserved in A6:* `expr_json.rs` `-2^63` boundary refusal and all 8 retired `sic` locale spellings are not confirmed in A6 corpus fixtures.
- **Destination leaf:** `#5016`.
- **Production callers:** `stmt.rs`, `decl.rs`, `types.rs` (via `Parser`).
- **Switchable unit / retirement blocker:** Internal subgrammar of `Parser`.

### G8 · Postfix Operations, Glyph Markers & `SuperscriptPower` (`#5016`, `#5217`)

- **Paths & symbols:**
  - `crates/radix-parser/src/expr/postfix.rs` (`parse_postfix_inner`, `parse_call_default`, `parse_call_postfix`, `parse_member_postfix`, `parse_index_postfix`, `parse_superscript_power_postfix`, `parse_transpose_postfix`, `parse_imaginary_postfix`, `parse_gradient_postfix`)
  - `crates/radix-parser/src/expr.rs` (`GLYPH_TRANSPOSE_METHOD = "__faber_glyph_transpose"`, `GLYPH_IMAGINARY_METHOD = "__faber_glyph_imaginary"`)
- **Observable decision / invariant:** Single left-to-right postfix loop preserves chaining (`a.b(c)[d]`, `evolve²(seed)`, `x² ³` = `(x²)³`). Tentative `<...>` commits as call type args only when `(` follows; otherwise rolls back via `checkpoint`/`restore`.
  - **`SuperscriptPower` (`#5217`):** `TokenKind::SuperscriptInt { negative, value }` emits a dedicated `ExprKind::SuperscriptPower(SuperscriptPowerExpr { object, negative, value, exponent_span })` instead of desugaring to a method call. `parse_postfix_inner` (`postfix.rs:178-183`) includes `ExprKind::SuperscriptPower(_)` alongside `Call(_)` and `Route(_)` when checking `TokenKind::UpTack` (`⊥`), keeping `x² ⊥ 0` on typecheck's `E1115` rather than regressing to parser `E0394`.
  - **Open asymmetry / bounded follow-up:** Unlike `SuperscriptPower`, `GLYPH_TRANSPOSE_METHOD` (`__faber_glyph_transpose`) and `GLYPH_IMAGINARY_METHOD` (`__faber_glyph_imaginary`) in `crates/radix-parser/src/expr.rs:65,73` still desugar to **lexically spellable** method names duplicated in `crates/radix-semantic-typecheck/src/typecheck/complex.rs:26` and `tensor_index.rs:49`. Not yet hardened against authored spoofing.
- **Existing tests / cases:** `expr_test.rs:3009` (`parses_superscript_integer_powers_precedence_and_adjacency`); A6: `corpus/reference/operator-group/superscript-power/superscript-power.fab` (`emitted`, `en`), `corpus/reference/operator-group/numerus/potentia-negative-exponent.fab`; plus `4` supplemental `#5217` `corpus/behavior/` fixtures (listed in the `#5217` section below, separate from A6).
- **Missing evidence:**
  - *Unobserved in A6:* `x² ⊥ 0` (`E1115` vs `E0394`), authored `__faber_glyph_power` spoofing (`en` & `la`), and authored `__faber_glyph_transpose` / `__faber_glyph_imaginary` spoofing.
  - *Follow-up gap:* Audit/harden `GLYPH_TRANSPOSE_METHOD` and `GLYPH_IMAGINARY_METHOD` under `#5016` (or a bounded sibling issue matching `#5217`).
- **Destination leaf:** `#5016` (with `#5014` for AST/visitor and `#5026`/`#5028`/`#5036`/`#5040` downstream).
- **Production callers:** `expr/precedence.rs` (via `Parser::parse_postfix`).
- **Switchable unit / retirement blocker:** Internal to `Parser`; AST variant switch requires updating `radix-syntax`, `radix-parser`, `radix-module/src/driver/target_policy.rs`, and `radix-semantic-lower`.

### G9 · Collections, Reductions, Maps, Scans, Sorts, Closures & Ranges (`#5017`)

- **Paths & symbols:**
  - `crates/radix-parser/src/expr/collections.rs` (`parse_carried_reduce_expr`, `parse_reduce_expr`, `parse_reduce_after_op`, `parse_map_source`, `parse_map_expr`, `parse_scan_expr`)
  - `crates/radix-parser/src/expr_closure.rs` (`parse_anonymous_fn_expr`, `at_retired_closure_do_wrapper`, `at_retired_closure_head`, `parse_closure_param_list_until`, `parse_closure_param`)
  - `crates/radix-parser/src/expr_range.rs` (`parse_implied_range`, `parse_reverse_range`, `starts_reverse_range`)
- **Observable decision / invariant:**
  - Implied zero-start ranges (`ante`/`usque`) synthesize `0` at an empty span `word_span.start..word_span.start` and refuse `∞`/`-∞` (`ImpliedRangeInfinityRefused`). Descending `retro` (`reverse`) ranges accept contextual `retro` even when the first bound is also named `retro`, and refuse `∞`/`-∞` bounds.
  - Anonymous closures require `functio(...)` (retiring `clausura` and bounded-lookahead `<args> ∴` heads without misdiagnosing parenthesized function types `(a, b) → T` or `return x ∴` / `x = y ∴`). Retired `∴ fac { ... }` wrapper reports `ClosureDoWrapperRetired`. Brace-starting JSON literals are distinguished from disallowed statement blocks after `∴`.
  - Reductions/carried reductions/maps/scans/sorts enforce binder ordering, disallow `while`/`until` in reductions, disallow comma in map heads, and validate `scan` operator/`total`/`order` clauses.
- **Existing tests / cases:** `carried_reducta_test.rs` (`4`), `reducta_test.rs` (`35`), `map_test.rs` (`4`), `scan_test.rs` (`9`), `sort_test.rs` (`10`), `implied_range_test.rs` (`10`), `range_argument_test.rs` (`21`), `itera_binder_regression_test.rs` (`66`), `itera_source_sort_test.rs` (`3`), `thread_directive_test.rs` (`8`).
- **Missing evidence:**
  - *Unsupported:* `ImpliedRangeInfinityRefused` on `ante`/`usque`/`retro` with `∞`/`-∞`, `ClosureDoWrapperRetired`, `ClosureBlockBody`, `ClosureHeadRetired`, reduction `while`/`until` refusal.
  - *Unobserved:* `at_retired_closure_head`'s bounded lookahead cutoff (`i >= 48` / `i < 45` at `expr_closure.rs:155,165,180,188`) is not verified by a dedicated corpus fixture.
- **Destination leaf:** `#5017`.
- **Production callers:** `expr/primary.rs`, `expr/precedence.rs`, `stmt.rs` (via `Parser`).
- **Switchable unit / retirement blocker:** Internal subgrammar of `Parser`.

### G10 · Pattern Matching Operands (`#5017`)

- **Paths & symbols:** `crates/radix-parser/src/pattern.rs` (`parse_patterns`).
- **Observable decision / invariant:** Arm-head pattern parser for `discerne` (`casu`), returning nonempty `Vec<Pattern>` in subject order. `aut` groups alternatives within one subject; `{` or `ergo` stays unconsumed for the arm body. Atoms: wildcards, selected literals, unresolved names/paths, or type expressions with optional alias/payload bindings. Retired comma separator emits `MatchPatternCommaRetired` and retains recovered syntax.
- **Existing tests / cases:** `pattern_test.rs` (`12`), `pattern_bind_alias_test.rs` (`4`), `discerne_separator_test.rs` (`18`).
- **Missing evidence:**
  - *Unsupported:* Comma-separated multi-subject patterns (`MatchPatternCommaRetired`), repeated pattern binder introducer (`PatternBinderRepeatedIntroducer`).
- **Destination leaf:** `#5017`.
- **Production callers:** `stmt.rs` (`parse_match_stmt`).
- **Switchable unit / retirement blocker:** Internal subgrammar of `Parser`.

### G11 · Declaration Dispatch, Bindings, Functions, Types, Imports & Annotations (`#5018`)

- **Paths & symbols:**
  - `crates/radix-parser/src/decl.rs` (`parse_stmt` at `:141`, statement dispatch and top-level/nested admission)
  - `crates/radix-parser/src/decl/annotations.rs` (`parse_annotations`, `parse_route_annotation`, `parse_braced_annotation`, `parse_cli_annotation`, `parse_command_annotation`, etc. — `49` helpers)
  - `crates/radix-parser/src/decl/bindings.rs` (`parse_var_decl`, `parse_var_decl_rest`, `parse_ref_decl`, `parse_typed_binding`, `parse_compile_time_initializer`, `parse_retired_static_decl`, `parse_conversion_assign_initializer`)
  - `crates/radix-parser/src/decl/blocks.rs` (`parse_block`, `parse_block_body`, `parse_generic_params{,_scoped}`, `parse_contract_ref`, `parse_type_param_domain`, `parse_generic_default`)
  - `crates/radix-parser/src/decl/functions.rs` (`parse_func_decl`, `parse_kernel_decl`, `parse_func_decl_after_head`, `parse_func_decl_scoped`, `parse_kernel_mode{,_tier}`, `parse_answer_decl`)
  - `crates/radix-parser/src/decl/imports.rs` (`parse_import_decl`, `parse_import_target`, `parse_import_sugar`, `parse_import_record`, `parse_braced_selective_import_members`)
  - `crates/radix-parser/src/decl/types.rs` (`parse_class_decl`, `parse_field_decl`, `parse_class_member`, `parse_interface_decl`, `parse_type_alias_decl`, `at_retired_abstractus_decl`, `at_retired_sub_clause`, `at_removed_link_modifier`)
  - `crates/radix-parser/src/decl_annotation.rs` (`parse_annotation_kind`)
- **Observable decision / invariant:**
  - Outer `Stmt` ID, span, annotations, and leading trivia attached in `decl.rs`; closing-brace `end_trivia` attached by block/class/schema parsers.
  - Enforces reader-locale sealing on annotations (`WrongLocaleAnnotation`), keywords (`WrongLocaleKeyword`), and import fields (`import_field_locale_test.rs`).
  - Retired declarations emit structured diagnostics: `abstractus`, `sub` inheritance, `link` field modifier, module-level `static`, `@ cursor` / `@ future`, `async main`, `await const`/`var`, `return await`, `async generator`, `@ kernel` annotation head (`KernelAnnotationHeadRetired`), `record` keyword (`RecordDeclKeywordUseClass`), `import private`, `optional` parameter syntax.
  - `ParseOptions::allow_bodyless_functions` applies across top-level functions, methods, and kernel heads; `nondum` provides a separate bodyless exemption even when the option is `false`.
- **Existing tests / cases:** `ad_annotation_test.rs` (`16`), `annotation_line_test.rs` (`15`), `annotation_locale_test.rs` (`34`), `binding_words_test.rs` (`32`), `callable_purity_test.rs` (`21`), `comma_law_test.rs` (`5`), `comma_law_matrix_test.rs` (`3`), `compile_time_local_test.rs` (`6`), `field_modifier_test.rs` (`23`), `import_binding_clause_test.rs` (`8`), `import_field_locale_test.rs` (`8`), `import_target_test.rs` (`19`), `inheritance_removed_test.rs` (`5`), `link_removed_test.rs` (`4`), `module_constant_test.rs` (`5`), `nested_declaration_test.rs` (`7`), `nondum_function_test.rs` (`15`), `nucleum_annotation_test.rs` (`20`), `nucleum_head_test.rs` (`12`), `open_route_test.rs` (`1`), `optional_parameter_retired_test.rs` (`5`), `region_decl_test.rs` (`12`), `schema_test.rs` (`14`), `selective_import_type_pattern_test.rs` (`6`), `static_decl_test.rs` (`10`), `three_shape_test.rs` (`8`), `union_conversion_test.rs` (`5`), `async_surface_retired_test.rs` (`12`), `allocator_surface_removed_test.rs` (`4`).
- **Missing evidence:**
  - *Unsupported:* All retired declarations/modifiers listed above (`async_surface_retired_test.rs`, `inheritance_removed_test.rs`, `link_removed_test.rs`, `static_decl_test.rs`, `optional_parameter_retired_test.rs`, `allocator_surface_removed_test.rs`).
  - *Unobserved in A6:* `ParseOptions::allow_bodyless_functions = true` library-header parsing is exercised by `radix-program-core/src/library.rs` rather than standard single-file A6 fixtures.
- **Destination leaf:** `#5018`.
- **Production callers:** `lib.rs::parse_program`, `decl/blocks.rs::parse_block_body`.
- **Switchable unit / retirement blocker:** Internal subgrammar of `Parser`.

### G12 · Control Flow & Executable Statement Blocks (`#5019`)

- **Paths & symbols:** `crates/radix-parser/src/stmt.rs` (`parse_if_stmt`, `therefore_wrong_context_error`, `parse_for_stmt`, `parse_for_guards`, `parse_loop_filters`, `parse_loop_clauses`, `parse_loop_binders`, `parse_coordinate_clause`, `parse_labeled_coordinate_clause`, `parse_switch_stmt`, `parse_match_stmt`, `parse_guard_stmt`, etc. — `59` fns, `50` `DiagnosticId`s).
- **Observable decision / invariant:** Branches (`si`/`sin`/`secus`), loops (`pro`/`dum`/`itera`), value/pattern dispatch (`elige`/`discerne`), transfers (`redde`/`frange`/`perge`/`iace`), error handling (`fac`/`cape`), assertions, entry blocks, and extraction. Branch-link trivia stays on its `sin`/`secus` clause. Control-flow legality (transfer targets, coverage, ownership, entry legality) is deferred to `radix-semantic`. Selected migration checks push errors and return recovered `Ok` syntax. **Depth-guard caveat (`stmt.rs` module doc):** not every local recursive helper charges `MAX_PARSE_DEPTH`.
- **Existing tests / cases:** `tests/parser_stmt_diagnostics.rs` (`3`), `fac_omnia_test.rs` (`20`), `return_thread_test.rs` (`3`), `stmt/fac_modifier_state_test.rs` (`1`), `mod_test.rs` (shared). A6 examples: `corpus/reference/reject/lockstep-and-retired/loop-{en,la}.fab`, `corpus/reference/keyword/itera-filum-control-flow/filum-control-flow.fab`, `corpus/reference/keyword/itera/apud-filum.fab`, `corpus/reference/keyword/itera/filum-nested.fab`.
- **Missing evidence:**
  - *Unsupported:* `AssertElseRejected`, `BinderConstRetired`, `ElseIfElseIf`, `EntryGeneratorRefused`, `AllocatorSurfaceRemoved` (`cura`).
  - *Unobserved:* Uncharged local helper recursion paths inside `stmt.rs` have no dedicated budget regression test.
- **Destination leaf:** `#5019`.
- **Production callers:** `decl.rs::parse_stmt`.
- **Switchable unit / retirement blocker:** Internal subgrammar of `Parser`.

### G13 · Specialized Space/Sum Declarations & Test-Suite Heads (`#5020`)

- **Paths & symbols:**
  - `crates/radix-parser/src/decl_space_sum.rs` (`parse_space_decl`, `parse_space_expr`, `parse_space_{union,inter,product,postfix,primary}`, `parse_space_type_arguments`, recovery boundaries — `26` fns, `34` `DiagnosticId`s; also sum-type `ordo`/`discretio` parsing)
  - `crates/radix-parser/src/decl_testsuite.rs` (`parse_describe_decl`, `parse_describe_body`, `parse_test_case`, `parse_test_modifiers` — **production** module mounted at `decl.rs:43`)
- **Observable decision / invariant:**
  - `spatium`/`space` declarations, axes, constraints, space expressions (union/intersection/product/postfix/primary), and `ordo`/`discretio` data-only sum types with `commune` shared fields (`ParseUnionVariantRedeclaresSharedField`).
  - `probandum`/`proba` suites, setup hooks (`praepara`/`praeparabit`/`postpara`/`postparabit`, `omnia` before `fiet`, rejecting `fiunt` because hooks complete once), and `DescribeInsideTest` rejection. Suite names are interned strings; hooks, tests, and nested suites live in separate vectors.
- **Existing tests / cases:** `space_decl_test.rs` (`27`), `sum_type_data_only_test.rs` (`6`), `union_commune_test.rs` (`3`), `describe_placement_test.rs` (`2`). A6 examples: `corpus/reference/keyword/spatium/space-in-test-section.fab` (fixed by `#5117`), `corpus/reference/concept/space-opt-3-4/space-opt-3-4.fab` (`#5165`), `corpus/reference/concept/space-opt-5-5/space-opt-5-5.fab` (`#5182`).
- **Missing evidence:**
  - *Unsupported:* `DescribeInsideTest`, `ParseUnionVariantRedeclaresSharedField`, `fiunt` hook modifier, methods inside `ordo`/`discretio` (`sum_type_data_only_test.rs`).
  - *Unobserved in A6:* `describe_placement_test.rs` nested-suite error paths and `decl_space_sum.rs` `SpaceBinderArity` / `SpaceAxisMissingDomain` recovery boundaries need explicit verification when `#5020` ports.
- **Destination leaf:** `#5020`.
- **Production callers:** `decl.rs:282-283` (`parse_test_case`, `parse_describe_decl`) and `decl.rs` (`parse_space_decl`, enum/union dispatch).
- **Switchable unit / retirement blocker:** Internal subgrammar of `Parser`; `proba` consumes `DescribeDecl`/`TestCase`/`TestModifier` directly from `radix-syntax`.

### G14 · Native Parser Audit Gate & Test Infrastructure (`#5021`)

- **Paths & symbols:**
  - `crates/radix-parser/src/test_support.rs` (`#[cfg(test)]`, `LatinTestPack`, `test_span_between`, `args_have_no_legacy_message`, `assert_args_have_no_legacy_message`)
  - `crates/radix-parser/src/test_support_test.rs` (`2`)
  - `crates/radix-parser/tests/{parser_expr_diagnostics,parser_stmt_diagnostics,parser_ubi_conditional}.rs` (`27` integration tests)
  - `crates/radix-parser/{Cargo.toml,hygiene.toml}`, `crates/radix-syntax/{Cargo.toml,hygiene.toml}`
- **Observable decision / invariant:** `test_support::LatinTestPack` is a minimal keyword-only Latin pack (not a full reader-locale pack) used exclusively under `cfg(test)`. Integration tests pin diagnostic identities and `ubi` conditional AST invariants across the public crate boundary.
- **Destination leaf:** `#5021` (audit gate over `#5014`–`#5020`).
- **Production callers:** None (`cfg(test)` and crate metadata only).
- **Switchable unit / retirement blocker:** Retired only after `#5021` parity audit clears every group above.

---

## `#5217` Deep-Dive · `SuperscriptPower` & Authored Method Spoofing

Commit `e8c7e0513b124336c8192d3d6dcd29a84f19963a` (`frontend: prevent method calls from impersonating superscript powers (#5190) (#5217)`) is the **only** commit between `b1b97ed8c5d1377fdfcd2a953d422cb807ca735f` and `3a46992891900a471f843ea20212d8cf8df988e2` touching `crates/radix-syntax`, `crates/radix-parser`, or `grammar/sources/source.fg`.

### End-to-End Pipeline & Affected Leaves

| Stage | Path & symbol | Observable contract | Owning leaf |
| --- | --- | --- | --- |
| Grammar | `grammar/sources/source.fg:1042-1044,2106-2110`, `grammar/sources/prose.en.md:2889` | `SUPERSCRIPT_INT` (`⁻? [⁰¹²³⁴⁵⁶⁷⁸⁹]+`), no ASCII `^`; prose updated to describe `SuperscriptPowerExpr` + `__faber_glyph_power:direct`. *(Minor drift: `source.fg:2109` comment still says "sugar for the `power` intrinsic".)* | `#5014` / `#5016` |
| Lexer | `crates/radix-lexer/src/scan.rs:928,1613-1650`, `crates/radix-lexer/src/token.rs:629` | Scans contiguous run into `TokenKind::SuperscriptInt { negative, value }` with full-token span covering leading `⁻` + digits (e.g. `⁻¹²`). Malformed runs (`⁻`, `⁻⁻²`, `²⁻³`) → `E2062`; overflow past `u64::MAX` → `E2063`. | `#5012` / B6 |
| Syntax & visitor | `crates/radix-syntax/src/ast.rs:1950,2784` (`SuperscriptPowerExpr`), `crates/radix-syntax/src/visit.rs:695,791` (`walk_superscript_power_expr`) | Dedicated AST node `{ object: Box<Expr>, negative: bool, value: u64, exponent_span: Span }`. Eliminates parser-level desugaring to `Call(Member(object, "__faber_glyph_power"), [arg])`. | `#5014` |
| Parser | `crates/radix-parser/src/expr/postfix.rs:99,178-183,451-468` (`parse_superscript_power_postfix`), `crates/radix-parser/src/expr.rs` (removed `GLYPH_POWER_METHOD`), `crates/radix-parser/src/lib.rs` (removed `power_marker_glyph_method`) | Emits `ExprKind::SuperscriptPower`. Includes `ExprKind::SuperscriptPower(_)` in `UpTack` (`⊥`) check so `x² ⊥ 0` reaches typecheck (`E1115`) instead of parser `E0394`. | `#5016` |
| Target policy | `crates/radix-module/src/driver/target_policy.rs:251` (`scan_rust_expr`) | Recurses into `&power.object`. | `#5016` / `#5028` |
| Name resolution | `crates/radix-semantic-lower/src/passes/resolve/expr.rs:266` | Resolves `&power.object` without creating a resolvable method name. | **`#5026`** |
| HIR lowering | `crates/radix-semantic-lower/src/lower/expr.rs:103,342,1905,2920-2959` (`lower_superscript_power`), `crates/radix-semantic-core/src/passes/shared.rs:30-35` (`GLYPH_POWER_MARKER = "__faber_glyph_power:direct"`, `normalize_power_glyph_name`) | Lowers to `HirExpressionKind::MethodCall(..., GLYPH_POWER_MARKER, [], [arg], None)`. The `:` makes it lexically unspellable in Faber identifiers/member names. Pre-interns `&power.value.to_string()` so float/decimal coercion preserves `FloatText`. Records `HirExprMarkKind::Glyph` and `member_name_spans.insert(id, power.exponent_span)` (keeping negative-exponent diagnostics such as `E0978` anchored on the full `⁻¹²` token). Removed `__faber_glyph_power` check from ordinary dotted-method lowering (`:1905`). | **`#5028`** |
| Typecheck & kernel | `crates/radix-semantic-typecheck/src/typecheck/{integer_range.rs:511,1425, intrinsics.rs:622,1131, rational.rs:265,301, reduction.rs:4550,4566}`, `crates/radix-semantic-kernel/src/passes/thread_independence.rs:1010`, `crates/radix-semantic/src/passes/typecheck/potentia_exponent_test.rs:96` | Distinguishes direct superscript (`GLYPH_POWER_MARKER`) from ordinary `.power(...)` and user-defined `.__faber_glyph_power(...)`. Enforces `E0547` / kernel reduction restrictions on genuine superscripts and rejects spoof attempts with variable exponents or inside kernel reductions. | **`#5036`** (plus E-series typecheck) |
| MIR lowering | `crates/radix-mir-lower/src/lower/runtime.rs:748`, `crates/radix-mir-lower/src/lower/runtime/numeric.rs:182` | Maps `GLYPH_POWER_MARKER` to `ScalarArithOp::DirectPow` (`direct = true`). | downstream MIR |
| Printer & FHIR | `crates/radix-hir-faber/src/expr/calls.rs:739-755` (`superscript_power_exponent`), `crates/radix-hir-faber/src/superscript_power_roundtrip_test.rs:271-489`, `crates/radix-hir-fhir/src/sexp_expr_test.rs:1386-1430` | Prints superscript form **only** for `"__faber_glyph_power:direct"`; ordinary user method `"__faber_glyph_power"` prints as `seed.__faber_glyph_power(2)` even when `ExprWitnessFlags::GLYPH` is present. FHIR s-exp wire round-trips the two markers distinctly. | **`#5040`** |

### Both Locales (`en` & `la`) & Supplemental `#5217` Fixtures (Separate From A6)

| Corpus path (supplemental, **not in A6**) | Locale | Expectation | Decision verified |
| --- | --- | --- | --- |
| `corpus/behavior/numerical-compositions/kernel-reduction-power-marker-spoof/main.fab` | `en` | `E0547` | Rejects authored `(x - q[[j]]).__faber_glyph_power(2)` inside a kernel reduction |
| `corpus/behavior/potentia/direct-numeric-power-reject-marker-spoof-en/main.fab` | `en` | `E0547` (`check_only`) | Rejects authored `x.__faber_glyph_power(n)` with variable exponent |
| `corpus/behavior/potentia/direct-numeric-power-reject-marker-spoof-la/main.fab` | `la` | `E0547` (`check_only`) | Rejects authored `x.__faber_glyph_power(n)` in Latin reader surface |
| `corpus/behavior/potentia/user-method-glyph-power-name-en/main.fab` | `en` | stdout `23` | Allows user class method `fn __faber_glyph_power(signed n)` without impersonating superscript power |

---

## Traced Decisions (Exit Verification)

### 1. Covered A6 Decision: `x²` and `r⁻¹` Postfix Superscript Power

- **A6 case ID:** `corpus/reference/operator-group/superscript-power/superscript-power.fab` (`en`, `emitted`, stdout `9\n0.5`).
- **Trace:** `source.fg:2110` (`superscript_power_suffix`) → `radix-lexer/src/scan.rs:1618` (`TokenKind::SuperscriptInt { negative: false, value: 2 }` for `²`; `{ negative: true, value: 1 }` with `exponent_span` covering `⁻¹`) → `radix-parser/src/expr/postfix.rs:451` (`parse_superscript_power_postfix`) emits `ExprKind::SuperscriptPower` → `radix-semantic-lower/src/passes/resolve/expr.rs:266` resolves `x` / `r` → `radix-semantic-lower/src/lower/expr.rs:2920` lowers to `MethodCall(..., "__faber_glyph_power:direct", ...)` with `HirExprMarkKind::Glyph`, pre-interned digit text, and `member_name_spans` → `radix-hir-faber/src/expr/calls.rs:754` prints `x²` and `r⁻¹`.
- **Owning leaves:** `#5014`, `#5016`, `#5026`, `#5028`, `#5036`, `#5040`.

### 2. Previously Unobserved / Negative Decision: Authored `__faber_glyph_power` Spoof & `x² ⊥ 0` `UpTack` Guard

- **Case IDs (not in A6):**
  - `corpus/behavior/potentia/direct-numeric-power-reject-marker-spoof-en/main.fab` (`en`, `E0547`)
  - `corpus/behavior/potentia/direct-numeric-power-reject-marker-spoof-la/main.fab` (`la`, `E0547`)
  - `corpus/behavior/numerical-compositions/kernel-reduction-power-marker-spoof/main.fab` (`en`, `E0547`)
  - `corpus/behavior/potentia/user-method-glyph-power-name-en/main.fab` (`en`, accepts and prints `23`)
  - Parser-only guard (no A6 reject case): `x² ⊥ 0` in `crates/radix-parser/src/expr/postfix.rs:178-183` preserving `E1115` instead of `E0394`.
- **Trace:** Authored `.__faber_glyph_power(...)` parses as an ordinary `ExprKind::Call(Member(...))` — **never** `ExprKind::SuperscriptPower`. Lowering (`crates/radix-semantic-lower/src/lower/expr.rs:1905`) no longer attaches `HirExprMarkKind::Glyph` or rewrites the name to `GLYPH_POWER_MARKER`. Typecheck/kernel checks treat it as an ordinary method call (rejecting non-existent numeric method calls with `E0547`, permitting user class methods named `__faber_glyph_power`). Printer (`crates/radix-hir-faber/src/expr/calls.rs:754`) refuses to render it as a superscript even when `GLYPH` presentation flag is set. Meanwhile, genuine `x² ⊥ 0` enters `parse_call_default` via `postfix.rs:182` so typecheck reports `E1115`.
- **Owning leaves:** `#5014`, `#5016`, `#5026`, `#5028`, `#5036`, `#5040` (with `#5016` + `#5021` owning an explicit `x² ⊥ 0` regression fixture).

---

## Post-A Change Reconciliation (`b1b97ed8c` → `3a4699289`)

`git log --oneline b1b97ed8c5d1377fdfcd2a953d422cb807ca735f..3a46992891900a471f843ea20212d8cf8df988e2 -- crates/radix-syntax crates/radix-parser grammar/sources/source.fg`:

```text
e8c7e0513 frontend: prevent method calls from impersonating superscript powers (#5190) (#5217)
```

| Commit / PR range | Touches `radix-syntax` / `radix-parser` / `source.fg`? | Reconciliation disposition |
| --- | --- | --- |
| `e8c7e0513` (`#5217`) | **Yes** (`ast.rs`, `visit.rs`, `expr.rs`, `expr/postfix.rs`, `expr_test.rs`, `lib.rs`, plus `grammar/sources/grammar.jsonl`, `prose.en.md`, `target_policy.rs`, semantic, FHIR, printer, emitters, 4 `corpus/behavior/` fixtures) | Fully inventoried above; 4 supplemental behavior fixtures kept separate from A6 (`2,344`). |
| Other commits in `b1b97ed8c..230637892` (`#5196`, `#5205`–`#5216`, `#5240`–`#5262`, `#5270`, `#5274`) | No | Belong to B8–B11, backend emitters, device tests, or docs per `#4989`. |
| `73d2ccae8` (`#5275`) — after `#4989`'s `230637892` | No | Docs/device calibration walkthrough (`docs/spaces/`, `crates/faber-device-tests/`). No parser delta. |
| `3a4699289` (`#5276`) — after `#4989`'s `230637892` | No | Sort tuple-key ordering fix (`crates/radix-mir-lower/src/lower/sort_keys.rs`, `crates/radix-semantic-typecheck/src/typecheck/sort_expr.rs`, 6 `corpus/behavior/` fixtures). No parser delta; assign to B9 (`#5267`) / `#5030`–`#5031`. |

---

## Grammar Cross-Check (`grammar/sources/source.fg`)

- `grammar/sources/source.fg:1042-1044` defines `SUPERSCRIPT_INT` matching `scan_superscript_int` (`E2062` malformed, `E2063` overflow, no `^`).
- `grammar/sources/source.fg:2106-2110` places `superscript_power_suffix` inside `call_expr` alongside `transpose_suffix` (`⊺`) and `imaginary_suffix` (`ⅈ`), matching `parse_postfix_inner`.
- **Minor drift found:** `grammar/sources/source.fg:2109` comment still reads `sugar for the 'power' intrinsic`, whereas `grammar/sources/prose.en.md:2889` was updated by `#5217` to `dedicated postfix SuperscriptPowerExpr (lowered to unspellable __faber_glyph_power:direct)`.

---

## Unresolved Gaps & Owning Leaves

| Gap | Classification | Owning leaf / follow-up |
| --- | --- | --- |
| `GLYPH_TRANSPOSE_METHOD` (`__faber_glyph_transpose`) & `GLYPH_IMAGINARY_METHOD` (`__faber_glyph_imaginary`) remain lexically spellable method markers (`expr.rs:65,73`) | Hardening follow-up (same class as `#5217`) | `#5016` (or bounded follow-up issue under Phase D/E/F) |
| `grammar/sources/source.fg:2109` comment drift vs `prose.en.md:2889` | Doc drift | `#5016` / `#5021` |
| `visit.rs` omits `Program.region`, `end_trivia`, annotations, modifiers, `EnumDecl` payloads, bare object keys, `TypeExpr` metadata, `TypeParam` kind | Partial visitor (documented in `visit.rs`) | `#5014` |
| `visit_test.rs` has no dedicated `SuperscriptPower` traversal test after `#5217` | Missing unit test | `#5014` / `#5021` |
| `x² ⊥ 0` (`E1115` vs `E0394`) has no A6 reject corpus fixture | Unobserved negative | `#5016` / `#5021` |
| `expr_json.rs` `-2^63` (`JsonIntegerUnderflow`), `BigInteger`, and Faber keyword wire refusals | Unobserved negative in A6 | `#5016` |
| `types.rs` intersection-tail recursion and `stmt.rs` local helper recursion do not charge `MAX_PARSE_DEPTH` | Unbounded recursion caveat | `#5015` / `#5019` |
| `claim.rs` skips unclaimed check when `budget_exhausted` and inherits `Visitor` no-op depth hook | Documented boundary | `#5014` |
| `at_retired_closure_head` lookahead cutoff (`i < 45` / `i >= 48`) | Unobserved boundary | `#5017` |
| `ParseOptions::allow_bodyless_functions = true` library-header mode | Unobserved in single-file A6 | `#5018` |
| Rust-only retired/tombstone/edition-purge tests have no A6 corpus join yet (B4 pending) | Cross-inventory join pending | `#5021` (with B4 `#5004`) |

---

## Complete Tracked-File Reconciliation (`166` / `166`)

### `crates/radix-syntax` (`15` files)

| File | Role | Group | `#[test]` count |
| --- | --- | --- | ---: |
| `crates/radix-syntax/Cargo.toml` | Manifest (excluded: metadata) | G14 | — |
| `crates/radix-syntax/hygiene.toml` | Hygiene config (excluded: metadata) | G14 | — |
| `crates/radix-syntax/src/annotation_keys.rs` | Production | G2 | — |
| `crates/radix-syntax/src/annotation_keys_test.rs` | Unit test | G2 | 4 |
| `crates/radix-syntax/src/annotation_promotion.rs` | Production | G2 | — |
| `crates/radix-syntax/src/ast.rs` | Production | G1 | — |
| `crates/radix-syntax/src/ast_test.rs` | Unit test | G1 | 4 |
| `crates/radix-syntax/src/braced_annotation.rs` | Production | G2 | — |
| `crates/radix-syntax/src/lib.rs` | Production | G1 | — |
| `crates/radix-syntax/src/span.rs` | Production | G1 | — |
| `crates/radix-syntax/src/span_test.rs` | Unit test | G1 | 2 |
| `crates/radix-syntax/src/trivia.rs` | Production | G1 | — |
| `crates/radix-syntax/src/type_heads.rs` | Production | G1 | — |
| `crates/radix-syntax/src/visit.rs` | Production | G3 | — |
| `crates/radix-syntax/src/visit_test.rs` | Unit test | G3 | 26 |

### `crates/radix-parser` — Manifests, Production & Test Helpers (`33` files)

| File | Role | Group |
| --- | --- | --- |
| `crates/radix-parser/Cargo.toml` | Manifest (excluded: metadata) | G14 |
| `crates/radix-parser/hygiene.toml` | Hygiene config (excluded: metadata) | G14 |
| `crates/radix-parser/src/c_family_recovery.rs` | Production | G4 |
| `crates/radix-parser/src/claim.rs` | Production | G5 |
| `crates/radix-parser/src/decl.rs` | Production | G11 |
| `crates/radix-parser/src/decl/annotations.rs` | Production | G11 |
| `crates/radix-parser/src/decl/bindings.rs` | Production | G11 |
| `crates/radix-parser/src/decl/blocks.rs` | Production | G11 |
| `crates/radix-parser/src/decl/functions.rs` | Production | G11 |
| `crates/radix-parser/src/decl/imports.rs` | Production | G11 |
| `crates/radix-parser/src/decl/types.rs` | Production | G11 |
| `crates/radix-parser/src/decl_annotation.rs` | Production | G11 |
| `crates/radix-parser/src/decl_generic_errors.rs` | Production | G6 |
| `crates/radix-parser/src/decl_space_sum.rs` | Production | G13 |
| `crates/radix-parser/src/decl_testsuite.rs` | Production (`decl.rs:43`) | G13 |
| `crates/radix-parser/src/deprecation.rs` | Production | G4 |
| `crates/radix-parser/src/error.rs` | Production | G4 |
| `crates/radix-parser/src/expr.rs` | Production | G7, G8 |
| `crates/radix-parser/src/expr/arguments.rs` | Production | G7 |
| `crates/radix-parser/src/expr/collections.rs` | Production | G9 |
| `crates/radix-parser/src/expr/postfix.rs` | Production | G8 |
| `crates/radix-parser/src/expr/precedence.rs` | Production | G7 |
| `crates/radix-parser/src/expr/primary.rs` | Production | G7 |
| `crates/radix-parser/src/expr_blocks.rs` | Production | G7 |
| `crates/radix-parser/src/expr_closure.rs` | Production | G9 |
| `crates/radix-parser/src/expr_conditional.rs` | Production | G7 |
| `crates/radix-parser/src/expr_json.rs` | Production | G7 |
| `crates/radix-parser/src/expr_range.rs` | Production | G9 |
| `crates/radix-parser/src/lib.rs` | Production | G4 |
| `crates/radix-parser/src/pattern.rs` | Production | G10 |
| `crates/radix-parser/src/stmt.rs` | Production | G12 |
| `crates/radix-parser/src/test_support.rs` | `#[cfg(test)]` helper (`lib.rs:2913`) | G14 |
| `crates/radix-parser/src/types.rs` | Production | G6 |

### `crates/radix-parser` — Unit & Integration Test Files (`118` files, `1,665` `#[test]` fns)

| File | Group | `#[test]` |
| --- | --- | ---: |
| `crates/radix-parser/src/ad_annotation_test.rs` | G11 | 16 |
| `crates/radix-parser/src/allocator_surface_removed_test.rs` | G11 | 4 |
| `crates/radix-parser/src/annotation_line_test.rs` | G11 | 15 |
| `crates/radix-parser/src/annotation_locale_test.rs` | G11 | 34 |
| `crates/radix-parser/src/ascii_habit_test.rs` | G4 | 22 |
| `crates/radix-parser/src/assoc_size_projection_test.rs` | G6 | 3 |
| `crates/radix-parser/src/async_surface_retired_test.rs` | G11 | 12 |
| `crates/radix-parser/src/await_boundary_test.rs` | G7 | 20 |
| `crates/radix-parser/src/big_integer_literal_test.rs` | G7 | 5 |
| `crates/radix-parser/src/binding_words_test.rs` | G11 | 32 |
| `crates/radix-parser/src/call_marker_test.rs` | G7 | 13 |
| `crates/radix-parser/src/callable_purity_test.rs` | G11 | 21 |
| `crates/radix-parser/src/carried_reducta_test.rs` | G9 | 4 |
| `crates/radix-parser/src/claim_test.rs` | G5 | 20 |
| `crates/radix-parser/src/coalesce_glyph_test.rs` | G7 | 13 |
| `crates/radix-parser/src/comma_law_matrix_test.rs` | G11 | 3 |
| `crates/radix-parser/src/comma_law_test.rs` | G11 | 5 |
| `crates/radix-parser/src/comment_preservation_test.rs` | G5 | 21 |
| `crates/radix-parser/src/comparison_ascii_retired_test.rs` | G4 | 7 |
| `crates/radix-parser/src/compile_time_local_test.rs` | G11 | 6 |
| `crates/radix-parser/src/complex_constructor_retired_test.rs` | G7 | 3 |
| `crates/radix-parser/src/conditional_glyph_test.rs` | G7 | 7 |
| `crates/radix-parser/src/construction_source_test.rs` | G7 | 6 |
| `crates/radix-parser/src/construction_spread_removed_test.rs` | G7 | 4 |
| `crates/radix-parser/src/contract_bound_test.rs` | G6 | 5 |
| `crates/radix-parser/src/conversio_binary_operator_test.rs` | G7 | 3 |
| `crates/radix-parser/src/deprecation_test.rs` | G4 | 9 |
| `crates/radix-parser/src/describe_placement_test.rs` | G13 | 2 |
| `crates/radix-parser/src/discerne_separator_test.rs` | G10 | 18 |
| `crates/radix-parser/src/dot_glyph_retired_test.rs` | G4 | 5 |
| `crates/radix-parser/src/emitted_issue_rows_test.rs` | G4 | 2 |
| `crates/radix-parser/src/enum_union_trivia_test.rs` | G5 | 9 |
| `crates/radix-parser/src/est_type_classification_test.rs` | G6 | 10 |
| `crates/radix-parser/src/expected_issue_test.rs` | G4 | 1 |
| `crates/radix-parser/src/expr_test.rs` | G7, G8 | 117 |
| `crates/radix-parser/src/fac_omnia_test.rs` | G12 | 20 |
| `crates/radix-parser/src/field_modifier_test.rs` | G11 | 23 |
| `crates/radix-parser/src/format_operator_test.rs` | G7 | 8 |
| `crates/radix-parser/src/generic_call_test.rs` | G7 | 32 |
| `crates/radix-parser/src/generic_float_param_test.rs` | G6 | 5 |
| `crates/radix-parser/src/generic_integer_param_test.rs` | G6 | 16 |
| `crates/radix-parser/src/implied_range_test.rs` | G9 | 10 |
| `crates/radix-parser/src/import_binding_clause_test.rs` | G11 | 8 |
| `crates/radix-parser/src/import_field_locale_test.rs` | G11 | 8 |
| `crates/radix-parser/src/import_target_test.rs` | G11 | 19 |
| `crates/radix-parser/src/inclusion_glyph_test.rs` | G7 | 5 |
| `crates/radix-parser/src/infinity_literal_test.rs` | G7 | 4 |
| `crates/radix-parser/src/inheritance_removed_test.rs` | G11 | 5 |
| `crates/radix-parser/src/inline_comment_test.rs` | G5 | 11 |
| `crates/radix-parser/src/insere_test.rs` | G7 | 8 |
| `crates/radix-parser/src/itera_binder_regression_test.rs` | G9 | 66 |
| `crates/radix-parser/src/itera_source_sort_test.rs` | G9 | 3 |
| `crates/radix-parser/src/latin_type_seal_test.rs` | G6 | 36 |
| `crates/radix-parser/src/line_start_comment_test.rs` | G5 | 5 |
| `crates/radix-parser/src/link_removed_test.rs` | G11 | 4 |
| `crates/radix-parser/src/lt_divert_regression_test.rs` | G7 | 10 |
| `crates/radix-parser/src/map_test.rs` | G9 | 4 |
| `crates/radix-parser/src/math_atom_test.rs` | G7 | 3 |
| `crates/radix-parser/src/math_word_test.rs` | G7 | 14 |
| `crates/radix-parser/src/max_min_disambiguation_test.rs` | G7 | 5 |
| `crates/radix-parser/src/membership_glyph_test.rs` | G7 | 10 |
| `crates/radix-parser/src/membership_retired_test.rs` | G7 | 6 |
| `crates/radix-parser/src/mod_test.rs` | G4, G12 | 284 |
| `crates/radix-parser/src/module_constant_test.rs` | G11 | 5 |
| `crates/radix-parser/src/name_hole_test.rs` | G7 | 13 |
| `crates/radix-parser/src/neq_glyph_retired_test.rs` | G4 | 3 |
| `crates/radix-parser/src/nested_declaration_test.rs` | G11 | 7 |
| `crates/radix-parser/src/nesting_budget_test.rs` | G4 | 19 |
| `crates/radix-parser/src/nihil_binding_test.rs` | G7 | 6 |
| `crates/radix-parser/src/non_trivia_index_test.rs` | G4 | 1 |
| `crates/radix-parser/src/nondum_function_test.rs` | G11 | 15 |
| `crates/radix-parser/src/nucleum_annotation_test.rs` | G11 | 20 |
| `crates/radix-parser/src/nucleum_head_test.rs` | G11 | 12 |
| `crates/radix-parser/src/numeric_wrapper_retired_test.rs` | G6 | 9 |
| `crates/radix-parser/src/open_route_test.rs` | G11 | 1 |
| `crates/radix-parser/src/optional_parameter_retired_test.rs` | G11 | 5 |
| `crates/radix-parser/src/ordering_glyph_retired_test.rs` | G4 | 8 |
| `crates/radix-parser/src/pages_test.rs` | G6 | 3 |
| `crates/radix-parser/src/pattern_bind_alias_test.rs` | G10 | 4 |
| `crates/radix-parser/src/pattern_test.rs` | G10 | 12 |
| `crates/radix-parser/src/praefixum_test.rs` | G7 | 2 |
| `crates/radix-parser/src/radical_glyph_test.rs` | G7 | 2 |
| `crates/radix-parser/src/range_argument_test.rs` | G9 | 21 |
| `crates/radix-parser/src/range_keyword_retired_test.rs` | G4 | 4 |
| `crates/radix-parser/src/reducta_test.rs` | G9 | 35 |
| `crates/radix-parser/src/regex_literal_test.rs` | G7 | 4 |
| `crates/radix-parser/src/region_decl_test.rs` | G11 | 12 |
| `crates/radix-parser/src/return_thread_test.rs` | G12 | 3 |
| `crates/radix-parser/src/rounding_glyph_test.rs` | G7 | 3 |
| `crates/radix-parser/src/scan_test.rs` | G9 | 9 |
| `crates/radix-parser/src/schema_test.rs` | G11 | 14 |
| `crates/radix-parser/src/selective_import_type_pattern_test.rs` | G11 | 6 |
| `crates/radix-parser/src/shaped_conversion_test.rs` | G7 | 5 |
| `crates/radix-parser/src/size_extent_test.rs` | G6 | 6 |
| `crates/radix-parser/src/slot_helpers_test.rs` | G6 | 12 |
| `crates/radix-parser/src/sort_test.rs` | G9 | 10 |
| `crates/radix-parser/src/space_decl_test.rs` | G13 | 27 |
| `crates/radix-parser/src/static_decl_test.rs` | G11 | 10 |
| `crates/radix-parser/src/stmt/fac_modifier_state_test.rs` | G12 | 1 |
| `crates/radix-parser/src/sum_disambiguation_test.rs` | G7 | 3 |
| `crates/radix-parser/src/sum_type_data_only_test.rs` | G13 | 6 |
| `crates/radix-parser/src/tacet_literal_test.rs` | G7 | 2 |
| `crates/radix-parser/src/ternary_removed_test.rs` | G7 | 4 |
| `crates/radix-parser/src/test_support_test.rs` | G14 | 2 |
| `crates/radix-parser/src/thread_directive_test.rs` | G9 | 8 |
| `crates/radix-parser/src/three_shape_test.rs` | G11 | 8 |
| `crates/radix-parser/src/typed_zero_test.rs` | G7 | 9 |
| `crates/radix-parser/src/types_diagnostic_test.rs` | G6 | 6 |
| `crates/radix-parser/src/types_test.rs` | G6 | 100 |
| `crates/radix-parser/src/underscore_name_test.rs` | G6 | 9 |
| `crates/radix-parser/src/union_commune_test.rs` | G13 | 3 |
| `crates/radix-parser/src/union_conversion_test.rs` | G11 | 5 |
| `crates/radix-parser/src/value_marker_test.rs` | G7 | 13 |
| `crates/radix-parser/src/via_hint_test.rs` | G7 | 19 |
| `crates/radix-parser/src/words_test.rs` | G6 | 3 |
| `crates/radix-parser/tests/parser_expr_diagnostics.rs` | G14 (G7) | 3 |
| `crates/radix-parser/tests/parser_stmt_diagnostics.rs` | G14 (G12) | 3 |
| `crates/radix-parser/tests/parser_ubi_conditional.rs` | G14 (G7) | 21 |
