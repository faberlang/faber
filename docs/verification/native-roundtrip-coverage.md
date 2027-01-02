# Native Frontend Roundtrip Coverage Map & Source Inventory Index (`#5004`)

Phase B · **B4** of epic `#23` (`#4989`). Companion Rust module:
[`crates/faber-corpus/src/native_roundtrip/coverage.rs`](../../crates/faber-corpus/src/native_roundtrip/coverage.rs)
(tests in [`coverage_test.rs`](../../crates/faber-corpus/src/native_roundtrip/coverage_test.rs)).

This document defines:

1. How B4 maps **real Rust stage observations** against the immutable Phase A
   (A6) baseline (`b1b97ed8c5d1377fdfcd2a953d422cb807ca735f`, `2,344`
   `corpus/reference` cases) without inferring execution from filenames.
2. How the **six independent source inventory files** (`#5264`–`#5269`) under
   `docs/verification/native-roundtrip/` join to B4 rows and C–F leaves
   (`#5005`–`#5045`).
3. How **post-A6 `#4989` changes** and non-reference suites (`behavior`,
   `product`, `device`, newer `reference` files) stay visible in a separate
   supplemental replay without altering the immutable A6 denominator.
4. Focused replay, full batch replay, and baseline-refresh rules.

> **Scope boundary:** `#5263` (B5) owns CLI wiring for
> `native_roundtrip coverage --baseline DIR --out DIR` and the combined
> full-suite Rust replay proof. B4 exports the library API in `coverage.rs` and
> registers only `pub mod coverage;` in `native_roundtrip/mod.rs` with zero
> cross-imports to unmerged B1–B3 modules.

---

## Pinned A6 Denominator (Immutable)

Authoritative published baseline:
[`docs/verification/native-roundtrip.md`](native-roundtrip.md) and
[`docs/verification/native-roundtrip-summary.json`](native-roundtrip-summary.json).

| Field | Pinned A6 Value |
| --- | --- |
| `git_revision` | `b1b97ed8c5d1377fdfcd2a953d422cb807ca735f` |
| `git_dirty` | `false` |
| `suite` | `corpus/reference` |
| `suite_revision` | `83cf3bf98f0007877a9ad698d3282a9776d0bb65` |
| `eligibility` | `eligible_green` |
| `manifest_sha256` | `173bab697abb66690a1893534214b6d63d117ec4d5931182a8fd9e9ba524c374` |
| `results_sha256` | `89355e7e43f89fedf62504c6200b7ce8831f1abcb9fb141776f55377c9ee5801` |
| `canonical_corpus_sha256` | `27dcfc82bd1833320567b5aad36d7cd0283d6d3d8a6254b88022becc243dfe32` |
| Total reconciled IDs | **`2,344`** (`1,460` `emitted` + `884` `expected_reject`) |
| By locale | `2,089` `en` (`1,349` emitted / `740` expected_reject) + `255` `la` (`111` emitted / `144` expected_reject) |
| Special sections | `8` with `+++ faber test` section; `4` test-only (no program body) |
| `[case.targets.faber] accepts = true` | `38` emitted cases (`21` post-eval `E1069` + `5` numeric specialization + `10` target-bound + `2` `E1438` imports) |
| `unique_blob_count` | `3,545` |

Reconciliation enforces **every one** of the `2,344` A6 IDs exactly once.
Note that two A6 files carry non-ASCII directory names
(`corpus/reference/reject/⇥/recovery-exit-arrow-reject.fab` and
`corpus/reference/reject/⊥/infallible-call-default-reject.fab`); inspect Git
trees with `-c core.quotepath=false` when verifying the raw file count
(`2,344` at `b1b97ed8c5d1377fdfcd2a953d422cb807ca735f`).

Because untracked bulk A6 snapshot artifacts (`manifest.jsonl`, `results.jsonl`,
`blobs/`) are not committed in Git and are absent from clean checkouts, full
2,344-case trace capture and independent replay are executed in `#5263` against
freshly verified A6 snapshots.

---

## Real Rust Stage Observation & Deterministic Smoke Selection

`coverage.rs` never infers execution or ownership from filenames. For every
case row in a verified snapshot:

1. **Snapshot verification (fail-closed):** Runs `snapshot::verify_snapshot`
   offline to validate schema versions, `complete = true`, `manifest_sha256`,
   `results_sha256`, sorted/unique/aligned rows, blob hashes, and re-derived
   outcomes.
2. **Pinned-input identity check:** When a source root is supplied (or inferred
   from the snapshot's enclosing Git checkout), hashes the pinned file bytes
   and rejects any mismatch against `manifest.jsonl`'s `input_sha256` with
   `CoverageBlockerKind::IdentityMismatch` (`TraceStatus::IdentityMismatch`).
   Missing files record `CoverageBlockerKind::MissingPinnedInput`.
3. **Real Rust stage tracing (`observe_source_bytes`):**
   - `peel_raw_source` for physical document sections (`toml`, `faber`,
     `faber test`, and auxiliary sections).
   - `prepare_format_session` + `lex_with_locale_pack` / `lex` for real lexer
     errors and locale-aware tokens.
   - `parse_with_options` + `SyntaxObserverVisitor` (`radix_syntax::Visitor`)
     recording exhaustive `syntax:stmt_*`, `syntax:expr_*`, `syntax:type_*`
     families and real `import:target_native:*`, `import:origin:*`, and
     `import:kind:*` declarations. Visitor depth overflow is reported honestly
     as `TraceStatus::Truncated` (and raises an `IncompleteEvidence` blocker).
   - `prepare_program_module_for_name` + `analyze_source` +
     `HirObserverVisitor` (`radix_hir::visit::HirVisitor`) recording exhaustive
     `hir:item_*`, `hir:stmt_*`, `hir:expr_*` families, real semantic fact
     tables (`may_fail`, `direct_failure`, `async`, `generator`,
     `requires_await`, `shape_obligations`, `shape_size_bindings`,
     `tensor_edge_policies`, `ordo_order`, `kernel_requirements`,
     `device_regions`, `kernel_eligibility`, `callable_discipline`,
     `local_constants`, `annotation_contracts`, `provenance`, `cli_program`,
     `discard_binding`, `library_bindings`, `library_items`), and real
     diagnostics (`phase`, `code`, `diagnostic_id`, `severity`).
4. **Deterministic smoke selection (`select_smoke_families`):**
   - Groups reconciled rows by every observed family key (`locale:*`,
     `outcome:*`, `stage:*`, `section:*`, `bound_target:*`,
     `target_override:*`, `printer:*`, `diag_phase:*`, `diag_code:*`,
     `warning_code:*`, `syntax:*`, `hir:*`, `import:*`, `semantic:*`).
   - Selects the lexicographically smallest `case_id` with `outcome == emitted`
     as `positive_case_id` and the lexicographically smallest `case_id` with
     `outcome == expected_reject` as `negative_case_id`.
   - Reports missing positive or negative coverage explicitly via
     `positive_missing_reason` / `negative_missing_reason`.
5. **Explicit blocked results:** Coverage returns `status = "blocked"` (with
   structured `CoverageBlocker` records) on any baseline fault, denominator
   mismatch (`!= 2,344`), non-reference suite, dirty tree, `--case` filter,
   revision mismatch, duplicate `case_id`, missing C–F owner, incomplete
   evidence (missing blobs, missing `source_errors`, missing traces when
   required, truncated AST walk), missing pinned input, SHA-256 mismatch, or
   mixed non-reference suite path (`corpus/behavior/`, `corpus/product/`,
   `corpus/device/`).

### Library API Handed to `#5263`

| Item | Signature / Purpose |
| --- | --- |
| `coverage` | `pub fn coverage(baseline_dir: &Path, out_dir: &Path) -> Result<CoverageSummary, String>` — backs `coverage --baseline DIR --out DIR` |
| `run_coverage` | `pub fn run_coverage(baseline_dir: &Path) -> Result<CoverageOutput, String>` |
| `run_coverage_with_options` | `pub fn run_coverage_with_options(options: &CoverageOptions) -> Result<CoverageOutput, String>` |
| `write_coverage_outputs` | `pub fn write_coverage_outputs(out_dir: &Path, output: &CoverageOutput) -> Result<(), String>` |
| `source_inventory_index` | `pub fn source_inventory_index(repo_root: Option<&Path>) -> Vec<SourceInventoryEntry>` |
| `observe_source_bytes` | `pub fn observe_source_bytes(case_id: &str, locale: &str, raw_bytes: &[u8], expected_sha256: &str, source_path: Option<&Path>, library_home: Option<&Path>) -> Result<ObservedStageTrace, String>` |
| `select_smoke_families` | `pub fn select_smoke_families(rows: &[CoverageRow]) -> Vec<SmokeFamilySelection>` |
| `map_owners_for_row` | `pub fn map_owners_for_row(row: &CoverageRow) -> Vec<String>` |

Persisted artifacts written by `write_coverage_outputs`:

- `coverage.jsonl` — sorted per-case `CoverageRow` records (keyed by `case_id`)
- `coverage_summary.json` — reconciliation verdict, denominators, counts, blockers, and supplemental exclusions
- `smoke_selection.json` — deterministic positive/negative smoke selections per observed family
- `source_inventory_index.json` — canonical six-document Rust inventory index (`#5264`–`#5269`)

---

## Six Independent Source Inventory Index (`#5264`–`#5269`)

All six independent inventories live under `docs/verification/native-roundtrip/`.
Each inventory joins to B4 coverage rows by **`rust_symbol_or_behavior_group + case_id`**.
File counts below reflect the checkout at `3a4699289` (`prod` excludes `*_test.rs`).

| Issue | Label | Inventory Document | Repo-Relative Rust Paths | File Counts (`prod` / `*_test.rs`) | Primary C–F Leaves |
| --- | --- | --- | --- | --- | --- |
| `#5264` | `input` | `docs/verification/native-roundtrip/input.md` | `crates/radix-diagnostics`, `crates/radix-semantic-catalog`, `crates/radix-locale`, `crates/radix-lexer`, plus frontmatter/section selection (`crates/radix-module/src/driver/source.rs`) | `9/6`, `4/0`, `2/2`, `12/14` | `#5007`–`#5013` |
| `#5265` | `parser` | `docs/verification/native-roundtrip/parser.md` | `crates/radix-syntax`, `crates/radix-parser` | `9/4`, `31/115` | `#5014`–`#5021` |
| `#5266` | `model` | `docs/verification/native-roundtrip/model.md` | `crates/radix-types`, `crates/radix-hir`, `crates/radix-semantic-core`, `crates/radix-semantic-lower` | `45/39`, `15/8`, `85/6`, `21/1` | `#5022`–`#5028` |
| `#5267` | `typecheck` | `docs/verification/native-roundtrip/typecheck.md` | `crates/radix-semantic-typecheck`, `crates/radix-intrinsics` | `100/19`, `2/5` | `#5029`–`#5034` |
| `#5268` | `passes` | `docs/verification/native-roundtrip/passes.md` | `crates/radix-semantic`, `crates/radix-semantic-facts`, `crates/radix-semantic-borrow`, `crates/radix-semantic-passes`, `crates/radix-semantic-kernel` | `4/513`, `27/3`, `10/6`, `30/0`, `37/7` | `#5035`–`#5037` |
| `#5269` | `printer` | `docs/verification/native-roundtrip/printer.md` | `crates/radix-hir-faber`, `crates/radix-format` | `21/48`, `7/43` | `#5038`–`#5045` |

### Mandatory Join & Gap Policy

- **Join key:** `rust_symbol_or_behavior_group + case_id` (using the exact
  suite-relative slash-separated `case_id` from `manifest.jsonl`).
- **Zero-row visibility:** Keep uncovered Rust branches, Rust-only unit
  assertions, and every post-A6 `#4989` change visible even when they match
  zero A6 `corpus/reference` rows.
- **No unowned gaps:** Every gap MUST name an owning C–F leaf (`#5005`–`#5045`)
  and the focused test to add (or an explicit out-of-scope backend/device
  owner).
- **Split oversized groups:** Before porting any group whose Rust surface is
  too large for one bounded PR (for example `crates/radix-semantic-typecheck`
  with 100 production files or `crates/radix-semantic-core` with 85 production
  files), split it into ordered sub-groups owned by distinct leaf PRs.

---

## C–F Leaf Ownership Matrix (`#5005`–`#5045`)

| Phase | Leaf | Title | Primary Observed Families / Scope |
| --- | --- | --- | --- |
| C | `#5005` | C1 · Scaffold target-neutral candidate and package smoke check | Candidate scaffolding |
| C | `#5006` | C2 · Read and emit bounded batch records inside the candidate | Batch protocol wiring |
| C | `#5007` | C3 · Represent spans, diagnostic identities and phase outcomes | `diag_phase:*`, `diag_code:*`, `warning_code:*`, `outcome:*`, `stage:*`, `bound_target:*`, `target_override:*` |
| C | `#5008` | C4 · Split source documents without losing their context | `section:toml`, `section:faber`, `section:test_only`, auxiliary `section:*` |
| C | `#5009` | C5 · Load sealed reader packs and resolve English and Latin spellings | `locale:*` |
| C | `#5010` | C6 · Introduce the per-unit interner and byte cursor | Scanner foundation |
| C | `#5011` | C7 · Run the first native scanner smoke batch through the protocol | `locale:*` scanner smoke |
| D | `#5012` | D1 · Scan identifiers, glyphs, trivia and operator boundaries | `diag_phase:lex` |
| D | `#5013` | D2 · Scan numeric and quoted literal families | `diag_phase:lex`, `syntax:expr_literal` |
| D | `#5014` | D3 · Introduce indexed syntax nodes, source anchors and parser recovery | `diag_phase:parse` |
| D | `#5015` | D4 · Parse type heads, generic arguments and shape syntax | `syntax:type_*` |
| D | `#5016` | D5 · Parse expression precedence, calls and postfix operations | Scalar/postfix `syntax:expr_*` |
| D | `#5017` | D6 · Parse collections, closures, ranges and pattern operands | `syntax:expr_array`, `object`, `tuple`, `closure`, `range`, `construct`, `reduce`, `carried_reduce`, `scan`, `map`, `sort`, `sort_keys` |
| D | `#5018` | D7 · Parse declarations, annotations and import contracts | Declaration `syntax:stmt_*`, `import:*` |
| D | `#5019` | D8 · Parse control flow, statement blocks and loop clauses | Control-flow `syntax:stmt_*` |
| D | `#5020` | D9 · Complete specialized reference heads and test-section parsing | `section:faber_test`, `syntax:stmt_describe`, `test`, `extract`, `entry` |
| D | `#5021` | D10 · Audit the complete native parser against the reference inventory | Full parser reconciliation |
| E | `#5022` | E1 · Own type and definition identities in one unit | `radix-types` identities |
| E | `#5023` | E2 · Add HIR node storage and presentation witnesses | `hir:item_*`, `hir:stmt_*`, `hir:expr_*` storage |
| E | `#5024` | E3 · Collect declarations and bind lexical scopes | `diag_phase:resolve` |
| E | `#5025` | E4 · Resolve reference imports and sibling test visibility | `import:*` |
| E | `#5026` | E5 · Resolve identifiers, nominal types and member spellings | `diag_phase:resolve` |
| E | `#5027` | E6 · Lower items, signatures and type uses to HIR | `hir:item_*` |
| E | `#5028` | E7 · Lower expressions, statements, patterns and control flow | `hir:stmt_*`, `hir:expr_*`, `diag_phase:lower` |
| E | `#5029` | E8 · Implement scalar typing, destinations and numeric operators | `diag_phase:typecheck` |
| E | `#5030` | E9 · Type calls, generics, member lookup and intrinsics | `diag_phase:typecheck` |
| E | `#5031` | E10 · Check aggregates, pattern binding and error channels | `semantic:may_fail`, `direct_failure`, `async`, `generator`, `requires_await` |
| E | `#5032` | E11 · Carry flow facts through indexing, guards and assignments | General `semantic:*` flow facts |
| E | `#5033` | E12 · Check shape witnesses, tensor access and reductions | `semantic:shape_*`, `semantic:tensor_*` |
| E | `#5034` | E13 · Check finite domains, space members and field access | `semantic:ordo_order` |
| E | `#5035` | E14 · Check ownership, mutation and region escapes | `semantic:provenance`, `diag_phase:analysis` |
| E | `#5036` | E15 · Preserve kernel, purity and execution-region diagnostics | `semantic:kernel_*`, `semantic:device_*`, `semantic:callable_discipline`, `diag_phase:analysis` |
| E | `#5037` | E16 · Sequence post-check passes and retain the analyzed snapshot | `semantic:local_constants`, `annotation_contracts`, `cli_program`, `discard_binding`, `library_*` |
| F | `#5038` | F1 · Start the HIR printer with a literal-return vertical slice | `printer:program_emitted` |
| F | `#5039` | F2 · Print scoped names, authored types and imports | `import:*` printing |
| F | `#5040` | F3 · Print operators, scalar expressions and calls | Scalar/call `hir:expr_*` printing |
| F | `#5041` | F4 · Print declarations, attributes and callable signatures | `hir:item_*` printing |
| F | `#5042` | F5 · Print statements, patterns, blocks and control flow | `hir:stmt_*` printing |
| F | `#5043` | F6 · Print aggregates, spaces and shaped expressions | Aggregate/shaped `hir:expr_*` printing |
| F | `#5044` | F7 · Restore presentation, test siblings and complete-document boundaries | `section:faber_test`, auxiliary `section:*`, `printer:canonical_*` |
| F | `#5045` | F8 · Wire typed HIR to the candidate and replay every reference family | Full candidate replay integration |

---

## Post-A6 `#4989` Changes (Kept Outside the A6 Denominator)

Between A6 (`b1b97ed8c5d1377fdfcd2a953d422cb807ca735f`) and HEAD (`3a4699289`):

- **`corpus/reference`:** `+2` `.fab` files added (NOT in the `2,344` A6 denominator):
  - `corpus/reference/concept/space-opt-7-3/space-opt-7-3.fab` (`#5250`)
  - `corpus/reference/concept/space-opt-7-4/space-opt-7-4.fab` (`#5275`)
- **`corpus/behavior`:** `54` changed `.fab` paths (48 through `230637892` + 6 through `3a4699289`, e.g., `#5276`).
- **`corpus/device`:** `14` changed `.fab` paths.
- **`corpus/product`:** excluded from A6 denominator.

| Merged Work (`#4989`) | Owning Leaves | Required Separate Evidence |
| --- | --- | --- |
| `#5217` (superscript powers vs method calls) | `#5014`, `#5016`, `#5026`, `#5028`, `#5036`, `#5040` | Trace genuine superscript syntax through visitors, resolution, lowering, kernel checks, and printing; cover lookalikes and spoof refusals |
| `#5244`, `#5245` (observed-group bounds, generic projection) | `#5022`, `#5030` | Review Rust tests even with zero corpus changes |
| `#5250` (cross-route space-opt controls) | `#5034`, `#5043`, `#5047` | Replay `corpus/reference/concept/space-opt-7-3/space-opt-7-3.fab` in the supplemental replay |
| `#5252`, `#5254`, `#5255`, `#5274`, `#5276` (decimal paging, named axis keys, optional/generic projection, union/tuple sort keys) | `#5030`, `#5031`, `#5033` | Reconcile with behavior and device cases separately |
| `#5253`, `#5261` (typed absence & checked predicates) | `#5022`, `#5029`, `#5035`, `#5036` | Trace through type tables, facts, and specialization |
| `#5256`, `#5259` (space membership, eval-order regression) | `#5029`, `#5034`, `#5040` | Include all seven space membership cases and both operand directions |
| `#5212`, `#5213`, `#5215`, `#5249`, `#5251`, `#5262`, `#5270` (downstream MIR/KIR/Rust fixes) | `#5047` + affected switches | Retain power, liveness, reduction, float order, tuple specialization, wide page bounds, and nullable map lookup controls |
| `#5196`, `#5211`, `#5257` (device coverage, empty/filtered groups) | `#5268`, `#5047` | Track independently of source acceptance |
| `#5275` (`space-opt-7-4` calibration docs/fixture) | `#5034`, `#5043`, `#5047` | Replay `corpus/reference/concept/space-opt-7-4/space-opt-7-4.fab` in the supplemental replay |

---

## Replay Workflows

### 1. Focused Replay (Single Case or Smoke Subset)

After `#5263` wires the CLI command, run a focused coverage/replay pass on one
pinned A6 case or family smoke selection without touching the full baseline:

```bash
# Verify a pinned A6 baseline offline first.
$BIN verify --baseline target/native-roundtrip/a6-run-1 --offline

# Generate coverage map, smoke selection, and inventory index.
$BIN coverage --baseline target/native-roundtrip/a6-run-1 --out target/native-roundtrip/coverage-a6

# Focused single-case replay (never overwrites the A6 denominator).
$BIN baseline --suite corpus/reference \
  --case corpus/reference/annotation/cape/receptio-air.fab \
  --out target/native-roundtrip/focused-cape-la
```

### 2. Full A6 Batch Replay (Immutable `2,344` Denominator)

```bash
# From a clean checkout of b1b97ed8c5d1377fdfcd2a953d422cb807ca735f:
./scripta/regen-fab-crates
cargo build --locked -p faber-corpus --example native_roundtrip
BIN=target/debug/examples/native_roundtrip

$BIN baseline --suite corpus/reference --out target/native-roundtrip/a6-run-1 --jobs 16
$BIN verify --baseline target/native-roundtrip/a6-run-1
$BIN coverage --baseline target/native-roundtrip/a6-run-1 --out target/native-roundtrip/coverage-a6
```

Require `coverage_summary.json` to report `status = "ready"`,
`total_cases = 2344`, `reconciled_once_count = 2344`, `duplicate_case_ids = []`,
and `blockers = []`.

### 3. Separate Supplemental Replay (Post-A6 Additions & Non-Reference Suites)

Never append post-A6 files, `corpus/behavior`, `corpus/product`, or
`corpus/device` cases into `a6-run-1` or `coverage-a6`. Record each
supplemental replay separately with all required identity fields:

| Field | Required Value |
| --- | --- |
| `origin_sha` | Exact HEAD commit SHA being evaluated (e.g., `3a46992891900a471f843ea20212d8cf8df988e2` or newer clean SHA) |
| `flags` | Exact Cargo features and CLI flags (e.g., `--no-default-features --features hir-faber`, `--route faber`, `--library-home native`) |
| `provider` | Exact binary path/SHA-256 and formatter mode (`in_process`) |
| `ids` | Explicit sorted list of supplemental IDs (starting with `concept/space-opt-7-3/space-opt-7-3.fab` and `concept/space-opt-7-4/space-opt-7-4.fab`, plus any scoped behavior/product/device IDs) |
| `expected_results` | Per-ID expected outcome (`emitted`, `expected_reject` with phase+codes, or backend execution control verdict) |

### 4. Baseline Refresh Policy

A6 remains immutable while Phase B–F progress. Any future baseline refresh
(moving away from `b1b97ed8c5d1377fdfcd2a953d422cb807ca735f`) requires:

1. **Old fingerprints:** `git_revision`, `suite_revision`, `manifest_sha256`,
   `results_sha256`, `canonical_corpus_sha256`, `locale_content_sha256`,
   `library_content_sha256`, and `runner_binary_sha256`.
2. **New fingerprints:** the matching complete tuple from a clean, two-replay
   byte-identical capture with online `verify`.
3. **Reviewed per-case diff:** every added, removed, or outcome-changed ID
   reconciled explicitly with owning PR/issue and zero unexplained residuals.

---

## Phase D Exit · D10 (`#5021`) Parse Driver & Inventory Reconciliation

Complete native end-to-end scan + parse driver:
[`native/radix-frontend/src/parse.fab`](../../native/radix-frontend/src/parse.fab)
(ready for Phase E16 `#5037`; existing C7 smoke path in `scan.fab` / `main.fab`
remains intact).

### Integration & Cross-Module Fixes Landed in D10

1. **Full scanner + literal dispatch:** `lex_section_full` wires all seven
   literal scanners from `native/radix-lexer/src/literal.fab`
   (`LitDoubleString`, `LitAsciiString`, `LitBacktickString`, `LitByteString`,
   `LitGuillemetString`, `LitRegexBody`, `LitNumber`) into
   `native/radix-lexer/src/scan.fab`'s `LiteralScanner` hook (superscript ints
   remain scanned directly in `scan.fab` with `E2062`/`E2063`). Matches Rust
   `radix_parser::parse_with_options`: stops before parsing on any lexer error
   and translates spans back to physical document offsets.
2. **Complete mutually recursive parser hooks:** `make_full_stmt_hooks()` and
   `make_full_special_hooks()` connect `block`, `stmt`, `decl`, `special`,
   `expr`, `types`, `aggregate`, and `pattern` (closing the gap where D7/D8's
   `DeclExprHooks.parse_aggregate` / `StmtExprHooks.parse_aggregate` returned
   `null`). Valid programs emit explicit `Unsupported` at `SourceAnalysis`;
   lex/parse failures emit `SourceError` with source-ordered diagnostics.
3. **Cross-package `E0470` import alias alignment:** resolved conflicting
   aliases blocking combined frontend compilation (`native/radix-lexer/src/scan.fab`:
   `cur`→`cursor`, `diag`→`diagnostic`; `native/radix-parser/src/aggregate.fab`:
   `expr`→`parser_expr`; `native/radix-parser/src/special.fab`: `decl`→`parser_decl`).
4. **Multi-implementor interface `E1744` fix:** converted `ExprHooks`
   (`native/radix-parser/src/expr.fab`, `decl.fab`, `stmt.fab`) and
   `AggregateHooks` (`native/radix-parser/src/aggregate.fab`) from single-file
   interfaces to function-field `class` bundles matching D7's `DeclHooks`,
   D8's `StmtHooks`, and D9's `SpecialHooks`.

### Reconciliation Against `#5264` (`input.md`) and `#5265` (`parser.md`)

| Inventory | Total Scope | Implemented & Wired in D10 | Explicitly Deferred / Out of D10 Scope (Owned) | Unclassified Gaps |
| --- | --- | --- | --- | ---: |
| `#5264` (`input.md`) | `62` primary files, `24` groups (`G1`–`G24`) | `G1`–`G3` (C3 `radix-diagnostics`), `G9`–`G11` (C5 `en`/`la` sealed packs), `G14`–`G20` (C6+D1+D2 `radix-lexer` + all 7 literal scanners), `G22`–`G23` (C4 `document.fab`) | `G4` legacy `spec.rs` (`#4990`), `G5` `fix.rs` splicing (migration follow-up), `G6`/`G8`/`G12` packless & template prose rendering + postcard codec (rendering follow-up), `G11` 12 translated packs + `he` shards + auto-detection (locale follow-up), `G13` `numeric_twins.rs` (`#5029`/`#5040`), `G16` 12-pack `foreign_surfaces.rs` (locale follow-up), `G18` `confusables_table.rs` + mixed-script screening (follow-up), `G21` corpus census ratchets (tooling-only), `G24` IR/Lean write-side splicers (cache follow-up) | **`0`** |
| `#5265` (`parser.md`) | `166` files (`15` `radix-syntax` + `151` `radix-parser`), `14` groups (`G1`–`G14`) | `G1`–`G3` (D3 `radix-syntax`), `G4`–`G5` (D3 `parser.fab`), `G6` (D4 `types.fab`), `G7`–`G8` (D5 `expr.fab` + `#5217`), `G9`–`G10` (D6 `aggregate.fab` + `pattern.fab`), `G11` (D7 `decl.fab`), `G12` (D8 `stmt.fab` + `block.fab`), `G13` (D9 `special.fab` + `test_section.fab`), `G14` (D10 `parse.fab` + `ParseStageTrace` + co-located replay) | `aggregate.fab` reduction/sort/scan AST-returning `ExprId` builders (`∑ from ...` in `kernel-reduction-power-marker-spoof/main.fab` stops at `E0357`, owner `#5017`); `decl.fab` binding type hook using `types.parse_type` (`allow_name_hole = false`) instead of `types.parse_type_before_name` (causes false `E0428` on whitespace-separated `let _ ? ← expr`, owner `#5018`/`#5015`); hardening `__faber_glyph_transpose` / `__faber_glyph_imaginary` markers (`#5016`); `source.fg:2109` comment drift (`#5016`/`#5021`); `types.fab` intersection-tail & `stmt.fab` local helper depth-budget caveats (`#5015`/`#5019`); `claim.rs` unclaimed-comment check & `visit.rs` omitted-field parity (`#5014`); full 2,344-case A6 batch replay against B4 snapshots (`#5263`/`#5045`) | **`0`** |

*(Note: Rust `crates/radix-parser` [22 production callers] and
`crates/radix-lexer` [579 production callers] remain authoritative; no Rust
crate is retired at D10 exit. Full 2,344-case A6 replay requires untracked B4
snapshot artifacts `manifest.jsonl`, `results.jsonl`, and `blobs/` owned by
`#5263`.)*

### D10 Co-Located Verification Replay (`parse.fab`)

Verified in `native/radix-frontend/src/parse.fab` (`+++ faber test`, run via
`faber test --library-home native native/radix-frontend/src/parse.fab`):

- **EN & LA full slices:** literals, types/generics/shapes, expressions/calls/postfix, collections, closures, loops, blocks, declarations, and annotations — zero lex/parse errors, explicit `outcome = unsupported` / `stage = source_analysis`.
- **Multi-section & test-only A6 fixtures:** `case/sections/program-and-tests.fab`, `case/sections/latin-sections.fab`, `case/sections/test-only-file.fab`, `keyword/spatium/space-in-test-section.fab` (original-document span translation and `test_section_count`/`test_case_count`/`space_count` verified).
- **`#5217` `SuperscriptPowerExpr` vs authored `__faber_glyph_power` (A6 + all 4 supplemental behavior fixtures kept separate from A6):**
  - `corpus/reference/operator-group/superscript-power/superscript-power.fab` (`>= 2` `SuperscriptPowerExpr`, `0` `__faber_glyph_power` member calls).
  - `corpus/behavior/potentia/direct-numeric-power-reject-marker-spoof-en/main.fab` (`0` `SuperscriptPowerExpr`, `1` `__faber_glyph_power` member call).
  - `corpus/behavior/potentia/direct-numeric-power-reject-marker-spoof-la/main.fab` (`0` `SuperscriptPowerExpr`, `1` `__faber_glyph_power` member call).
  - `corpus/behavior/potentia/user-method-glyph-power-name-en/main.fab` (`0` `SuperscriptPowerExpr`, `>= 1` `__faber_glyph_power` member call).
  - `corpus/behavior/numerical-compositions/kernel-reduction-power-marker-spoof/main.fab` (records current D6 `#5017` gap: `∑ from ...` emits `E0357` because `aggregate.fab` returns `ReduceSpec` metadata rather than `ExprId`; `0` `SuperscriptPowerExpr` emitted).
- **Special heads, patterns & JSON islands:** `enum`, `union`, `space`, `kernel`, `answer` route, `match`, `switch`, and JSON `{ "ok": true, "n": 1 }` parse with zero errors.
- **Malformed recovery & opt-in trace:** unterminated string stops at `lex` before parsing (`parse_error_count == 0`, `expr_count == 0`); malformed `fn` head recovers finitely with source-ordered `parse` diagnostics; `enable_trace = false` leaves `doc.trace == null` and matches `parse_batch_item`.

### Public API Exported by `native/radix-frontend/src/parse.fab` for `#5037`

- Types: `ParseStageTrace`, `ParsedSection`, `ParsedDocument`.
- Functions: `make_literal_scanner`, `lex_section_full`, `make_full_stmt_hooks`, `make_full_special_hooks`, `parse_section`, `parse_section_default`, `parse_document`, `parse_batch_item`, `parse_source_standalone`, `build_stage_trace`, `trace_summary_text`.

---

## Phase E Exit · E16 (`#5037`) Semantic Analyzer Coordinator & Post-Check Passes

End-to-end semantic analysis coordinator and post-check pass sequencer:
[`native/radix-semantic/src/analyze.fab`](../../native/radix-semantic/src/analyze.fab)
(package manifest [`native/radix-semantic/faber.toml`](../../native/radix-semantic/faber.toml),
`provider = "radix-semantic"`, ready for F8 `#5045` → `reemit.fab`).

*(Immutable A6 denominator `2,344` at `b1b97ed8c5d1377fdfcd2a953d422cb807ca735f`
is unchanged.)*

### Pass Sequence Implemented (Mirroring Rust `analyze_with_cli` for `Target::HirFaber`)

1. `builtins` — unit `TypeTable`, `ScopeTable`, and `radix-intrinsics:registry` setup
2. `collect` — declaration collection (`radix-semantic-lower:collect`, `#5024`)
3. `imports` — resolved external dependency bindings and sibling self-test visibility (`#5025`)
4. `resolve` — identifier, nominal type, and member resolution (`radix-semantic-lower:resolve`, `#5026`)
5. **Pre-lowering gate** — stops with `hir_module = null, ok = false` on any error except use-site-only misses (`E0503` `VariableUndefined`, `E0510` `UnknownIdentifier` emitted by `resolve.fab`, `E0530` `FunctionUndefined`, `E0547` `UnknownMethod`)
6. `lower_decl` — declaration and signature lowering (`radix-semantic-lower:decl`, `#5027`)
7. `lower_bodies` — statement, expression, and pattern lowering into one coherent `HirModule` (`radix-semantic-lower:stmt`, `#5028`)
8. **Post-lowering gate** — discards partial HIR (`hir_module = null, ok = false`) on any error
9. Semantic checkers in Rust production order: `typecheck_scalar` (`#5029`), `typecheck_calls` (`#5030` + `radix-intrinsics`), `typecheck_aggregate` (`#5031`), `typecheck_projection` (`#5286`), `facts_flow` (`#5032`), `typecheck_shaped` (`#5033`), `typecheck_spaces` (`#5034`), `typecheck_sort` (`#5287`), `facts_regions` (`radix-semantic-facts:origins`, incl. `#5253` context-scoped artifact fact restoration), `borrow` (`#5035`), `kernel` (`#5036`, legality/requirements gated error-free)
10. Post-check passes in exact Rust order: `lint` (`W0001`/`W0003`/`W0004`/`E0532`), `arena` (`E1965`/`E1969`/`E1970`/`E1971`), `statics` (`E0310` top-level binding rejection across `decl_items` `ItemVar` & `Constant`, direct cyclic `const` check, `keep_authored_constants = true` preserved for `HirFaber`), `complexity` (6-bucket `W0046` cognitive scorer with Cap2 boolean-run rule and depth-0 early-exit cost 0)
11. Deterministic source-order diagnostic sort (`span.start`, `span.end`, phase rank, code) and fail-closed `AnalyzedSnapshot.ok` (`hir_module != null && region_facts != null && !has_errors && !(warn_as_error && has_warnings)`)

### Cross-Package Import Alias Alignment (`E0470`)

To link all 17 Phase E library packages inside `native/radix-semantic/src/analyze.fab`
without `E0470` conflicts (unblocking F8 `#5045` as well), three minimal pure-alias
alignments were applied across sibling files (zero behavioral change):

- `radix-diagnostics:diagnostic` → bare `diagnostic` (matching `radix-lexer`, `radix-parser`, `radix-frontend`, `radix-semantic-core`, `radix-semantic-lower`, `radix-semantic-kernel`) in `radix-semantic-borrow/src/check.fab`, `radix-semantic-facts/src/origins.fab`, and `radix-semantic-typecheck/src/{aggregate,call,control,flow,scalar,shape,sort,space}.fab`.
- `radix-hir:module` → `let hir` in `radix-semantic-typecheck/src/{flow,space}.fab`.
- `./projection` → `let proj` in `radix-semantic-typecheck/src/shape.fab` (renaming 3 shadowed `case Resolved let proj` locals to `resolved_proj`).

### Reconciliation Against `#5266` (`model.md`), `#5267` (`typecheck.md`), and `#5268` (`passes.md`)

| Inventory | Wired in E16 (`analyze.fab`) | Explicit Follow-Ups / Out of E16 Scope (Owned) | Unclassified Gaps |
| --- | --- | --- | ---: |
| `#5266` (`model.md`) | `radix-types`, `radix-hir`, `radix-semantic-core:scope`, `radix-semantic-lower:{collect,resolve,types,decl,expr,stmt}` (single coherent `HirModule` + `HirPresentation`) | `FileInterface` cross-package snapshots, `annotation_contract`, `cli_program`, `embed_fold`, `radix_lane` companions, full `space_dependent`/`space_mapping` models (`#5025`/`#5027` follow-ups) | **`0`** |
| `#5267` (`typecheck.md`) | `radix-intrinsics:registry`, `radix-semantic-typecheck:{scalar,store,call,aggregate,control,projection,flow,shape,space,sort}` | Full recursive HIR-expression walking into `shaped`, `spaces`, and `sort` call sites (current E16 initializes registries and executes pass boundaries), `#5245`/`#5252`/`#5254`/`#5255`/`#5256`/`#5274`/`#5276` full corpus replay (`#5045`/B4), `W0074`/`W0075` warnings | **`0`** |
| `#5268` (`passes.md`) | `radix-semantic-facts:origins` (regions, provenance, `#5253` `restore_artifact_expr_facts_in_context`), `radix-semantic-borrow:check`, `radix-semantic-kernel:check`, post-check `lint`, `arena`, `statics`, `complexity` (`W0046`), `AnalyzedSnapshot` & `AnalyzedDocumentSnapshot` | Full `air_unroll`/`air_purity` probe-on-clones, `local_constants` scratch evaluation, `numeric_specialize` / `post_eval_float_store` (out-of-scope for `HirFaber`), `deprecation_use`/`compat`/`unit_step_loop`/`prefer_membership`/`confusable_ident`/`header_comment`/`leading_underscore`, `routes`, `live_receive_cursor_escape`, full 2,344-case A6 replay (`#5045`/`#5263`) | **`0`** |

### Public API Exported by `native/radix-semantic/src/analyze.fab` for `#5045`

- Constants: `DEFAULT_COMPLEXITY_BUDGET`, `DEFAULT_KERNEL_COMPLEXITY_BUDGET`, `SELF_TEST_SPECIFIER`.
- Types: `AnalyzeTarget`, `AnalyzeOptions`, `ImportBindingInput`, `AnalyzeInput`, `SiblingUnitInput`, `FunctionComplexityReport`, `LocalConstantFact`, `StaticCheckReport`, `ArenaCheckReport`, `LintCheckReport`, `AnalyzedSnapshot`, `AnalyzedDocumentSnapshot`.
- Functions: `default_hir_faber_options`, `target_preserves_authored_hir`, `sort_diagnostics_source_order`, `is_use_site_only_error`, `snapshot_has_errors`, `snapshot_diagnostic_codes`, `snapshot_error_codes`, `snapshot_warning_codes`, `analyze`, `analyze_program`, `analyze_with_sibling_test`.

---

## Phase F Exit · F8 (`#5045`) End-to-End Candidate Wiring & `#5269` Reconciliation

Complete end-to-end native roundtrip pipeline wired into the B1 batch worker:
[`native/radix-frontend/src/reemit.fab`](../../native/radix-frontend/src/reemit.fab)
(`run_native_roundtrip_source`, `reemit_batch_item`),
[`native/radix-frontend/src/batch.fab`](../../native/radix-frontend/src/batch.fab)
(`process_case_with_env`), and
[`native/radix-frontend/src/main.fab`](../../native/radix-frontend/src/main.fab)
(`batch` subcommand). C7 `scan.scan_document_smoke` remains intact so all
`scan.fab` smoke tests keep passing.

*(Immutable A6 denominator `2,344` at `b1b97ed8c5d1377fdfcd2a953d422cb807ca735f`
is unchanged.)*

### End-to-End Native Pipeline Wired in F8 (No Mocks, No Rust Calls)

1. **Peel & sealed locale selection** — `document.peel_document`, frontmatter
   locale-type check (`E0090`), and sealed `en`/`la` pack lookup
   (`E0087`/`E0088`/`E0089`), keeping `provenance.effective_locale = item.locale`
   and preserving document warnings in `source_diagnostics`.
2. **Lex & parse** — `parse.parse_section_default` (real `radix-lexer` +
   `radix-parser` hooks); stops on lex/parse failure and emits
   `outcome = "source_error"`, `stage = "source_analysis"`, `raw_program = null`,
   `post_source_diagnostics = []`, and `SectionEmitFlags` all `false`.
3. **Semantic analysis** — real `radix-semantic:analyze`
   (`default_hir_faber_options` with `keep_authored_constants = true`,
   `analyze_program` for program-only/test-only, `analyze_with_sibling_test`
   for mixed program + `+++ faber test`); stops on failure with
   `outcome = "source_error"`, `stage = "source_analysis"`,
   `analysis_ran = true, generator_invoked = false`.
4. **HIR re-emission** — `reemit_document_hir` across all 15 `radix-hir-faber`
   family modules (`FormatStyle.Canonical` by default, zero source-byte copying);
   printer failures emit `outcome = "failed"`, `stage = "emit"` with
   `post_source_diagnostics` kept separate from `source_diagnostics`.
5. **Fresh-session re-admission** — re-lexes, re-parses, and re-analyzes the
   emitted `raw_program` (and `raw_test`, resolved against the **generated**
   program, never the original source) using disjoint fresh unit IDs; failures
   emit `outcome = "failed"`, `stage = "revalidate"` with
   `post_source_diagnostics`.
6. **B1 response validation** — emits validated `CandidateCaseResponse` records
   (`outcome = "emitted"`, `stage = "complete"`, all `SectionEmitFlags` `true`,
   `generator_substituted = false`, LF-only JSONL ending in terminal `end`).

### Integration Fixes Landed During F8 Wiring

- `native/radix-semantic-lower/src/stmt.fab` — extracted
  `lower_default_case_body` to work around a `faber 1.44.0` MIR lowering error
  when passing narrowed optional `default_case.body` directly into
  `lower_if_body` (previously blocked `main.fab` `faber check`).
- `native/radix-semantic/src/analyze.fab`:
  - `lower_block_for_owner` now calls `hir.module_set_entry_explicit` so
    authored `main { ... }` / `incipit { ... }` blocks stay explicit in HIR
    presentation instead of spilling statements to top level (caught live by
    fresh-session re-admission emitting `E0310`).
  - Added `bind_sibling_imports_into_scopes` for `is_test_section = true` so
    sibling `+++ faber test` sections resolve `@ public` program exports during
    both initial analysis and fresh-session re-admission.

### Reconciliation Against `#5269` (`docs/verification/native-roundtrip/printer.md`)

| Scope | Tracked Files / Groups | Wired in F8 | Remaining Pre-Retirement Gaps / Owners | Unclassified Gaps |
| --- | --- | --- | --- | ---: |
| `crates/radix-hir-faber` + `crates/radix-format` (`#5269`) | `131` files (`71` + `60`), `8` groups (`G01`–`G08`), F1–F8 (`#5038`–`#5045`) | `G01`–`G08` native pipeline wired in `reemit.fab`, `batch.fab`, `main.fab` (`Canonical` raw bodies, EN/LA, mixed/test-only boundaries, `#5289` trivia, synthetic self-import stripping, `TestDecl` emission via `decl_mod.emit_proba_spec`, `@ public` / `@ internal` visibility annotations, fail-closed blank-output guard, fresh-session re-admission, B1 validation) | `Preserve`/`Compact`/`Common` + `--width` wrapping (`wrap_faber_source`), `HeaderOnly` / `recover_section_layout` / `E1978` signed-doc guard, `collision.rs` counterfactual attribution (`faber convert`), `MIGRATION_NORMALIZE_KERNEL_HEADS` (`radix-services::migrate::tier2`), `emit_from_analyzed` / `radix::faber_format`, full `check_structure` gate, `DescribeDecl` container emission, `meaning.rs` semantic equivalence judge | **`0`** |

### `#5217` End-to-End Status (Separate Supplemental Evidence Outside A6)

- `corpus/reference/operator-group/superscript-power/superscript-power.fab`
  (A6 fixture) parses cleanly through `run_native_roundtrip_source`
  (`parse_ok = true`, B1 response valid).
- Supplemental spoof fixtures (kept outside the immutable `2,344` A6 denominator):
  - `corpus/behavior/potentia/direct-numeric-power-reject-marker-spoof-en/main.fab`
    → rejected as `outcome = "source_error"`, `raw_program = null`, diagnostic
    `E0774` (`reason = "spoofed_compiler_power_marker"` from E7 lowering;
    parity note: Rust reports `E0547` from typecheck).
  - `corpus/behavior/potentia/direct-numeric-power-reject-marker-spoof-la/main.fab`
    → rejected as `outcome = "source_error"`, `raw_program = null`, diagnostic
    `E0774` (`reason = "spoofed_compiler_power_marker"`).

### B3 Controls & Real EN/LA Replay Results

Verified in `native/radix-frontend/src/reemit.fab` (`F8-01`–`F8-08`),
`native/radix-frontend/src/batch.fab`, and live `faber run` CLI execution:

- **EN roundtrip (`F8-01` + CLI `a_en.fab`):** `emitted` / `complete`,
  `fn add(signed a, signed b) → signed` + `main { ... }` preserved, fresh
  re-admission passed, B1 validated (`96` bytes, matching SHA-256).
- **LA roundtrip (`F8-02` + CLI `b_la.fab`):** `emitted` / `complete`,
  `functio adde(signatus a, signatus b) → signatus` + `incipit { ... }`
  preserved, fresh re-admission passed, B1 validated (`112` bytes, matching
  SHA-256).
- **Genuine rejects (`F8-03` + CLI `d_err.fab`):** parse failure, `E0510`
  undefined identifier, `E1040` return type mismatch, and `E1517`
  non-exhaustive match all report `outcome = "source_error"`,
  `raw_program = null`, `post_source_diagnostics = []`.
- **Mixed & test-only (`F8-04`, `F8-05`, CLI `c_mixed.fab`):** both sections
  pass analysis, reemit, fresh re-admission against the generated program, and
  B1 validation with synthetic self-import stripped. `raw_program` preserves
  `@ public` / `@ publica` (and `@ internal` / `@ interna`) visibility
  annotations via `analyze.snapshot_visibility_annotations`; `raw_test` emits
  lowered `TestDecl` bodies via `decl_mod.emit_proba_spec` and
  `analyze.TestBodyRecord`; and `reemit_program_with_surface` / `reemit_test_with_surface` (with `expect_nonempty` driven by `analyze.snapshot_expects_nonempty`) fail closed to
  `outcome = "failed"`, `stage = "emit"` if a non-empty analyzed section ever
  produces blank output.
- **B3 controls (`F8-07`):**
  - Setting `generator_substituted = true` on an `emitted` response is rejected
    by `response.validate_response_against_request` with `invalid_schema`.
  - Mutating `HirLiteral.Int(7)` → `HirLiteral.Int(99)` inside the analyzed
    `HirModule` changes emitted output from `return 7` to `return 99`, proving
    output derives from HIR rather than source copying.
- **Locale provenance (`F8-08`):** `item.locale` retained in
  `provenance.effective_locale` on frontmatter mismatch; unknown locale emits
  `E0088`.
- **Test suite status (`main.fab::test`):** `faber check --deny W0046`,
  `faber check -t clif`, `faber run` (`version` & full `batch` subcommand),
  and `faber test --library-home native native/radix-frontend/src/main.fab` all
  exit `0` (`92 passed; 0 failed; 0 blocked; 0 skipped` across `batch.fab`,
  `document.fab`, `imports.fab`, `main.fab`, `parse.fab`, `reemit.fab`
  including all `F8-01`–`F8-08`, `request.fab`, `response.fab`, and `scan.fab`
  including all C7 tests). `main.fab` calls route-backed `console.write_line` /
  `console.warn_line` inline inside `run_action` / `run_batch_action` instead
  of the `console.out` / `console.err` singletons to avoid a `faber 1.44.0` MIR
  test-link aggregate collision on `ConsoleOut {}`
  (`native/norma/src/console.fab:209`, bytes `7356..7369`) once
  `radix-semantic-lower:collect` enters the package dependency graph (and
  without adding top-level functions that shift MIR `DefId`s under `faber 1.44.0`).

### Switched vs Remaining Rust Callers (Retirement Blockers)

| Caller | Status | Blocker / Next Step |
| --- | --- | --- |
| `radix-frontend batch` (`native/radix-frontend/src/{main,batch,reemit}.fab`) | **Switched (MVP pipeline)** | Full 2,344-case A6 batch replay requires untracked B4 snapshots (`#5263`). |
| `faber format` CLI (`crates/faber-cli-core/src/commands/format.rs`) | Rust authoritative | Requires `Preserve`/`Compact`/`Common`, `--width`, `HeaderOnly`, layout recovery, `E1978`. |
| `faber convert` CLI (`crates/faber-cli-core/src/commands/convert.rs`) | Rust authoritative | Requires cross-locale projection and `collision.rs` counterfactual probing. |
| `radix-services::migrate::tier2` | Rust authoritative | Requires `MIGRATION_NORMALIZE_KERNEL_HEADS` normalizer. |
| `radix-module/src/codegen/faber/mod.rs` (`Target::HirFaber`) | Rust authoritative | Shared by `faber format`, `faber convert`, and `radix-format`. |
| `radix-format::compile::emit_from_analyzed` & `radix::faber_format` | Rust authoritative | Used by `radix-program` / `radix-program-mir` tests and public crate API. |
| Pinned A6 judge & corpus checks (`faber-corpus/src/native_roundtrip/*`, `external.rs`, `mesh/in_process_check.rs`) | Intentionally pinned to Rust | Must remain isolated from the native candidate during Phase B–F verification. |
| Tooling & hygiene (`tools/charon-import/tests/scale_clif_test.fab`, `crates/radix-hygiene/tests/trap_text_english.rs`) | Rust authoritative | Direct references to `crates/radix-hir-faber`. |
