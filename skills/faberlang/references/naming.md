# Naming and Compartmentalization (Seam 2 Wall)

Status: in force.

Goal: **one clean boundary between Faber's canonical Latin interlingua and the Rust compiler's English internal vocabulary**, so compiler maintainers and agents never translate mixed IR symbols, raw Latin strings never leak past the parser wall, and non-`la` user output never leaks raw canonical Latin.

This is the target policy, not a claim that the migration is complete. The
current ratchets in `naming_budgets.toml` retain substantial debt. An exact
zero in one scanner would prove only that scanner's stated coverage, not the
whole boundary. The migration remains open while its follow-up work is outstanding.

## Architectural rule: the Seam 2 wall

```text
locale/*/pack.toml ──► radix-lexer ──║ radix-parser ║──► radix-syntax (AST) ──► radix-semantic / radix-hir / radix-types / radix-mir ──║ radix-hir-faber & diagnostics ║──► User Locale
[ LATIN ZONE: Canonical Keys        ] [ ENTRY WALL ]    [ ENGLISH ZONE: Typed Compiler IR & Passes                                  ]  [ EXIT WALL: Projection        ]
[ & Lexical Token Identities        ] (Latin → EN)      [                                                                            ]  (EN → Latin Key → Locale)
```

1. **Latin Zone (Canonical Interlingua & Lexical Grammar):**
   - `locale/*/pack.toml` keys (`[keywords]`, `[types]`, `[intrinsics]`) and library canonical export keys (`native/norma/locale/`) remain Latin, with documented exceptions for universal mathematical, ML, and industry terms (`sin`, `matmul`, `relu`, `tensor`, `matrix`, `scan`, `json`, `ascii`).
   - `radix-lexer` (`keywords.rs`, `TokenKind`, `KeywordId`) owns the canonical Latin keyword and token registry.
   - `radix-semantic::locale` (`LocalePack`) owns the bidirectional projection tables (`surface <-> canonical Latin key`).
   - Static surface spec tables and projection methods (`radix-types/src/types.rs`, `radix-intrinsics/src/registry.rs`, `radix-semantic/src/builtins/faults.rs`) and diagnostic catalog arg keys (`radix-semantic/src/catalog*.rs`) are intended boundary locations for canonical Latin string keys. The scanner counts these files separately by role; a role is not proof that every literal is a justified boundary.
2. **Entry Translation Wall (`radix-parser`):**
   - `radix-parser` consumes Latin `radix-lexer` identities (`TokenKind` / `KeywordId`) and translates them once into strongly-typed, English-named `radix-syntax` AST nodes.
   - Built-in type heads and braced annotation families/fields become typed enums at or before the AST boundary rather than canonicalized Latin `Ident` strings.
   - No raw Latin keyword, type, or intrinsic string comparisons cross into the English Zone.
3. **English Zone (Compiler IR, Types, Semantics, Lowering & Backends):**
   - `radix-syntax`, `radix-types`, `radix-intrinsics` (internal Rust enums and IDs), `radix-hir` (and its FHIR wire tags), `radix-semantic`, `radix-mir*`, and all compiler backends speak uniform English.
   - Zero raw Latin string comparisons appear past the boundary.
   - **One language per enum:** no `pub enum` in the English Zone mixes Latin and English construct spellings among its variants.
4. **Exit Projection Wall (`radix-hir-faber` & Diagnostics):**
   - `radix-hir-faber` (`KeywordSurface`), diagnostic rendering (`LocalePack`), user-facing type formatting (`format_faber_type`), and `faber explain` project typed English IR constructs back through their canonical Latin keys into the active reader or diagnostics locale.
   - Non-`la` user-facing output never leaks raw canonical Latin.

## Rowless Latin and case verdicts

- **Rowless Latin words** (Latin words with no pack row) are English everywhere, including lexer tokens and module names:
  - `figura` → `shape`
  - `forma` → `template`
  - `octeti` → `bytes`
  - `exemplum`, `exempla`, `nativum`, `assertio`, `causa`, `genera`, `membrum`, `nexum`, `nuntius`, `punctum`, `structa`, `activatio` → their English equivalents.
- **`proba`** is a real keyword row in `locale/*/pack.toml` and stays Latin in packs and `radix-lexer`, while using English (`test`) everywhere below Seam 2. Product crate names (`radix`, `proba`, `norma`, `faber`) are exempt as product names.
- **Rust `PascalCase` consistency:** every Rust type and enum variant — including typed IDs generated or authored for snake-case pack keys (`solum_in` → `SolumIn`, `scan_order` → `ScanOrder`, `half_even` → `HalfEven`, `layer_norm` → `LayerNorm`) — uses standard Rust `PascalCase`.

## Definitions

- **Language construct:** an entry in a reader pack's `[keywords]`, `[types]`, or `[intrinsics]` table, or a Norma member with a `[[library_members]]` row. Its pack key is the canonical Latin interlingua identity (except for universal math/ML/industry keys).
- **Internal name:** the construct's English (`en` pack) spelling, used throughout the English Zone so one `rg` finds every place a concept is handled.
- **Surface spelling:** what an author writes in a given reader locale (`en` `thread`, `la` `filum`).
- **Everything else** (compiler mechanics, target and hardware concepts, data structures, tooling) is not a language construct and is named in English.

## R1. Identifiers (functions, types, variants, fields, locals, constants)

1. In the English Zone, a name that refers to a language construct uses its English internal name in every crate, front end and back end alike. Never the `la` spelling.
2. A name that refers to anything else uses English. Target concepts keep the target's own English term: a GPU thread is `thread`, a GPU kernel is `kernel`, a byte buffer is `bytes`, even where a Faber construct of similar meaning exists.
3. A rowless Latin word is never an identifier word (`octeti`, `forma`, `figura`, `exemplum`, `nativum`, `assertio`, etc.). Use the English word, or the internal name of the construct it means.
4. One identifier never contains both a construct's Latin and English spellings (`emit_filum_thread`, `HirOrdoEnum`, `CarriedReducta`). Pick the English internal name.
5. One `pub enum` in the English Zone never mixes Latin and English construct spellings across its variants (for example, `FieldModifier::{Fixum, Varia, Const}` or `FacModifier::{None, Omnia, Batch, Machina, Idonea}`).
6. When a back-end name is about the source construct (lowering it, refusing it), it uses the English internal name (`lower_reduce`). When it is about what the target produces, it uses the target word (`emit_thread_index`).

## R2. Test names

1. A test name follows R1: it describes behavior with English internal names and plain English.
2. A test whose subject is a particular surface names it with a locale marker word: `_la_`, `_en_`, or `latin` / `english` (`la_reader_accepts_fac_omnia`). Only such tests may name the non-internal spelling of a construct, and only when the spelling itself is under test.
3. Faber source inside a test string is input, not a Rust identifier: it may use the relevant locale's surface. A test that does not test a surface uses the product default surface (`en`), with an explicit `locale` header, so the fixture says which surface it is.
4. Test helpers are ordinary identifiers (R1).

## R3. Diagnostics

1. Flat `[EWI]nnnn` codes (`E0001`–`E9999`, `W0001`–`W9999`, `I0001`–`I9999`) are locale-neutral, 1-to-1 user- and corpus-visible identities (`faber explain <CODE>`, `diagnostics = [...]`). Once assigned in `crates/radix-diagnostics/src/registry.rs`, a code is immutable and never reused (removed codes move to `RETIRED_DIAGNOSTIC_CODES`).
2. Internal `DiagnosticId` enum variants in `registry.rs` use English `PascalCase` names.
3. Message and help text is per locale and lives only in the reader packs. The `en` pack is English prose and the `la` pack is Latin prose.
4. A message never hard-codes a keyword or type spelling. It uses a placeholder resolved through the reader's pack (`{filum}`, `{textus}`). This applies to compiler messages built in Rust (`catalog_syntax.rs`) and to runtime messages emitted into generated code (rendered in the program's locale, or neutral English type names if the runtime cannot know the locale).
5. The naming-hygiene test ratchets hard-coded `la` spellings outside placeholders in `locale/en/pack.toml` (`en_message_strings`, `6`) and Rust-built syntax messages (`rust_catalog_syntax_strings`, `5`), and enforces zero in projected `en` explain text (`en_explain_strings`; check `crates/radix-hygiene/tests/naming_budgets.toml` for live ceilings). The message scans match whole-word construct spellings of at least five characters plus the reviewed short spelling `ad`; other short spellings remain excluded to avoid ordinary English collisions. The pack count includes the English acronym AD (E1582), a counted false positive. Remediation is tracked by epic prior work. In explain prose, an identity word is spelled for the reader by backticking it (`` `itera` `` renders `for`); plain English is used where no identity applies.

## R4. Comments and docs

1. Prose is English.
2. A construct is named by its English internal name in backticks. On first mention in a file when the canonical key clarifies the link to packs or the lexer, add the Latin spelling once: `` `thread` (la `filum`) ``.
3. Latin words used as English prose ("the signatus value", "an octeti literal") are out of rule: quote the internal name or use English.

## R5. Files and modules

1. File and module names in the English Zone follow R1 (`shape.rs`, `template.rs`, `byte_literal.rs`, `string_literal.rs`, `conversion_route.rs`; `octeti_tensor_test.rs` is out of rule).
2. A companion test file is named for the module it tests (`<module>_test.rs`), so it inherits the module's name.
3. Product crate names are outside this rule (`radix`, `proba`, `norma`, `faber`).

## R6. The boundary: surface to identity

1. Surface spelling becomes typed identity in the Latin Zone and Entry Wall only:
   - reader packs (`locale/<lang>/pack.toml`, `native/norma/locale/<lang>/pack.toml`),
   - the lexical keyword registry (`crates/radix-lexer/src/keywords.rs`),
   - the locale projection layer (`crates/radix-semantic/src/locale.rs`), and
   - static surface spec tables (`crates/radix-types/src/types.rs`, `crates/radix-intrinsics/src/registry.rs`, `crates/radix-semantic/src/builtins/faults.rs`).
   Nothing past the parser wall sees a raw surface spelling or matches raw canonical Latin strings.
2. Typed identity becomes surface spelling in the Exit Wall only: diagnostic rendering (`LocalePack` / `catalog*.rs`), user-facing type formatting (`format_faber_type`), `explain_locale`, and the Faber source emitter (`crates/radix-hir-faber` via typed `KeywordId` / `KeywordSurface`).
3. The current literal ratchets count exact string literals equal to a distinct canonical Latin keyword, type, or intrinsic spelling with boundary files counted separately, and Latin words of five or more characters embedded in otherwise-English literals. Each is a candidate for review: a literal can be a dispatch leak, a compatibility or diagnostic contract, or an incidental match. The count alone does not classify its meaning. Short spellings other than the reviewed message stem `ad` stay out of the message scans because they collide with ordinary English, and the product name/compatibility extension `proba` is a named fragment boundary, not a silent file exemption.

## R7. Corpus case paths

Paths are case IDs: `legacy-redirects.toml`, suite manifests, and Rust tests key on them.

1. **One language for paths: the English internal vocabulary.** Kind and term directories and file stems are English internal names or English words (R1). Glyph terms keep their English lexer-sourced slugs. A path never mixes both spellings (`summa/summa-en-no-thread.fab` is out of rule).
2. **The surface is declared, not implied.** Every `.fab` carries `locale = "…"` in its header. The path does not say `en` for the default surface.
3. **Twins pair by name.** A case written in more than one surface keeps one stem in one directory: `<stem>.fab` is the product-default (`en`) source, `<stem>.<locale>.fab` (`thread.la.fab`, `main.th-TH.fab`) the others.
4. **Finding a case from any locale.** `faber explain <spelling> [--locale x]` maps a surface spelling to the term, and `faber explain --list` / `faber corpus list` enumerate all terms and reference paths.
5. **Renames are moves with redirects.** Renaming a case renames its ID; the same commit updates every Rust reference and records the old path in the moved-cases table so history joins across the rename.

## Applying the rule

Check each symbol and literal against its zone:

1. **In the Latin Zone** (`locale/*/pack.toml`, `radix-lexer`, `radix-semantic::locale`, static `*_SPECS`): canonical Latin keys live here (in `PascalCase` for Rust types/variants such as `TokenKind` and `KeywordId`).
2. **In the English Zone** (`radix-syntax` downward): use English internal names, zero raw Latin string literals and embedded Latin words, zero rowless Latin stems, zero mixed Latin/English identifiers, and zero mixed-language or entirely Latin `enum` definitions outside a named boundary.
3. **In diagnostics and user-facing output:** never emit raw canonical Latin to non-`la` users; project through the active `LocalePack` or `{key}` placeholders.

## Proof (`radix-hygiene`)

`cargo test --locked -p radix-hygiene --test naming_hygiene` enforces monotonic count-only-falls ratchets in `crates/radix-hygiene/tests/naming_budgets.toml`:

| Budget key | Enforces |
| --- | --- |
| `mixed_pair_identifiers` | Rust declarations containing both the `la` and `en` spelling of a construct |
| `rowless_latin_identifiers` | Rust declarations containing rowless Latin stems (`octeti`, `forma`, `figura`, etc.) |
| `zone_latin_string_literals` | Raw canonical Latin keyword/type/intrinsic string literals (ordinary and raw strings) in English Zone crates outside the separately counted boundary files |
| `zone_latin_boundary_literals` | Exact literals in the six projection, spec and catalog boundary files (`468`) |
| `zone_latin_literal_fragments` | Latin words of at least five characters embedded inside otherwise-English literals in English Zone crates; exact literal matches counted above are excluded |
| `mixed_language_enums` | Production `pub enum` definitions in English Zone crates mixing Latin and English variants |
| `mixed_language_enums_private` | Production non-`pub` enums in English Zone crates mixing Latin and English variants |
| `latin_only_enums` | Production enums whose variants are entirely canonical Latin, excluding the explicit `FrameTypeKind` locale-projection boundary |
| `en_message_strings` | Hard-coded `la` spellings outside placeholders in `locale/en/pack.toml` (`6`) |
| `rust_catalog_syntax_strings` | Hard-coded `la` spellings outside placeholders in `catalog_syntax.rs` (`5`) |
| `en_explain_strings` | Bare `la` spellings rendered in `en` explain text (`0`) |

Six Seam 2 keys have an exact `*_public` companion: `zone_latin_string_literals`,
`zone_latin_boundary_literals`, `zone_latin_literal_fragments`,
`mixed_language_enums`, `mixed_language_enums_private`, and `latin_only_enums`.
The private checkout is held to the private ceiling, and the exported tree
(which omits private crates) is held to the measured `*_public` count. The
three locale-text keys (`en_message_strings`, `rust_catalog_syntax_strings`,
`en_explain_strings`) are not Seam 2 scans and have no `*_public` companion:
both checkouts are held to the same single budget.

The Seam 2 production scans cover Rust under `crates/*/src`, excluding
`radix-lexer` and test, example, and bench files. The exact literal scan
compares complete literal values against vocabulary derived from selected locale rows.
The six files in `SEAM2_LATIN_BOUNDARY_FILES` are counted separately, not exempted.
The fragment scan counts canonical Latin words of five or more characters inside
any other production literal; it does not match shorter spellings (`per`,
`non`), does not inspect arbitrary Latin outside the locale vocabulary, and keeps
`proba` as the named product/compatibility boundary, so a composite containing
`proba` is not fragment-counted. Ordinary-English collisions with canonical
stems (`genus`, `valor`) are counted and classified as debt, not exempted. The
enum scans detect mixed public and `pub(...)` enums, mixed non-`pub` enums, and
entirely Latin enums; the only enum boundary is `FrameTypeKind` in `locale.rs`.
The identifier ratchets scan a broader workspace, including tests and runtime,
and count declarations rather than unique names. They therefore cannot be
compared directly with the production scans. Identifier ratchets hold the
exported tree to a `*_public_floor`, a lower bound rather than an exact count,
because the export omits private backends and generator trees. Public-export
and private-tree budgets are distinct for the six Seam 2 gates: each compares
the private checkout with its exact private ceiling and the exported tree with
its exact `*_public` count. The public counts are measured by running the same
test in an exported tree; both sides ratchet in both directions, so a count
that falls must be lowered.

To reproduce the detailed candidates on the current checkout:

```bash
SEAM2_INVENTORY=1 cargo test --locked -p radix-hygiene --test naming_hygiene -- --nocapture --test-threads=1 > seam2-inventory.log 2>&1
```

Records containing `SEAM2` have a tab-separated category, path (and line plus
one-based occurrence number for a literal), and spelling or declaration. The
occurrence number distinguishes repeated copies of the same literal on one
line, which may have different roles. Identifier records number repeated
declarations of the same name within each file and add a fifth field with the
matched spelling pairs or rowless stems. `literal-candidate` is counted by the
ratchet and requires contextual classification; `literal-boundary-projection`,
`literal-boundary-spec`, and `literal-boundary-catalog` classify counted
boundary-file occurrences. The role takes precedence over wire-tag reporting. `literal-wire-tag` highlights a serde rename in the same-line segment
preceding that literal, after any preceding scanned literal; it is a reporting
heuristic, not a Rust attribute parser, and does not exempt it from the budget.
`literal-fragment` rows add the base classification, the literal, and the
matched stems; boundary-file fragments are counted too.
`enum-mixed`, `enum-mixed-private`, `enum-latin-only`, `identifier-mixed`, and
`identifier-rowless` enumerate the current ratchet findings. Run the same
command in a public export to inventory its distinct tree. A report is a
candidate list, not a proof that every match is a defect or that unreported
code conforms.

Residual exclusions are explicit and auditable. The six `SEAM2_LATIN_BOUNDARY_FILES`
files own bidirectional projection tables, static surface specs, or diagnostic
catalogs; their matches are counted, including diagnostic fallback debt. `proba` is the only fragment boundary (product name and `.proba` case
extension). `FrameTypeKind` is the only latin-only enum boundary. Short Latin
spellings below five characters other than the reviewed message stem `ad` remain
out of the message scans, and their pre-existing identifier false positives stay
counted in `crates/radix-hygiene/audits/2026-11-30-identifier-false-positives.tsv`
rather than being suppressed. Persisted wire tags remain counted, not exempt.
Remediation for the measured debt is tracked by Seam 2 epic prior work.

### Wave-three audit snapshot (2026-11-30)

This is dated evidence from the tree named below, not a statement of current
budgets. The current gates count its exact-literal, fragment, private-enum, and
latin-only-enum findings; the snapshot exists to classify and link that debt.

On the tree based on `e79fc12207`, the report recorded the following after
removing stale duplicate type-module copies. These are counts of findings, not
counts of proven defects. The public export was scanned separately with the
same test in an isolated hygiene-only workspace. The table is refreshed to the
current tree (base `7ceac9883c`, after the radix-semantic enum renames); the
2026-11-30 counts were 1,897/720 literals, 56/32 mixed enums, 10/9 Latin-only
enums, 126/84 mixed-pair declarations and 220/143 rowless declarations.

| Report category | Private | Public |
| --- | ---: | ---: |
| Counted exact Latin literal candidates | 1,609 | 719 |
| Candidates in then-exempt files (now counted) | 458 | 458 |
| Mixed enum candidates | 51 | 31 |
| Entirely Latin enum candidates | 6 | 5 |
| Mixed-pair declarations (whole workspace) | 125 | 84 |
| Rowless declarations (whole workspace) | 219 | 142 |

The five largest HIR emitter crates account for 1,088 counted private literal
candidates: Go 303, TypeScript 289, Rust 199, Python 174, and Swift 123.
For example, canonical method-string dispatch in `radix-hir-go/src/expr/call.rs`
is an English-zone leak. By contrast, the canonical-to-English fault-type
projection in `radix-runtime-contract/src/trap.rs` is a compatibility boundary
whose behavior must be preserved, and `"proba"` used as a legacy filename
extension in `crates/faber/src/package/mod.rs` is an incidental scanner match.
`FrameTypeKind` in `radix-semantic/src/locale.rs` belongs to the locale
boundary; the radix-semantic enums outside it now carry English variants. A
short `Ad` stem can denote automatic differentiation, so an enum match alone is
not a verdict.

The full per-location inventory is reproducible with the command above. The
dated tables below classify the captured candidates and then-exempt-file contents; locate snapshot rows by file and literal, not stale line numbers.
Follow-up work covers emitter dispatch, other literals and boundaries, the
remaining enums (codegen-shared and wire vocabularies, `DirectionalViewKind`,
private sessile enums such as `FaultFamilyKind`), the identifier findings, and
detector coverage. Those findings must be resolved before the migration can be
closed.

The first classified slice is recorded in
[`2026-11-30-emitter-literals.tsv`](../../../crates/radix-hygiene/audits/2026-11-30-emitter-literals.tsv).
It covers all 571 counted occurrences in five high-volume emitter files on
`f64d11b9f6`: 555 intrinsic-dispatch leaks, one nominal-identity leak, eight
canonical names used in Python diagnostic output, and seven generated-runtime
member spellings that must be treated as compatibility boundaries. The latter
are not permission to retain raw-name dispatch elsewhere. The table identifies
individual occurrences even when a dispatch comparison and emitted runtime
spelling appear on the same line.

The separate
[`2026-11-30-runtime-contracts.tsv`](../../../crates/radix-hygiene/audits/2026-11-30-runtime-contracts.tsv)
classifies 77 counted occurrences in the runtime fault and ABI tables: 23 in
diagnostic type-name projection, 27 stable fault identities, and 27 ABI runtime
keys. These are boundaries to preserve while improving the typed interface,
not evidence that an entire source file should be exempt. A third table,
[`2026-11-30-conversion-traps.tsv`](../../../crates/radix-hygiene/audits/2026-11-30-conversion-traps.tsv),
classifies 123 conversion-path occurrences: 116 inputs to the diagnostic
projection, one stable fault identity, and six unlocalized outputs. In the six,
`type_word` passed the canonical `verba` or `paginae` through unchanged, so the
trap could render those words instead of English `words` or `pages`. The
2026-12-02 remediation slice
([`2026-12-02-remediation-slice-1.tsv`](../../../crates/radix-hygiene/audits/2026-12-02-remediation-slice-1.tsv))
repaired them: `type_word` now maps `verba` → `words` and `paginae` → `pages`,
`CALLER_LABELS` carries both, and `corpus/behavior/words/trap-list-to-words-text`
and `corpus/behavior/pages/trap-list-to-pages-text` pin the English renders
end to end. The same slice widened the scanner to composite literals of at most
two tokens whose trailing token is an la-only `[types]` spelling (the label
shape `"ranged lista"`); the six `ranged lista` projection sites and two
`faber perf` `"geomean ratio"` report labels it exposed are classified in the
slice table. These eight occurrences also remain in the independent fragment
ratchet; the private raw-literal count rose by eight, and the same public delta
is derived from the export path policy pending an export scan. Composite
literals ending in an la-only *keyword* spelling stay
uncounted by that rule (for example `opaque genus`-shaped strings whose final
word is a keyword row), a recorded boundary rather than a silently narrowed
one. The slice also removed the dead `binop_to_rust` `intra`/`inter` token arms
in `radix-hir-rust` (membership routes to dedicated emitters before the token
map) and recorded the four stale `reads_list_end` `intrinsic-dispatch-leak`
rows as fixed upstream by the typed `IntrinsicId::from_canonical_key`
predicate.

The [2026-12-03 slice 2](../../../crates/radix-hygiene/audits/2026-12-03-remediation-slice-2.tsv) fixes 28 private emitter refusal labels, including Go and Swift. Remaining slices include shared label-map consolidation, Python conversion and sparse construct labels, Swift union case compatibility, and identity dispatch.

[`2026-11-30-dispatch-and-diagnostics.tsv`](../../../crates/radix-hygiene/audits/2026-11-30-dispatch-and-diagnostics.tsv)
classifies 176 more occurrences: 155 intrinsic-dispatch leaks, 12 Python
diagnostic-output leaks, eight nominal-identity leaks, and one raw annotation
key comparison.

[`2026-11-30-identity-and-loss-output.tsv`](../../../crates/radix-hygiene/audits/2026-11-30-identity-and-loss-output.tsv)
accounts for another 165: 136 raw identity-dispatch uses and 29 diagnostic-output
uses. The latter include source-inventory keys passed into source-loss
diagnostics (`E0043`–`E0049`) and Go lift-error labels. The first five tables account for 1,112 of the 1,897 private counted literal
candidates; the continuation tables below classify the remainder.

The continuation table
[`2026-11-30-projections-and-dispatch.tsv`](../../../crates/radix-hygiene/audits/2026-11-30-projections-and-dispatch.tsv)
classifies another 224 occurrences against the same snapshot. It distinguishes
name and policy dispatch, unlocalized diagnostic or generated-output spellings,
and the existing runtime, measurement, locale, and portable-interface
contracts. For example, Swift's canonical union case names are pinned by
emitter tests and therefore need a compatibility decision as well as a
localization fix. The remaining shell entry fallbacks are classified below after checking all embedded locale packs. The six
literal tables now account for 1,336 of 1,897 counted private candidates.

[`2026-11-30-emitter-extensions.tsv`](../../../crates/radix-hygiene/audits/2026-11-30-emitter-extensions.tsv)
accounts for 79 additional occurrences: method dispatch, diagnostic labels,
generated Rust union-variant names, projected conversion labels, and two
TypeScript interval-runtime member spellings. The runtime member names are
compatibility boundaries; generated union names are user-visible and need a
localization and compatibility decision. The seven literal tables now account
for 1,415 of the 1,897 counted private candidates.

[`2026-11-30-reports-and-typecheck.tsv`](../../../crates/radix-hygiene/audits/2026-11-30-reports-and-typecheck.tsv)
classifies 114 more occurrences in AIR, semantic linting, emitters, CLI
diagnostics, type checking, and `faber doc`. It records name-dispatch and
diagnostic/report-output leaks separately from five Faber emitter locale
projection keys. The latter have a canonical fallback whose reachability on a
valid non-Latin pack still needs proof. The eight literal tables now account
for 1,529 of the 1,897 counted private candidates.

[`2026-11-30-targets-and-entry.tsv`](../../../crates/radix-hygiene/audits/2026-11-30-targets-and-entry.tsv)
classifies another 80 target, MIR, and entry-routing occurrences. It separates
47 raw identity matches and seven diagnostic/generated-output leaks from
measurement, MIR-dump, runtime, diagnostic-projection, and preparse entry
boundaries; two `.proba` extension checks are incidental matches. Two Rust operator spellings are classified separately below, with output reachability still requiring proof. The nine literal tables account for 1,609 of 1,897 counted private
candidates in the snapshot.

[`2026-11-30-parser-and-exhaustiveness.tsv`](../../../crates/radix-hygiene/audits/2026-11-30-parser-and-exhaustiveness.tsv)
classifies 36 parser and exhaustiveness occurrences. Twenty pass canonical
spellings into diagnostic output; the rest are stable diagnostic keys or
locale-projection inputs. For example, explicit diagnostic
arguments take precedence over pack words, so passing `"ceteri"` as the
`keyword` argument can render Latin in English help. Preserve argument names
and diagnostic codes when repairing values. The ten literal tables now account for
1,645 of 1,897 counted private candidates.

The final three literal tables classify the remaining 252 occurrences:
[`2026-11-30-remaining-dispatch-and-boundaries.tsv`](../../../crates/radix-hygiene/audits/2026-11-30-remaining-dispatch-and-boundaries.tsv)
(136), [`2026-11-30-diagnostics-and-boundaries.tsv`](../../../crates/radix-hygiene/audits/2026-11-30-diagnostics-and-boundaries.tsv)
(99), and [`2026-11-30-final-literal-candidates.tsv`](../../../crates/radix-hygiene/audits/2026-11-30-final-literal-candidates.tsv)
(17). Together the tables cover all 1,897 counted candidates in this snapshot,
in addition to the 454 then-exempt-file occurrences below, now counted separately. They distinguish raw
dispatch, diagnostic and generated-output leaks from locale projection, file
formats, reports, and runtime/ABI compatibility boundaries. The two Rust range
operator strings may reach generated output; their exact reachability needs
proof before a fix. The three shell `incipit` fallback values cannot be reached
with the current embedded readers: a feature-gated test verifies every embedded
pack has a nonempty entry keyword. Revisit this if the set of readers changes.
These classifications record review findings, not authorization to change any
wire format, runtime symbol, or report contract without compatibility work.

After rebasing on `225a30e1d7`, the private inventory has the same counts.
The [`rebased location map`](../../../crates/radix-hygiene/audits/2026-11-30-rebased-location-map.tsv)
records 376 scanner occurrences whose identical source lines moved; each maps
back to its original classified occurrence. Enum and identifier identities are
checked separately.

[`2026-11-30-enum-candidates.tsv`](../../../crates/radix-hygiene/audits/2026-11-30-enum-candidates.tsv)
accounts for all 56 mixed and 10 entirely Latin enum candidates in that private
snapshot. Three are locale-projection boundary types; 63 retain Latin names in
compiler enums. Eleven of those 63 require particular care for FHIR, FMIR,
portable-interface, diagnostic-identity, or runtime contracts. For example,
`DeviceEffectBoundaryKind::Ad` means automatic differentiation, while its
`Sermo` variant is the actual Latin holdover. The table records each enum's
variants and the relevant compatibility caveat; it does not authorize changing
wire tags, fault IDs, or runtime symbols.

[`2026-11-30-allowlisted-files.tsv`](../../../crates/radix-hygiene/audits/2026-11-30-allowlisted-files.tsv)
classifies all 454 exact matches hidden by the six file-wide exemptions in this
snapshot; those files are now counted. Eleven are leaks: four raw method comparisons in `reads_list_end`,
six missing-argument fallbacks that emit canonical Latin keywords in direct
English diagnostics, and one `ad` statement branch whose English message
hardcodes the canonical spelling. The other 443 are identified as catalog,
typed type, locale, diagnostic-key, or fault-identity boundaries. This is an
accounting of the scanner's exact matches, not evidence that those whole files
are safe or that the scanner catches every unlocalized message.

[`2026-11-30-identifier-false-positives.tsv`](../../../crates/radix-hygiene/audits/2026-11-30-identifier-false-positives.tsv)
records 46 declaration occurrences whose *reported match* is not a violation:
11 ordinary English `per`/`step` pairs, 22 ordinary English `non`/`not` pairs,
and 13 uses of the universal mathematical term `signum`. A false positive for
one matched pair does not certify every other word in that declaration. The
two parser cases where `non` actually names the Faber token are not included.

[`2026-11-30-identifier-candidates.tsv`](../../../crates/radix-hygiene/audits/2026-11-30-identifier-candidates.tsv)
accounts for the other 300 mixed-pair or rowless declaration occurrences:
269 naming leaks and 31 product, file-format, or Latin-zone keyword boundaries.
Eighteen of the naming leaks occur in runtime production code and require an
API compatibility audit before changing them. Together the two identifier
tables account for all 126 mixed-pair and 220 rowless occurrences in the
private snapshot; a declaration may appear in both categories.
