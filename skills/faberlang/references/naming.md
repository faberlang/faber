# Naming and Compartmentalization (Seam 2 Wall)

Status: in force.

Goal: **one clean boundary between Faber's canonical Latin interlingua and the
Rust compiler's English internal vocabulary**, so compiler maintainers never
translate mixed IR symbols, raw Latin strings never leak past the parser wall,
and non-`la` user output never leaks raw canonical Latin.

This is the target policy, not a claim that the migration is complete. Current
monotonic ceilings in `crates/radix-hygiene/tests/naming_budgets.toml` retain
measured legacy debt. Reaching zero in one scanner proves only that scanner's
coverage, not the whole boundary.

## Architectural rule: the Seam 2 wall

```text
locale/*/pack.toml ──► radix-lexer ──║ radix-parser ║──► radix-syntax (AST) ──► radix-semantic / radix-hir / radix-types / radix-mir / radix-lir / radix-kir ──║ radix-hir-faber & diagnostics ║──► User Locale
[ LATIN ZONE: Canonical Keys        ] [ ENTRY WALL ]    [ ENGLISH ZONE: Typed Compiler IR & Passes                                                           ]  [ EXIT WALL: Projection        ]
[ & Lexical Token Identities        ] (Latin → EN)      [                                                                                                    ]  (EN → Latin Key → Locale)
```

1. **Latin Zone (Canonical Interlingua & Lexical Grammar):**
   - `locale/*/pack.toml` keys (`[keywords]`, `[types]`, `[intrinsics]`) and
     library canonical export keys (`native/norma/locale/`) remain Latin, with
     documented exceptions for universal mathematical, ML, and industry terms
     (`sin`, `matmul`, `relu`, `tensor`, `matrix`, `scan`, `json`, `ascii`).
   - `crates/radix-lexer` (`keywords.rs`, `TokenKind`, `KeywordId`) owns the
     canonical Latin keyword and token registry.
   - `crates/radix-semantic/src/locale.rs` (`LocalePack`) owns bidirectional
     projection (`surface <-> canonical Latin key`).
   - Six boundary files — `crates/radix-semantic/src/locale.rs`,
     `crates/radix-intrinsics/src/registry.rs`,
     `crates/radix-types/src/types.rs`,
     `crates/radix-semantic/src/builtins/faults.rs`,
     `crates/radix-semantic/src/catalog_syntax.rs`, and
     `crates/radix-semantic/src/catalog_semantic.rs` — hold projection tables,
     static surface specs, and diagnostic catalogs; the scanner counts them
     separately (`zone_latin_boundary_literals`) rather than exempting them.
2. **Entry Translation Wall (`crates/radix-parser`):**
   - Consumes Latin `radix-lexer` identities (`TokenKind` / `KeywordId`) and
     translates once into strongly-typed, English-named `radix-syntax` AST nodes.
   - Built-in type heads and braced annotation families/fields become typed
     enums at or before the AST boundary rather than raw Latin `Ident` strings.
3. **English Zone (Compiler IR, Types, Semantics, Lowering & Backends):**
   - `radix-syntax`, `radix-types`, `radix-intrinsics` (internal Rust enums/IDs),
     `radix-hir`, `radix-semantic`, `radix-air*`, `radix-mir*`, `radix-lir*`,
     `radix-kir*`, and all backends speak uniform English.
   - Zero raw Latin string comparisons cross the wall.
   - **One language per enum:** no `pub enum` in the English Zone mixes Latin
     and English construct spellings among its variants.
4. **Exit Projection Wall (`crates/radix-hir-faber` & Diagnostics):**
   - `radix-hir-faber` (`KeywordSurface`), diagnostic rendering (`LocalePack`),
     user-facing type formatting (`format_faber_type`), and `faber explain`
     project typed English IR constructs back through canonical Latin keys into
     the active reader or diagnostics locale. Non-`la` user output never leaks
     raw canonical Latin.

## Rowless Latin and case verdicts

- **Rowless Latin words** (Latin words with no pack row) are English everywhere,
  including lexer tokens and module names: `figura` → `shape`, `forma` →
  `template`, `octeti` → `bytes`, plus `exemplum`, `exempla`, `nativum`,
  `assertio`, `causa`, `genera`, `membrum`, `nexum`, `nuntius`, `punctum`,
  `structa`, `activatio`.
- **`proba`** is a keyword row in `locale/*/pack.toml` and stays Latin in packs
  and `radix-lexer`, using English (`test`) below Seam 2. Product names
  (`radix`, `proba`, `norma`, `faber`) are exempt as product names.
- **Rust `PascalCase` consistency:** every Rust type and enum variant uses
  standard `PascalCase` (`SolumIn`, `ScanOrder`, `HalfEven`, `LayerNorm`).

## Definitions

- **Language construct:** an entry in a reader pack's `[keywords]`, `[types]`,
  or `[intrinsics]` table, or a Norma member with a `[[library_members]]` row.
- **Internal name:** the construct's English (`en` pack) spelling, used
  throughout the English Zone so one `rg` finds every handler.
- **Surface spelling:** what an author writes in a given reader locale (`en`
  `thread`, `la` `filum`).
- **Everything else** (compiler mechanics, hardware/target concepts, tooling)
  uses plain English.

## R1. Identifiers (functions, types, variants, fields, locals, constants)

1. In the English Zone, a name referring to a language construct uses its
   English internal name in every crate, front end and back end alike.
2. Target concepts keep the target's own English term (`thread`, `kernel`,
   `bytes`).
3. Never use a rowless Latin stem in an identifier (`octeti`, `forma`,
   `figura`, `exemplum`, `nativum`, `assertio`, etc.).
4. Never combine a construct's Latin and English spellings in one identifier
   (`emit_filum_thread`, `HirOrdoEnum`, `CarriedReducta`).
5. Never mix Latin and English construct spellings across variants of one enum.
6. Back-end names about the source construct use the English internal name
   (`lower_reduce`); names about target output use target terminology
   (`emit_thread_index`).

## R2. Test names

1. Test names follow R1 (English internal names and plain English).
2. Tests exercising a specific surface mark it with `_la_`, `_en_`, or
   `latin` / `english` (`la_reader_accepts_fac_omnia`).
3. Embedded Faber source inside test strings may use the surface under test;
   non-surface tests use `en` with an explicit `locale` header.
4. Test helpers follow R1.

## R3. Diagnostics

1. Flat `[EWI]nnnn` codes (`E0001`–`E9999`, `W0001`–`W9999`, `I0001`–`I9999`)
   are immutable, locale-neutral identities in
   `crates/radix-diagnostics/src/registry.rs` (retired codes move to
   `RETIRED_DIAGNOSTIC_CODES`).
2. `DiagnosticId` variants use English `PascalCase`.
3. Prose lives only in `locale/<id>/pack.toml` (`en` English, `la` Latin).
4. Messages never hard-code keyword or type spellings; use pack placeholders
   (`{filum}`, `{textus}`).
5. `naming_hygiene` ratchets hard-coded `la` spellings outside placeholders in
   `locale/en/pack.toml` (`en_message_strings`), Rust-built syntax messages
   (`rust_catalog_syntax_strings`), and projected `en` explain text
   (`en_explain_strings`, enforced at `0`). Message scans match whole-word
   construct spellings of ≥5 chars plus `ad`.

## R4. Comments and docs

1. Prose is English.
2. Name constructs by their English internal name in backticks; on first mention
   when clarifying pack/lexer mapping, note the Latin key once:
   `` `thread` (la `filum`) ``.
3. Never drop untranslated Latin nouns into English prose.

## R5. Files and modules

1. File and module names in the English Zone follow R1 (`shape.rs`,
   `template.rs`, `byte_literal.rs`, `string_literal.rs`, `conversion_route.rs`).
2. Companion tests inherit the module stem (`<module>_test.rs`).
3. Product crate names (`radix`, `proba`, `norma`, `faber`) are exempt.

## R6. The boundary: surface to identity

1. Surface spelling becomes typed identity only in the Latin Zone and Entry
   Wall (`locale/*/pack.toml`, `native/norma/locale/`, `radix-lexer/src/keywords.rs`,
   `radix-semantic/src/locale.rs`, and the static `*_SPECS` boundary files).
2. Typed identity becomes surface spelling only in the Exit Wall (`LocalePack`,
   `catalog*.rs`, `format_faber_type`, `explain_locale`, and `radix-hir-faber`
   via `KeywordId` / `KeywordSurface`).
3. Short Latin spellings (<5 chars, other than `ad`) stay out of message scans
   to avoid ordinary English collisions; `proba` is the named fragment boundary,
   and `FrameTypeKind` (`locale.rs`) is the only latin-only enum boundary.

## R7. Corpus case paths

Paths are case IDs (`legacy-redirects.toml`, suite manifests, and tests key on
them):

1. Use English internal vocabulary for kind/term directories and stems; never
   mix Latin and English in one path.
2. Declare surface explicitly via `locale = "..."` in frontmatter rather than
   encoding `en` in the path.
3. Multi-locale twins share one stem: `<stem>.fab` (`en`) and
   `<stem>.<locale>.fab` (`thread.la.fab`).
4. Discover cases from any locale with `faber explain <spelling> [--locale x]`
   or `faber corpus list`.
5. Renaming a case requires updating every reference and recording the redirect
   in the same commit.

## Proof (`radix-hygiene`) and live budgets

Run the Seam 2 ratchet directly:

```bash
cargo test --locked -p radix-hygiene --test naming_hygiene
```

Authoritative live ceilings live in
[`crates/radix-hygiene/tests/naming_budgets.toml`](../../../crates/radix-hygiene/tests/naming_budgets.toml)
(enforced by `crates/radix-hygiene/tests/naming_hygiene.rs`):

| Budget key | Live ceiling | Enforces |
| --- | ---: | --- |
| `mixed_pair_identifiers` | `104` (`_public_floor`: `83`) | Rust declarations containing both `la` and `en` spellings of a construct |
| `rowless_latin_identifiers` | `155` (`_public_floor`: `118`) | Rust declarations containing rowless Latin stems (`octeti`, `forma`, `figura`, etc.) |
| `zone_latin_string_literals` | `574` | Exact canonical Latin keyword/type/intrinsic literals in English Zone `crates/*/src` (excluding `radix-lexer` and the 6 boundary files) |
| `zone_latin_boundary_literals` | `467` | Exact canonical Latin literals in the 6 projection/spec/catalog boundary files |
| `zone_latin_literal_fragments` | `1542` | Canonical Latin words (≥5 chars, excluding `proba`) embedded inside otherwise-English literals in English Zone production Rust |
| `mixed_language_enums` | `12` | Production `pub enum` definitions mixing Latin and English variants |
| `mixed_language_enums_private` | `8` | Production non-`pub` enums mixing Latin and English variants |
| `latin_only_enums` | `3` | Production enums with all-Latin variants (excluding `FrameTypeKind`) |
| `en_message_strings` | `6` | Hard-coded `la` spellings outside placeholders in `locale/en/pack.toml` |
| `rust_catalog_syntax_strings` | `5` | Hard-coded `la` spellings outside placeholders in `catalog_syntax.rs` |
| `en_explain_strings` | `0` | Bare `la` spellings rendered in `en` explain text |

All Seam 2 counts ratchet in both directions: when a change reduces a count,
lower the corresponding ceiling in
`crates/radix-hygiene/tests/naming_budgets.toml` (and keep its companion
`*_public` / `*_public_floor` key in sync when `naming_hygiene` enforces both).

### Reproducing the live inventory and historical audits

To dump every counted candidate on the current checkout with exact file, line,
occurrence number, and classification:

```bash
SEAM2_INVENTORY=1 cargo test --locked -p radix-hygiene --test naming_hygiene -- --nocapture --test-threads=1 > seam2-inventory.log 2>&1
```

Tab-separated `SEAM2` records classify `literal-candidate`,
`literal-boundary-{projection,spec,catalog}`, `literal-wire-tag`,
`literal-fragment`, `enum-mixed`, `enum-mixed-private`, `enum-latin-only`,
`identifier-mixed`, and `identifier-rowless`.

Historical candidate classifications — including compatibility boundaries
(wire tags, runtime fault/ABI tables, and reviewed identifier false positives)
— are archived as TSV tables under `crates/radix-hygiene/audits/` (for example
`crates/radix-hygiene/audits/2026-11-30-allowlisted-files.tsv`,
`2026-11-30-runtime-contracts.tsv`, `2026-11-30-identifier-false-positives.tsv`,
and `2026-12-02-remediation-slice-1.tsv`). Always match against the live
`SEAM2_INVENTORY=1` output and `crates/radix-hygiene/tests/naming_budgets.toml`
rather than historical snapshot line numbers or totals.
