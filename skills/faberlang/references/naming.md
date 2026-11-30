# Naming and Compartmentalization (Seam 2 Wall)

Status: in force.

Goal: **one clean boundary between Faber's canonical Latin interlingua and the Rust compiler's English internal vocabulary**, so compiler maintainers and agents never translate mixed IR symbols, raw Latin strings never leak past the parser wall, and non-`la` user output never leaks raw canonical Latin.

## Architectural rule: the Seam 2 wall

```text
locale/*/pack.toml ──► radix-lexer ──║ radix-parser ║──► radix-syntax (AST) ──► radix-semantic / radix-hir / radix-types / radix-mir ──║ radix-hir-faber & diagnostics ║──► User Locale
[ LATIN ZONE: Canonical Keys        ] [ ENTRY WALL ]    [ ENGLISH ZONE: Typed Compiler IR & Passes                                  ]  [ EXIT WALL: Projection        ]
[ & Lexical Token Identities        ] (Latin → EN)      [                                                                            ]  (EN → Latin Key → Locale)
```

1. **Latin Zone (Canonical Interlingua & Lexical Grammar):**
   - `locale/*/pack.toml` keys (`[keywords]`, `[types]`, `[intrinsics]`) and library canonical export keys (`lib/norma/locale/`) remain Latin, with documented exceptions for universal mathematical, ML, and industry terms (`sin`, `matmul`, `relu`, `tensor`, `matrix`, `scan`, `json`, `ascii`).
   - `radix-lexer` (`keywords.rs`, `TokenKind`, `KeywordId`) owns the canonical Latin keyword and token registry.
   - `radix-semantic::locale` (`LocalePack`) owns the bidirectional projection tables (`surface <-> canonical Latin key`).
   - Static surface spec tables that map typed English compiler enums to canonical Latin keys (`radix-types/src/types.rs` `*_SPECS`, `radix-intrinsics/src/registry.rs`, `radix-semantic/src/builtins/faults.rs`) and diagnostic catalog arg/issue keys (`radix-semantic/src/catalog*.rs`) are the only non-lexer files that hold canonical Latin string keys.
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

1. Codes (`SEM010`) are neutral and unchanged.
2. Existing `CODE.issue` identifiers are user- and corpus-visible (`faber explain`, `diagnostics = [...]`); keep existing issue IDs stable unless a dedicated change explicitly scopes aliasing or migration. New issue IDs use English internal names plus plain English.
3. Message and help text is per locale and lives only in the reader packs. The `en` pack is English prose and the `la` pack is Latin prose.
4. A message never hard-codes a keyword or type spelling. It uses a placeholder resolved through the reader's pack (`{filum}`, `{textus}`). This applies to compiler messages built in Rust (`catalog_syntax.rs`) and to runtime messages emitted into generated code (rendered in the program's locale, or neutral English type names if the runtime cannot know the locale).
5. The naming-hygiene test enforces `0` hard-coded `la` spellings outside placeholders across `locale/en/pack.toml` (`en_message_strings`), Rust-built syntax messages (`rust_catalog_syntax_strings`), and projected `en` explain text (`en_explain_strings`). In explain prose, an identity word is spelled for the reader by backticking it (`` `itera` `` renders `for`); plain English is used where no identity applies.

## R4. Comments and docs

1. Prose is English.
2. A construct is named by its English internal name in backticks. On first mention in a file when the canonical key clarifies the link to packs or the lexer, add the Latin spelling once: `` `thread` (la `filum`) ``.
3. Latin words used as English prose ("the numerus value", "an octeti literal") are out of rule: quote the internal name or use English.

## R5. Files and modules

1. File and module names in the English Zone follow R1 (`shape.rs`, `template.rs`, `byte_literal.rs`, `string_literal.rs`, `conversion_route.rs`; `octeti_tensor_test.rs` is out of rule).
2. A companion test file is named for the module it tests (`<module>_test.rs`), so it inherits the module's name.
3. Product crate names are outside this rule (`radix`, `proba`, `norma`, `faber`).

## R6. The boundary: surface to identity

1. Surface spelling becomes typed identity in the Latin Zone and Entry Wall only:
   - reader packs (`locale/<lang>/pack.toml`, `lib/norma/locale/<lang>/pack.toml`),
   - the lexical keyword registry (`crates/radix-lexer/src/keywords.rs`),
   - the locale projection layer (`crates/radix-semantic/src/locale.rs`), and
   - static surface spec tables (`crates/radix-types/src/types.rs`, `crates/radix-intrinsics/src/registry.rs`, `crates/radix-semantic/src/builtins/faults.rs`).
   Nothing past the parser wall sees a raw surface spelling or matches raw canonical Latin strings.
2. Typed identity becomes surface spelling in the Exit Wall only: diagnostic rendering (`LocalePack` / `catalog*.rs`), user-facing type formatting (`format_faber_type`), `explain_locale`, and the Faber source emitter (`crates/radix-hir-faber` via typed `KeywordId` / `KeywordSurface`).
3. A raw string literal equal to a canonical Latin keyword, type, or intrinsic spelling outside the allowlisted boundary files is a Seam 2 leak and is counted by `zone_latin_string_literals`.

## R7. Corpus case paths

Paths are case IDs: `legacy-redirects.toml`, suite manifests, and Rust tests key on them.

1. **One language for paths: the English internal vocabulary.** Kind and term directories and file stems are English internal names or English words (R1). Glyph terms keep their English lexer-sourced slugs. A path never mixes both spellings (`summa/summa-en-no-thread.fab` is out of rule).
2. **The surface is declared, not implied.** Every `.fab` carries `locale = "…"` in its header. The path does not say `en` for the default surface.
3. **Twins pair by name.** A case written in more than one surface keeps one stem in one directory: `<stem>.fab` is the product-default (`en`) source, `<stem>.<locale>.fab` (`thread.la.fab`, `main.th-TH.fab`) the others.
4. **Finding a case from any locale.** `faber explain <spelling> [--locale x]` maps a surface spelling to the term, and the generated `corpus/reference/INDEX.md` lists every term as `en spelling | la spelling | path`.
5. **Renames are moves with redirects.** Renaming a case renames its ID; the same commit updates every Rust reference and records the old path in the moved-cases table so history joins across the rename.

## Applying the rule

Check each symbol and literal against its zone:

1. **In the Latin Zone** (`locale/*/pack.toml`, `radix-lexer`, `radix-semantic::locale`, static `*_SPECS`): canonical Latin keys live here (in `PascalCase` for Rust types/variants such as `TokenKind` and `KeywordId`).
2. **In the English Zone** (`radix-syntax` downward): use English internal names, zero raw Latin string literals, zero rowless Latin stems, zero mixed Latin/English identifiers, and zero mixed-language `pub enum` definitions.
3. **In diagnostics and user-facing output:** never emit raw canonical Latin to non-`la` users; project through the active `LocalePack` or `{key}` placeholders.

## Proof (`radix-hygiene`)

`cargo test --locked -p radix-hygiene --test naming_hygiene` enforces monotonic count-only-falls ratchets in `crates/radix-hygiene/tests/naming_budgets.toml`:

| Budget key | Enforces |
| --- | --- |
| `mixed_pair_identifiers` | Rust declarations containing both the `la` and `en` spelling of a construct |
| `rowless_latin_identifiers` | Rust declarations containing rowless Latin stems (`octeti`, `forma`, `figura`, etc.) |
| `zone_latin_string_literals` | Raw canonical Latin keyword/type/intrinsic string literals (ordinary and raw strings) in English Zone crates outside allowlisted boundary files |
| `mixed_language_enums` | Production `pub enum` definitions in English Zone crates mixing Latin and English variants |
| `en_message_strings` | Hard-coded `la` spellings outside placeholders in `locale/en/pack.toml` (`0`) |
| `rust_catalog_syntax_strings` | Hard-coded `la` spellings outside placeholders in `catalog_syntax.rs` (`0`) |
| `en_explain_strings` | Bare `la` spellings rendered in `en` explain text (`0`) |
