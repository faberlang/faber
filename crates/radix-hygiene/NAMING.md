# Naming rule: where Latin belongs

Status: in force. The internal name of every language construct is its English spelling.

Goal: **one name per concept across the code**, so one `git grep` finds every place a
concept is handled. The rule is written against one variable, the **internal name** of a
language construct, which is its `en` pack spelling.

## Definitions

- **Language construct**: something with a row in a reader pack's `[keywords]`,
  `[types]` or `[intrinsics]` table, or a Norma member with a `[[library_members]]`
  row. The row's key is the construct's identity.
- **Internal name**: the identity spelled in English. There is exactly one per
  construct, and the pack key column is its registry.
- **Surface spelling**: what a reader writes in one locale (`en` `thread`, `la`
  `filum`).
- **Everything else** (compiler mechanics, target and hardware concepts, data
  structures, tooling) is **not a language construct** and is named in English.

## R1. Identifiers (functions, types, variants, fields, locals, constants)

1. A name that refers to a language construct uses its internal name, in every crate,
   front end and back end alike. Never the other locale's spelling.
2. A name that refers to anything else uses English. Target concepts keep the target's
   own English term: a CUDA or Metal thread is `thread`, a GPU kernel is `kernel`, a
   byte buffer is `bytes`, even where a Faber construct of similar meaning exists.
3. A Latin word with no pack row is never an identifier word (`octeti`, `forma`,
   `exemplum`, `nativum`, `proba` the harness, `assertio`). Use the English word, or
   the internal name of the construct it really means.
4. One identifier never contains both a construct's Latin and English words
   (`emit_filum_sum`, `llvm_text_emits_conversio_assign_through_conversion`). Pick the
   internal name.
5. When a back-end name is about the source construct as such (lowering it, refusing it),
   it uses the internal name (`lower_reduce`). When it is about what the target produces,
   it uses the target word (`emit_thread_index`).

**Check (mechanical):** for each pack row with distinct `la` and `en` spellings, an
identifier is out of rule if it contains the non-internal spelling as a whole word while
naming the construct, or contains both spellings. A hygiene test can list identifiers
containing words from both columns; a ratchet budget (count may only fall) fits the
existing `production_hygiene_budgets` pattern.

## R2. Test names

1. A test name follows R1: it describes behavior with internal names and English.
2. A test whose subject is a particular surface names it with a locale marker word:
   `_la_`, `_en_` or `latin` / `english` (`la_reader_accepts_fac_omnia`). Only such tests
   may name the non-internal spelling of a construct, and only when the spelling itself
   is under test.
3. Faber source inside a test string is input, not a name: it may use the relevant
   locale's surface. A test that does not test a surface uses the product default surface
   (`en`), with an explicit `locale` header, so the fixture says which surface it is.
4. Test helpers are ordinary identifiers (R1). `emit_filum_with_target` becomes
   `emit_thread_kernel_with_target`; it is never a third name beside
   `emit_llvm_text_probe`.

## R3. Diagnostics

1. Codes (`SEM010`) are neutral and unchanged.
2. Issue names (`filum_independence_unproven`) are ids: they follow R1 (internal names
   plus English). They are user-visible through `faber explain`, so a rename keeps the
   old name as an alias for one release.
3. Message and help text is per locale and lives only in the reader packs. The `en` pack
   is English prose and the `la` pack Latin prose.
4. A message never hard-codes a keyword or type spelling. It uses a placeholder resolved
   through the reader's pack (`{filum}`, `{textus}`), as the `la` SEM010 rows already do.
   This applies to compiler messages built in Rust (`catalog_syntax.rs`) and to runtime
   messages the compiler emits into generated code (`"fractus to numerus conversion out
   of range"` becomes `"{fractus} to {numerus} …"` rendered in the program's locale, or
   neutral English type names if the runtime cannot know the locale).
5. **Check:** the naming-hygiene test fails if an `en` message or help string contains a word
   from the `la` spelling column outside a placeholder, and so does the Rust-built message
   text in `catalog_syntax.rs` (`rust_catalog_syntax_strings`) and the `en` explain text
   `faber explain` renders from the reference exempla and legacy redirects
   (`en_explain_strings`, scanned after the reader projection so bare Latin that would
   render is what counts). All three budgets sit at 0 (`en_message_strings`,
   `rust_catalog_syntax_strings`, `en_explain_strings`), and the reverse check for `la`
   follows once its translation is complete (about 1,540 `la` strings are still English).
   In the explain text an identity word is spelled for the reader by backticking it
   (`` `itera` `` renders `for`); plain English is used where no identity applies.

## R4. Comments and docs

1. Prose is English.
2. A construct is named by its internal name in backticks. On first mention in a file,
   add the other spelling once: `` `thread` (la `filum`) ``, as `grammar/EBNF.md` already
   does for `erratum` / `error`.
3. Latin words used as English prose ("the numerus value", "an octeti literal") are out
   of rule: quote the internal name or use English.

## R5. Files and modules

1. File and module names follow R1 (`conversion_route.rs` is the internal-name form;
   `octeti_tensor_test.rs` is out of rule regardless of locale).
2. A test file is named for the module it tests (`<module>_test.rs`), so it inherits the
   module's name.
3. Crate names are product names, outside this rule (`radix`, `proba`, `norma`, `faber`).

## R6. The boundary: surface to identity

1. Spelling becomes identity in exactly three places: the reader packs
   (`locale/<lang>/pack.toml`, `lib/norma/locale/<lang>/pack.toml`), the keyword registry
   (`radix-lexer/src/keywords.rs`) and the locale layer (`radix-semantic::locale`,
   parser claiming). Nothing after the parser sees a surface spelling.
2. Identity becomes spelling in exactly two: diagnostics rendering (R3) and the
   surface writers (`faber format --locale`, `explain_locale.rs`, HIR-to-Faber emit).
3. A string literal equal to a keyword spelling outside those files is a smell; the
   registry exposes the identity as a `TokenKind` or constant instead.

## R7. Corpus case paths

Paths are case ids: `legacy-redirects.toml`, suite manifests and
Rust tests key on them.

1. **One language for paths: the internal vocabulary.** Kind and term directories and
   file stems are internal names or English words (R1). Glyph terms keep their English
   lexer-sourced slugs. A path never mixes the two spellings (`summa/summa-en-no-thread.fab`
   is out of rule).
2. **The surface is declared, not implied.** Every `.fab` carries `locale = "…"` in its
   header. The path does not say "en" for the default surface.
3. **Twins pair by name.** A case written in more than one surface keeps one stem in one
   directory: `<stem>.fab` is the product-default (`en`) source, `<stem>.<locale>.fab`
   (`thread.la.fab`, `main.th-TH.fab`) the others. The `-la`, `-en`, `locale-la`, and
   separate `<term>-en/` directory forms retire.
4. **Finding a case from any locale.** `faber explain <spelling> [--locale x]`
   already maps a surface spelling to the term; it should also print the case path(s)
   (not checked whether it does today; a small tooling change if not). For people reading
   the tree, a generated `corpus/reference/INDEX.md` lists every term as
   `en spelling | la spelling | path`, regenerated by `scripta/derive-corpus-reference`
   and checked like `measurement/`.
5. **Renames are moves with redirects.** Renaming a case renames its id; the same commit
   updates every Rust reference and adds the old path to a moved-cases table so
   case history can be joined across the rename.

## Applying the rule

Apply it per identifier: (1) is this a language construct? If yes, use its internal name;
if no, use English. (2) Does the name contain both spellings or a rowless Latin stem? Fix
it. (3) For strings: is it a pack key or fixture source? Leave it. A message? Move it to a
placeholder. A path? R7.

## Scope

The files named here are where the change starts, not a fence. If the change genuinely
needs other files in this repository, change them and explain why. Stop only if the change
would touch another repository or change the Faber language itself. Renames are separate
work; this rule adds no rename requirement to an individual change.

## Proof

- The hygiene tests report the naming and pack-message baselines and enforce
  count-only-falls ratchets alongside the other hygiene budgets.
