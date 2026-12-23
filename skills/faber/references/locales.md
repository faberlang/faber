# Faber Locales and Locale Packs

Use this reference before deciding that two Faber files use different language
versions. Locale is a compile-time reader surface over shared grammar and
semantics. The locale changes accepted and emitted spellings; it does not create
a second parser grammar or runtime language.

## Shipped Packs

The reader packs registered in `locale/registry.toml` ship under
`locale/<id>/pack.toml` and are embedded in the `faber` binary: `en` (product
default), `la`, `zh-Hans`, `zh-Hant`, `hi`, `ar`, `th-TH`, `vi`, `es`,
`pt-BR`, `de`, `fr`, `he`, and `ru`. Every one is a full source-reader pack (keywords, types,
`[llm]`, diagnostic templates); none is diagnostics-only. Each file is read in
exactly one locale: the packs are sealed, so a Latin keyword inside an `en` or
`zh-Hans` file is rejected, and no shipped pack declares inheritance or a non-empty fallback list (the Latin pack explicitly sets `fallback = []`).

Differences that matter when writing source:

- `en` and the translated packs map intrinsic rows (`[intrinsics]`).
  `la` carries a sparse `[intrinsics]` table (for Latin surface overrides such as
  `octeti` and `permuta`); unmapped intrinsics keep their canonical registry names.
- Core packs (`role = "core"`: `en` and `la` in `locale/registry.toml`) are
  gated for diagnostic completeness on every PR. Translated packs
  (`role = "translated"`, with `he` storing sharded `diagnostics/*.toml` files)
  sync via periodic localization sweeps; if a row is temporarily absent between
  sweeps, it renders with a `[locale pack missing row: ...]` marker.
- Library member rows (`<lib>/locale/<id>/pack.toml`) exist for `norma` in
  every shipped pack; libraries outside this repo carry their own rows or none.
  The translated packs carry partial member rows, so a member with no row keeps
  its canonical name: `text.reverse` stays `reverse` in a `zh-Hans` file, while
  the Latin surface `retorta` is accepted only in `la`.
- Locale sealing covers type names: Latin is a pack like any other, with no
  canonical-Latin fallback. A Latin type word in a non-Latin file (la
  `signatus`, `textus`, `lista`, or `nihil` as a type, in place of `signed`,
  `string`, `list`, `none`) is `E0438` (probe: an `en`
  file with `let signatus x ← 1`), and the help names the file locale's
  spelling. Use the pack's `[types]` row. User-declared or imported
  names that look like Latin type words are not rejected.
- The null value and the null type are separate words in every pack: in
  `en` the literal is `null` and the type is `none`; in `la` they are
  `nulla` and `nihil`. The translated packs spell them from their own rows (probe:
  `zh-Hans` `缺失` value, `无` type).
- Width markers (`i8`..`u64`, `f16 f32 f64 bf16`) and the unbounded integer
  `inf` are bare and locale-invariant in every pack; they are not pack rows.
- The convert-hint word `via` (`x ↦ u32 via hex`) is an ordinary keyword row in
  each pack.

## Mental Model

The compiler keeps stable Latin-keyed lexical identities (for example
`functio`, spelled `fn` in `en`). A locale pack maps those identities to source
spellings:

```toml
# locale/en/pack.toml
[keywords]
functio = "fn"
redde = "return"
incipit = "main"
nota = "print"

[types]
textus = "string"
signatus = "signed"
```

The key is the stable identity. The value is the spelling accepted for that
locale. The Latin pack generally maps each identity to itself.

These two fragments therefore use different locale surfaces, not different
Faber versions:

```fab
+++ toml
locale = "en"

+++ faber

import from "norma:console"

fn echo(string value) → string {
  return value
}

main {
  console.print(echo("hello"))
}
```

```fab
+++ toml
locale = "la"

+++ faber

importa ex "norma:console"

functio echo(textus value) → textus {
  redde value
}

incipit {
  console.print(echo("salve"))
}
```

User identifiers such as `echo` and `value`, string contents, structural
glyphs such as `←` and `→`, and import coordinates such as `norma:text`
are not translated merely because the code locale changes.

`grammar/sources/source.fg` writes terminals with the stable Latin keys. Treat an EBNF row
such as `'functio'` as the grammar identity. Under the `en` pack, its accepted
surface spelling is `fn` (la `functio`).

## Find the Active Code Locale

Do not use one universal precedence claim without naming the route. Current
Faber and Radix paths select packs at different layers.

### Explicit CLI selection

`faber check --locale <id>` selects the code locale for checking. Source
**conversion** between locale surfaces is its own command — `faber convert`
(not `format`; formatting reflows syntax, converting translates the surface):

```bash
faber check --locale en <package-or-file>
faber check --locale la <package-or-file>
faber convert <file> --to la --stdout    # re-emit in the Latin surface
faber convert <dir> --to zh-Hans --write  # apply to every .fab under the dir (default only reports)
faber convert <file> --to en --check     # report only (the default; --check is the explicit spelling)
faber convert <file> --from en --to la --stdout   # force the source pack
```

`--locale` needs a package path or a `.fab` file on `run`, `build`, and `test`;
those commands reject it for stdin (`convert` uses `--from` / `--to`, and `format`
has no `--locale` code override). `faber check -`
accepts `--locale` and reads that one program with the embedded pack (no package
discovery). With no `--locale` and no frontmatter, stdin reads English (`en`).
An explicit `--locale` wins over frontmatter on that program. A file without
frontmatter or a manifest locale also reads `en`.

`--to` is required and fails closed listing the embedded pack locales for
unknown values (`faber check --locale zz` fails the same way). Conversion is the HIR round-trip: parse → analyze → re-emit under the
target pack, idempotent, no format policy applied. `faber convert` is compiled
only with the `hir-faber` feature; a build without it refuses the command by
name.

Inspect live `faber <command> --help` before using a flag on a different
command; option shapes differ between commands.

### Package manifest

Write the canonical table in the nearest `faber.toml`:

```toml
[locale]
locale = "en"
```

Latin source must say:

```toml
[locale]
locale = "la"
```

`[reader]` is a legacy alias that is still accepted in the current manifest
deserializer. Read it when investigating existing packages, but write
`[locale]` in new work.

A package can pin a custom pack path relative to the package root:

```toml
[locale]
locale = "en"
pack = "locale/en.toml"
```

For ordinary `faber` package selection, the live order is:

1. CLI `--locale` (wins for every file, including files with frontmatter).
2. The file's own frontmatter `locale` (per file; not validated against the
   manifest, so one package can mix `en` and `la` files).
3. Manifest `[locale].locale`.
4. Product default `en`.

Probe: a package pinned `la` whose `main.fab` declares `locale = "en"` and
imports a `locale = "la"` sibling checks and runs; `check --locale en` on the
same package then rejects the sibling's `@ publica` (en `@ public`) with
`E0355`.

After choosing the id, pack-path resolution checks the applicable manifest
`pack`, then package-local `locale/<id>.toml`, then the embedded language pack.
The source-tree authority is `locale/<id>/pack.toml`. Library member
rows come from `<lib>/locale/<id>/pack.toml` at import time.

### File frontmatter

Frontmatter is a TOML header that opens with `+++ toml` on line 1; the program follows its `+++ faber` marker:

```fab
+++ toml
locale = "en"

+++ faber

import from "norma:console"

fn greet() {
  console.out ⇇ "Hello\n"
}
```

The Radix driver resolves file frontmatter before lexing. With no explicitly
selected CLI pack, file frontmatter overrides the session pack. An explicit
CLI locale wins over frontmatter. Imported library interfaces are read under
their own file frontmatter first, then their own package manifest, rather than
blindly inheriting the consumer's code locale.

The product source-reemission routes make the distinction explicit:

- `faber format`: file frontmatter → package manifest → product default `en`; report-only unless `--write` is given;
- `faber convert`: `--from` → file frontmatter → package manifest → `en`;
- `faber convert --to <id>`: one command-wide target pack, independent of the
  source pack selected for each file.

Conversion requires a complete source unit. For a local declaration, use a
literal wrapper such as:

```fab
main {
    let list<u32> values ← empty
}
```

An untagged stdin document has no manifest context and therefore reads as
English unless `--from` or frontmatter selects another pack:

```bash
printf 'import from "norma:console"\nmain { console.print("ok") }\n' | faber convert --to la -
faber convert source.fab --from en --to la --stdout
```

Conversion output declares its target by replacing or inserting the
frontmatter `locale` key; unrelated frontmatter metadata is retained.

A frontmatter `locale` that is unknown or not a string fails the file (`E0088` /
`E0090` on direct driver lexing; `E0470` on package loading); it does not fall back.

Package and format routes have their own selection plumbing. When exact
precedence matters, inspect these live owners:

- `crates/faber/src/package/locale.rs`
- `crates/radix-program/src/source_files.rs`
- `crates/faber/src/commands/format.rs`, `commands/convert.rs`
- `crates/faber/src/package/embedded_locale.rs` (the embedded pack ids)
- `crates/radix-module/src/driver/mod.rs::resolve_peeled_lex_pack`
- `crates/radix-module/src/program/compile.rs` (package-aware compile + locale-pack threading)

This route check matters: verify behavior in the current callers.

## Code Locale Is Not Diagnostics Locale

The code locale selects keyword, type, intrinsic, annotation, and translated
library-member spellings for lexing and semantic resolution.

The diagnostics locale selects message templates. `--diagnostics-locale <id>`
is an explicit prose override and is not replaced by the source or frontmatter
locale. Probe: `faber check f.fab --diagnostics-locale zh-Hans` renders `E0438`
in Chinese for an `en` file.

When the flag is omitted, each command keeps its own default:

- `check`, `build`, `run`, and `test` render with the session code pack chosen
  before per-file frontmatter (CLI `--locale`, else the manifest, else `en`).
  A standalone file's frontmatter `locale` changes keywords, not that prose
  snapshot, so an untagged or `zh-Hans` file still prints English unless
  `--diagnostics-locale` or a manifest locale says otherwise. Stdin `check -`
  uses the same rule: `--locale` changes the reader, and prose follows that
  explicit reader pack, or `en` when it is absent.
- `format` and `convert` render with the per-file source pack (frontmatter,
  then manifest, then `en`) unless `--diagnostics-locale` is set.
- `doc` renders catalogued `message:` and `help:` from the embedded `en` pack
  when neither `--locale` nor `--diagnostics-locale` is passed. `--locale`
  selects both the reader and that pack's prose; `--diagnostics-locale` selects
  prose alone and is not replaced by the source locale.
- `explain` looks up terms with `--locale` (package `[locale]`, else `en`) and
  ignores that flag for diagnostic prose. Diagnostic text defaults to `en`;
  `--diagnostics-locale` selects it.

Never infer source syntax from the language of an error message. A Latin source
surface can have English diagnostics (via `--diagnostics-locale en`), while the
`la` pack itself renders diagnostics in Latin; a build can always select
diagnostic prose independently from its code surface.

## Pack Structure

The live loader is `crates/radix-semantic/src/locale.rs`. Installed source packs
are TOML files under `locale/<id>/pack.toml`. Library member rows live in
`<lib>/locale/<id>/pack.toml` (for example `native/norma/locale/la/pack.toml`).

### `[pack]`

```toml
[pack]
id = "en"
schema_version = 2
```

The id must match the selected locale. The loader also models `inherits` and
`fallback`; only `la` sets one (`fallback = []`, an explicit empty list), so
every shipped pack is pack-authoritative: a spelling needs a declared row and
there is no implicit Latin acceptance. Inspect the live loader before relying
on inheritance or fallback in new work.

### `[keywords]` and `[types]`

These map stable Latin keys to localized source spellings. A value may be a
single string or a row with `canonical` and `aliases`. Do not reverse the map.

```toml
[keywords]
functio = "fn"

[types]
textus = "string"
```

The row form is part of the loader schema (no shipped pack currently uses it),
but only add an alias when the locale contract intends to
accept both spellings. Do not invent fallback
aliases merely to make a fixture pass.

The `NaN` value literal is spelled `NaN` identically in every locale pack (former
spellings `nonnumerus`, lowercase `nan`, and localized forms are retired in value
position with `E1819`). The `∞` literal is likewise a locale-invariant glyph with
no pack row (it is the float infinity, not an `inf` value).

### `[intrinsics]`

Intrinsic keys are stable registry method names and values are localized
member spellings:

```toml
[intrinsics]
longitudo = "length"
continet = "contains"
```

Semantic lookup applies these mappings within receiver families. The same
surface can have meaning only after the receiver type is known. The `en` and
translated packs carry full intrinsic tables; `la` carries a sparse override
table and keeps canonical registry names elsewhere.

### `[[library_members]]`

Library API translation is identity-scoped, not a global lexer alias. Example
row from the Latin Norma pack (`native/norma/locale/la/pack.toml`):

```toml
[[library_members]]
provider = "norma"
module_path = ["text"]
kind = "function"
canonical = "reverse"
surface = "retorta"
```

Rows can also include `owner` for methods or other owned members. Resolve the
provider, package, module, owner, member kind, and canonical member before
projecting the locale surface. Import coordinates and caller-chosen import
aliases remain unchanged.

Libraries ship locale fragments at `<lib>/locale/<id>/pack.toml`. The compiler
merges those rows into the consumer reader pack when the library is imported.

### Annotation spelling is sealed too

Annotation names are reader-surface spellings, not a locale-neutral escape hatch.
Use the registered annotation value from the selected pack. New English device
source uses the `kernel name(...) { … }` declaration head (la `nucleum`,
zh-Hans `内核`); the accepted legacy annotation is `@ kernel`. Copying the Latin
legacy annotation `@ nucleum` into an English file is rejected with
`E0355` by the live binary. The same rule applies to
annotation modifiers such as the shared-field surface (`@ shared` in the
English `commune` exemplar). Resolve the file locale
before deciding whether an annotation is legal, and do not infer the source
locale from the diagnostic language.

Recorded probes of the legacy annotation form against the live binary: an `en`
`@ kernel` is accepted by the parser and the Latin `@ nucleum` is
`E0355`; a `zh-Hans`
`@ nucleum` is the same `E0355` and `@ 内核` is accepted; in `la` the English
`@ kernel` is not a wrong-locale case but `E1451`
(an unregistered annotation name). The shared-field annotation is `@ shared` in
`en`, `@ commune` in `la`, and each translated pack's localized `commune` row
(e.g. `@ 共享` in `zh-Hans`).

Closures accept callable modifiers such as `capture` (la `captura`), but do not put `kernel` or `nucleum` after closure parameters (it is a parse error). A closure inside a kernel needs no kernel modifier; kernel legality comes from the enclosing `kernel` (la `nucleum`) declaration and the kernel checker. The legacy `@ kernel fn` / `@ nucleum functio` heads remain accepted in Edition Balbus and ordinary formatting preserves them; only explicit migration (`faber migrate --id normalize-kernel-heads`) rewrites them to the keyword head. Annotation spellings stay locale-sealed as above.

### `[diagnostics.*]`

Diagnostic tables are keyed by flat `[EWI]nnnn` codes:

```toml
[diagnostics.W0003]
message = "identifier `{identifier}` mixes scripts: {scripts}"
help = "check for look-alike characters from another alphabet; the name is accepted as written"
```

Templates render structured compiler facts. They do not change parsing or
semantics. The locale-specific advisories are warnings, never errors:
`W0001` (an accent or width variant of a keyword of the active pack, such as
pt-BR `funcao` for `função`; the name stays valid) and `W0003` (an identifier mixing scripts; probe: a Cyrillic `а`
inside a Latin name in a `zh-Hans` file).

### `[llm]`

```toml
[llm]
system_prompt_snippet = "Write Faber using the selected locale surface."
exemplars = ["./exemplars/salve-munde.en.fab"]
```

These artifacts teach code generators the same surface the compiler accepts.
Exemplar paths are relative to the pack and are validated when file-backed
packs load. Verify that each exemplar declares an existing locale id and uses
that pack's actual spellings.

## Syntax-or-Locale Diagnostic

When source appears to have “shifted,” use this order:

1. Read the file's first frontmatter block.
2. Locate the package's `faber.toml` and read `[locale]` or `[reader]`.
3. Recover the exact command and check for `--locale`.
4. Resolve the selected pack path.
5. Look up the disputed word as a stable key and as a surface value in
   `[keywords]`, `[types]`, `[intrinsics]`, and `[[library_members]]`.
6. Compare a same-locale corpus exemplar.
7. Run the smallest explicit check under the suspected locale.
8. Only then inspect `grammar/sources/source.fg`, parser changes, release notes, or Git history
   for a real language-version change.

Useful bounded probes from the repo root:

```bash
sed -n '1,20p' path/to/source.fab
rg -n '^\[locale\]|^\[reader\]|^locale\s*=|^pack\s*=' path/to/faber.toml
# keys are the Latin identities; the en values are fn, return, string
rg -n '^functio\s*=|^redde\s*=|^textus\s*=' locale/{en,la}/pack.toml
```

Do not “fix” a mismatch by changing keywords until the locale is known. The
correct repair may be a missing or wrong locale declaration, a missing pack, a
stale exemplar, an incorrect CLI override, or an actual syntax change. Name
which one the evidence proves.

## Live Authorities

- Grammar identity and frontmatter syntax: `grammar/sources/source.fg`
- Installed pack data: `locale/` (language); `<lib>/locale/` (library members)
- Pack schema and validation: `crates/radix-semantic/src/locale.rs`
- Frontmatter parser: `crates/radix-module/src/driver/file_frontmatter.rs`
- Frontmatter pack selection: `crates/radix-module/src/driver/mod.rs`
- `faber.toml` locale fields: `crates/faber/src/package/manifest.rs`
- Faber package selection and default: `crates/faber/src/package/locale.rs`
- Cross-package locale resolution: `crates/radix-module/src/program/compile.rs`
- Library-member locale resolution: `crates/radix-program/src/library.rs` (cache + `LocaleLoader`), `load_library_locale_pack` in `locale.rs`
- Package source selection: `crates/radix-program/src/source_files.rs::resolve_locale_pack`
- Embedded pack set: `crates/faber/src/package/embedded_locale.rs`
- Checked source examples: `corpus/` and each file's frontmatter
