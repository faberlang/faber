# Faber Locales and Locale Packs

Locale is a compile-time reader surface over one shared grammar and semantics.
The locale changes accepted and emitted spellings; it does not create a second
parser grammar or runtime language.

## Shipped Packs

The reader packs registered in `locale/registry.toml` ship under
`locale/<id>/pack.toml` and are embedded in the `faber` binary: `en` (product
default), `la`, `zh-Hans`, `zh-Hant`, `hi`, `ar`, `th-TH`, `vi`, `es`, `pt-BR`,
`de`, `fr`, `he`, and `ru`. Every shipped pack is a full source-reader pack
(keywords, types, `[llm]`, diagnostic templates) and is **sealed**: a Latin
keyword or type name inside an `en` or `zh-Hans` file is rejected (`E0438` for
foreign type words), and no shipped pack declares inheritance or non-empty
fallback (`la` sets `fallback = []`).

Key rules when authoring source:

- **Intrinsic tables:** `en` and translated packs map `[intrinsics]`. `la`
  carries a sparse `[intrinsics]` table (for Latin overrides like `octeti`,
  `permuta`, `munita`); unmapped intrinsics keep canonical registry names.
- **Core vs translated packs:** `en` and `la` (`role = "core"` in
  `locale/registry.toml`) are gated for diagnostic completeness on every PR.
  Translated packs (`role = "translated"`, with `he` using sharded
  `diagnostics/*.toml`) sync via localization sweeps; a temporarily missing row
  renders `[locale pack missing row: ...]`.
- **Library member rows:** `<lib>/locale/<id>/pack.toml` ships for `norma` in
  every pack. Members without a row in a translated pack keep their canonical
  English name; Latin surfaces (`retorta`, `scribe`, `funde`) are accepted only
  in `la`.
- **Sealed type names:** Latin is a pack like any other with no fallback. A
  Latin type word (`signatus`, `textus`, `lista`, `nihil`) in a non-Latin file
  is `E0438` naming the active pack's spelling. User-declared names that happen
  to match a foreign type word are not rejected.
- **Null value vs null type:** separate words in every pack (`en`: `null` value
  / `none` type; `la`: `nulla` value / `nihil` type; `zh-Hans`: `缺失` / `无`).
- **Locale-invariant tokens:** width markers (`i8`..`u512`, `b8`..`b512`,
  `f16`, `bf16`, `f32`, `f64`, `d64`), `inf`, `∞`, `NaN` (`E1819` on legacy or
  lowercase `nan` in value position), structural glyphs (`←`, `→`, `⇇`, `↦`,
  `↤`, `⇥`, `⊥`, `≡`, `≺`, …), math prefix words (`sin`..`rsqrt`), and import
  coordinates (`norma:text`, `norma:console`) are identical in every pack. `via`
  is a pack keyword row.

## Mental Model

The compiler keeps stable Latin-keyed lexical identities (`functio`, `redde`,
`textus`, `signatus`). A locale pack maps those identities to surface spellings:

```toml
# locale/en/pack.toml
[keywords]
functio = "fn"
redde = "return"
incipit = "main"

[types]
textus = "string"
signatus = "signed"
```

These two programs use different locale surfaces of the exact same language:

```fab
+++ toml
locale = "en"

+++ faber

import from "norma:console"

fn echo(string value) → string {
    return value
}

main {
    console.out ⇇ "§\n"(echo("hello"))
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
    console.out ⇇ "§\n"(echo("salve"))
}
```

User identifiers (`echo`, `value`), string contents, structural glyphs, and
import paths (`norma:console`) are unchanged across locales. In
`grammar/sources/source.fg`, terminals use the stable Latin keys (`'functio'`);
under `en`, its accepted surface spelling is `fn`.

## Active Code Locale Precedence

### Package & File Precedence

For ordinary package operations (`check`, `build`, `run`, `test`), live
precedence is:

1. **CLI `--locale <id>`** — wins for every file in the invocation, overriding
   frontmatter.
2. **File frontmatter `locale = "<id>"`** (inside line-1 `+++ toml` … `+++ faber`) —
   per-file, so one package can mix `en` and `la` files (imported library
   interfaces read under their own frontmatter, then their own package manifest).
3. **Manifest `[locale].locale`** in the nearest `faber.toml` (legacy alias
   `[reader]` is still parsed; write `[locale]` in new manifests, with optional
   `pack = "locale/en.toml"` for a custom pack path).
4. **Product default `en`**.

```toml
[locale]
locale = "en"
```

After selecting the locale ID, pack resolution checks manifest `pack`, then
package-local `locale/<id>.toml`, then the embedded language pack. Library
member rows merge from `<lib>/locale/<id>/pack.toml` at import time.

Route-specific CLI nuances:

- `--locale` requires a package path or `.fab` file on `run`, `build`, and
  `test` (rejected on stdin). `faber check -` accepts `--locale` and reads that
  program with the embedded pack (default `en` when omitted and no frontmatter
  is present).
- Because file frontmatter overrides manifest `[locale]` per file, one package
  can mix `en` and `la` modules; passing CLI `--locale en` forces every module
  in that invocation onto `en` (rejecting a sibling's `@ publica` with `E0355`).
- `faber convert --to <id>` fails closed listing all embedded pack IDs for an
  unknown target (`faber check --locale zz` fails the same way). Conversion is
  an idempotent HIR round-trip with no format style applied.
- An unknown or non-string frontmatter `locale` fails closed (`E0088`/`E0090` on
  driver lexing, `E0470` on package load) without falling back.
- Printed runtime words (`true`/`false`/`none`/`tuple` in `en`;
  `verum`/`falsum`/`nihil`/`iuncta` in `la`) follow the active code locale.

### Source Re-Emission & Conversion

- **`faber format`:** selects per-file source pack (`frontmatter` → `manifest`
  → `en`), keeps that surface, and preserves frontmatter.
- **`faber convert --to <id>`:** selects source pack (`--from` → `frontmatter`
  → `manifest` → `en`) and re-emits under `--to <id>`, updating frontmatter
  `locale` while keeping other metadata. Requires a complete source unit (wrap
  standalone declarations in `main { … }`); report-only unless `--write` or
  `--stdout` is given. See `SKILL.md` for full CLI flags.

```fab
+++ toml
locale = "en"

+++ faber

import from "norma:console"

@ public
fn greet() {
    console.out ⇇ "Hello\n"
}
```

```bash
printf 'import from "norma:console"\nmain { console.out ⇇ "ok\\n" }\n' | faber convert --to la -
faber convert source.fab --from en --to la --stdout
```

## Code Locale Is Not Diagnostics Locale

Code locale controls keyword, type, intrinsic, annotation, and library-member
spellings. Diagnostics locale controls rendered error/warning prose via
`--diagnostics-locale <id>` (always takes an embedded locale name, never a pack
path, and is never overridden by file frontmatter).

When `--diagnostics-locale` is omitted:

- `check`, `build`, `run`, `test`: use the session code pack chosen before
  per-file frontmatter (CLI `--locale`, else manifest `[locale]`, else `en`).
- `format`, `convert`: use the per-file source pack.
- `doc`: defaults to `en`; `--locale` sets both reader and prose;
  `--diagnostics-locale` overrides prose alone.
- `explain`: looks up terms in `--locale` (else manifest `[locale]`, else `en`);
  diagnostic prose defaults to `en` unless `--diagnostics-locale` is given.

Never infer source syntax from diagnostic prose language.

## Pack Structure

Installed packs live at `locale/<id>/pack.toml` and library fragments at
`<lib>/locale/<id>/pack.toml` (loader: `crates/radix-semantic/src/locale.rs`):

- **`[pack]`:** `id` (must match the selected locale) and `schema_version = 2`.
- **`[keywords]` and `[types]`:** map stable Latin keys to localized spellings
  (string or `{ canonical, aliases }` row). Never reverse the map.
- **`[intrinsics]`:** map stable registry method keys (`longitudo = "length"`,
  `continet = "contains"`, `munita = "escape"`) within receiver families.
- **`[[library_members]]`:** identity-scoped library member translations
  (`provider`, `module_path`, `kind`, optional `owner`, `canonical`, `surface`),
  merged on import without altering import coordinates or caller aliases.
- **`[diagnostics.<CODE>]`:** flat `[EWI]nnnn` message and help templates.
- **`[llm]`:** `system_prompt_snippet` and validated pack-relative `exemplars`
  (e.g. `locale/<id>/exemplars/salve-munde.<id>.fab`).

### Annotations Are Sealed Too

Annotation names and directive words are pack-bound, not locale-neutral:

- `@ public` / `@ private` / `@ internal` (la `@ publica` / `@ privata` /
  `@ interna`), `@ shared` (la `@ commune`, zh-Hans `@ 共享`), `@ conversion`
  (la `@ conversio`), `@ annotation` (la `@ annotatio`), `@ unstable` (la
  `@ nondum`).
- Foreign keyword-backed annotations fail with `E0355`; foreign directive words
  (such as `@ faber allow` vs `@ faber permitte` or kernel tier words
  `relaxed`/`unsafe` vs `laxus`/`intutus`) fail with `E0411`; foreign
  attachment targets (`fn`/`field` vs `functio`) fail with `E1834`.
- Kernel declarations use the keyword head `kernel` (la `nucleum`, zh-Hans
  `内核`); closures never take `kernel` after their parameters.

### Locale Advisories & Warnings

Locale-related diagnostics are warnings or info advisories, never silent
fallback:

| Code | Meaning |
| --- | --- |
| `W0001` | Reader locale saw an accent/width variant of a keyword in the active pack (e.g. pt-BR `funcao` for `função`); name stays valid |
| `W0002` | Source has no declared locale and its keywords read as another locale (e.g. Latin keywords without `locale = "la"` frontmatter) |
| `W0003` | Identifier mixes scripts (e.g. Cyrillic look-alike inside a Latin identifier) |
| `W0067` | Identifier is visually confusable with another identifier in the same scope |
| `I0008` | Deprecated alias spelling advisory (names the replacement and target retirement edition) |

## Syntax-or-Locale Diagnosis

When source appears to have "shifted," diagnose in this order:

1. Check line 1 for `+++ toml` frontmatter `locale = "…"`.
2. Check the nearest `faber.toml` for `[locale]` (or legacy `[reader]`).
3. Check the CLI invocation for `--locale`.
4. Look up the disputed word in `locale/<id>/pack.toml` under `[keywords]`,
   `[types]`, `[intrinsics]`, and `<lib>/locale/<id>/pack.toml`.
5. Compare a same-locale exemplar in `corpus/reference/` and run `faber check`
   with an explicit `--locale`.
6. Only then inspect `grammar/sources/source.fg` for a grammar change.

```bash
sed -n '1,20p' path/to/source.fab
rg -n '^\[locale\]|^\[reader\]|^locale\s*=|^pack\s*=' path/to/faber.toml
rg -n '^functio\s*=|^redde\s*=|^textus\s*=' locale/{en,la}/pack.toml
```

## Live Authorities

- Grammar & frontmatter syntax: `grammar/sources/source.fg`
- Language & library packs: `locale/` and `native/norma/locale/`
- Pack schema & loader: `crates/radix-semantic/src/locale.rs`
- Frontmatter parsing & pack selection: `crates/radix-module/src/driver/file_frontmatter.rs`, `crates/radix-module/src/driver/mod.rs` (`resolve_peeled_lex_pack`)
- Manifest & package locale selection: `crates/faber/src/package/manifest.rs`, `crates/faber/src/package/locale.rs`, `crates/faber/src/package/embedded_locale.rs`
- Cross-package & library-member resolution: `crates/radix-module/src/program/compile.rs`, `crates/radix-program/src/library.rs`, `crates/radix-program/src/source_files.rs` (`resolve_locale_pack`)
