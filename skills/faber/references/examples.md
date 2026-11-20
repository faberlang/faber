# Faber Example Corpus

Use this file to navigate exempla. Do not treat it as a hand-maintained file list.

## Canonical Index

Language corpus (keyword / type / operator dictionary):

- `corpus`

Term → path mapping lives in exempla frontmatter: the file that owns an
explain term lists it under `explains = [...]`. There is no index file and
nothing to regenerate; the `faber` build embeds those files for `faber explain`.

Count files and terms from the tree when you need them; do not cache those numbers in this skill.

`faber explain` lists and looks terms up by the active reader locale's spelling
(`--locale <locale>`, else the current package's `faber.toml` `[locale]`, else
`en`): `fn`, `match`, `print` in en; `functio`, `discerne`, `nota` in la. The
spelling comes from the locale pack, so a renamed row renames the explain term
with it. Corpus frontmatter still `explains` the Latin identity; that is the
key the pack maps. Two entries that share one spelling in a pack are listed as
`spelling` and `spelling (category)`. A miss on an identity names the spelling
to ask for.

Package fixtures and format goldens (`faber.toml` packages such as `regio/`,
`contract-import/`, `proba-canary/`; `format/*.fab` with `*.format.expected`):

- `corpus/product`

Package fixtures live in `corpus/product/`; there is no `faber/corpus/` home
for them.

Norma exempla live in `lib/norma/exempla/`; libraries outside this repo keep
their own exempla beside their source. Run `faber check` on one before
trusting it; library modules get renamed.

Locale surfaces: `locale/<id>/exemplars/salve-munde.<id>.fab` (the pack's
`[llm]` exemplar, one per shipped pack) and the per-locale packages under
`corpus/product/reader-locale/<id>/` (`src/` programs plus `faults/` reject
cases).

## Layout Rule

How `corpus/` is laid out:

- Every language entry is a single file that the compiler can check on its own.
- No `faber.toml` and no multi-file packages in `corpus/`.
- All exempla live under `corpus/reference/<kind>/<term-slug>/<file>.fab`, the
  path derived from each file's own frontmatter (`kind` + `term`); regenerate
  the mapping with `scripta/derive-corpus-reference`. `corpus/reference/README.md`
  states the standard (slug classes, English-first lexer-sourced glyph names).
- Kinds: `keyword`, `reject`, `operator-group`, `concept`, `type`, `conversio`,
  `method`, `annotation`, `conformance`, `literal`, `kernel`, … (21 kinds).
- A term directory usually has the primary exemplum plus optional focused
  variants; sibling fixtures (embed files) travel with their exemplum.

## Metadata Conventions

Every corpus `.fab` begins with `+++` TOML frontmatter (the repo's own
checks enforce it). Keys seen: `term`,
`kind`, `category`, `grammar` (EBNF rule names), `canonical`, `summary`,
`syntax`, `aliases`, `related`, `locale`, `diagnostics` (a reject exemplum's
oracle: `diagnostics = ["CODE:issue", …]`, the stable identities `faber check`
must draw, enforced by `scripta/grammar-reject-harness.py`), plus package keys.
The `locale` key
selects the reader pack for that file: most exempla are `en`, a minority are
`la`.

Below that, most files carry a `#` comment block: `What this teaches`,
`Common mistakes`, `See also`. Some also carry `GRAMMAR:`, `EXPECTED OUTPUT:`
and `BACKEND:` lines. These are for humans and `faber explain`; they do not
replace `EBNF.md`.

Not every exemplar shows current style: some exist to cover a migration or a
rejected form. Check one with `faber check`, and prefer a same-locale exemplar
from the keyword's own directory.

## How To Find An Example

1. Search `corpus/` frontmatter for the file whose `explains` lists the keyword.
2. Open that `.fab` file; files sharing its `term` are further examples.
3. If the term is user-facing, try `faber explain <term>` in the spelling of
   the code locale you are reading (`faber explain fn` in en).
4. For legacy spellings, check `corpus/reference/legacy-redirects.toml`.
5. For package-shaped proofs, search `corpus/product/`.

Example lookup (the key is the Latin identity; `discerne` is `match` in en):

```sh
rg -n '^explains = .*"discerne"' corpus
```

## High-Value Entry Points

Paths are under `corpus/` unless noted.

| Need | Start here (under `corpus/reference/`) |
| ---- | ---------- |
| first program | `keyword/incipit/salve-munde.fab` |
| CLI framework tour | `annotation/cli/cli.fab` |
| function declarations | `keyword/functio/functio.fab` |
| optional params | `operator-group/question-dot/optionalis.fab` |
| classes | `keyword/genus/genus.fab` |
| interfaces | `keyword/implendum/implendum.fab` |
| tagged unions | `keyword/discretio/discretio.fab` |
| pattern match | `keyword/discerne/discerne.fab` |
| switch-like dispatch | `keyword/elige/elige.fab` |
| imports | `keyword/importa/importa.fab` |
| inferred locals | `keyword/sit/` |
| null type / null value, nullable unions | `type/nihil/nihil.fab`, `literal/nulla/nulla.fab`, `keyword/est/est.fab`; grammar in `EBNF.md` |
| `optional` slots (la `sponte`) | `keyword/sponte/sponte.fab` |
| output | `keyword/nota/`, `keyword/mone/`, `keyword/vide/` (the `scribe` term maps to `keyword/scribe/nota.fab`) |
| failure / exit | `keyword/iace/`, `keyword/mori/`, `keyword/fac/`, `annotation/cape/`, `keyword/exitus/` |
| async / streams | `keyword/fiet/`, `keyword/fiunt/`, `keyword/fient/` |
| tests | `keyword/proba/`, `keyword/probandum/` |
| package frontmatter | `annotation/annotation/directiva.fab`; package fixtures under `corpus/product/` |
| collection intrinsics | the intrinsic family terms (`keyword/copia/`, `concept/vacua/`, …) |
| tensors / device types | `type/tensor/`, `type/vector/`, `type/sparsa/`, `type/` device families |
| kernels | `kernel/` |
| kernel tiers and device regions | `kernel/tier.fab`, `kernel/tier-la.fab`, `kernel/region.fab`, `kernel/region-reject.fab` |
| lane-local return placement (execution still pending) | `itera/filum-return-thread.fab` (intentional rejection); grammar `redde_stmt` |
| list length ranges and destination-sized short literals | `lista/ranged-length.fab`, `lista/ranged-short-literal.fab`, `genus/ranged-list-field-literal.fab` |
| first matching tensor or matrix element | `summa/reducta-first-en.fab`, `summa/reducta-first-decline.fab` |
| list search and whole-list append | `lista/find-optional-element.fab`, `lista/methodi-extende.fab`, `lista/methodi-extende-reject.fab` |
| ranged integer store policies | `operatores/ranged-saturating.fab`, `operatores/ranged-trapping.fab`, `operatores/ranged-wrapping.fab` |
| tensor rank, norm and English edge policies | `tensor/rank-norm.fab`, `tensor/edge-shift-policies.fab` |
| locale-sealed record imports | `importa/braced-field-latin-reject.fab`, `importa/braced-field-english-reject-la.fab` |
| mixed template-hole warning | `scriptum/template-mixed-holes.fab` |
| callable console output | `importa/selective-import-console-print.fab` |
| sized numerics (bare `i32`, `u8`, `f32`) | `typi/sized-numerus.fab`; retired wrappers and `inf` rejects in `typi/*-error.fab` |
| unbounded integer `inf` | `lista/literal-reuse.fab`, `typi/inf-literal-range-error.fab` |
| conversions (`↦`, `↤`, `via` hint) | `conversio/conversio.fab`, `conversio/via-hint.fab`, `assignatio/conversio-assign.fab` |
| float to integer rounding (`via Floor\|Ceil\|HalfEven\|Trunc`) | `conversio/float-to-int-via.fab` (reject: `float-to-int-reject.fab`) |
| sort expression (`sort via asc\|desc from xs`) | `sort/`, `lista/ordina-clavis.fab`; rejects `lista/sorted-key-retired.fab`, `itera/sort-source-reject-en.fab` |
| three collection reads (`xs[i]`, `get`, `at`) | `lista/reads-three-ways.fab` |
| copy / own / deep const | `mutabilitas/copy-bind-deep.fab`, `alias-on-bind.fab`, reject `const-share-into-var-reject.fab` |
| inferred constructor `_ { }` / `_ [ ]` and bare literals | `genus/inferred-constructor.fab`, `inferred-literals.fab` |
| tensor `axis` reductions, `mean` | `tensor/axis-builtins.fab`, `summa/mean-sugar.fab` |
| loop shape change | `itera/loop-shape-reject.fab`, `tabula/loop-store-adds-key-trap.fab` |
| compile-time (`const` constant, `comptime`, `embed`; la `fixum`, `praefixum`, `insere`) | `fixum/fixum.fab`, `praefixum/praefixum.fab`, `insere/insere.fab` |
| shared union fields | `commune/commune.fab` |
| bounded types (`ascii`, bounded `list`) | `bounded/` |
| decimals | `decimal/` (`d64` only; `d32` is removed) |
| operator tours | `operatores/` |
| multi-feature flows | `integratio/` |

## Grouped Families Worth Knowing

| Directory | Purpose |
| --------- | ------- |
| `operatores/` | comparatio, bitwise, optional-chain, function-types, metadata, etc. |
| `intrinseca/` | compiler-owned `set`, `string`, `int`, `float` method surfaces (`lista/` and `tabula/` have their own directories) |
| `integratio/` | multi-construct happy paths |
| `conversio/` | conversions and casts |
| `assignatio/` | assignment operators |
| `mutabilitas/` | access markers: `mut` / `own` / `copy` / `ref`, call-site markers (`call-marker.fab`), writable `own`/`copy` parameters (`own-param-writable.fab`, `copy-param-writable.fab`), own-argument and use-after-own rules (`own-arg-*.fab`) and their SEM rejections |
| `destructura/` | destructuring patterns |
| `literalia/` | literal forms including JSON |
| `meta/` | compiler metadata directives (`throws`, `require`, `reject`, `unstable`, `nondum-function` and `nondum-method` for bodiless unavailable functions and class methods, `versio`, `targets`; the `meta/` file names are the Latin `iacit`, `requirit`, `reice`, `nondum`) |

Package-shaped proofs live under `corpus/product/`, not in the language tree.

## Output Contracts

Exempla carry their expected stdout in a `+++ text stdout` section of the `.fab` file (add one to pin output).

A single corpus file checks and runs through the product binary (`faber check <file>`, `faber run <file>`; probe: `keyword/numerus/sized-numerus.fab` output equals its stdout section). Package fixtures run through `faber`.

To validate the corpus, run `faber corpus corpus/reference --target interpreter` from the repo root.

Narrow corpus work with `--domain`, `--category`, `--case` or `--filter`; the selectors add together (a case runs if any selector names it). Domain and category selection need a suite that declares domains, and an unknown exact case ID is an error. Ordered scans are described by `scan_expr` in `grammar/EBNF.md`; there is no `corpus/reference/scan/` path.

## Corpus sidecars

- Legacy redirects: `corpus/reference/legacy-redirects.toml`
- Excluded explain terms: `corpus/reference/excluded-terms.toml`
- Variant-cell ledger (which variant cells a corpus exemplum teaches): `corpus/reference/variant-cells.toml`

## Rule

Prefer opening the exact example file that declares the term in `explains` over relying on prose summaries here. When this file and the live corpus disagree, the corpus wins.
