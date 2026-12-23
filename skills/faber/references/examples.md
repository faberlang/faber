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

Package fixtures (`faber.toml` packages such as `regio/`,
`contract-import/`, `proba-canary/`):

- `corpus/product`

Format goldens (`*.fab` with `*.format.expected`):

- `corpus/format`

Package fixtures live in `corpus/product/`; there is no `faber/corpus/` home
for them.

Norma exempla live in `native/norma/exempla/`; libraries outside this repo keep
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
  `method`, `annotation`, `conformance`, `literal`, `kernel`, … (count live directories under `corpus/reference/`).
- A term directory usually has the primary exemplum plus optional focused
  variants; sibling fixtures (embed files) travel with their exemplum.

## Metadata Conventions

Every corpus `.fab` begins with `+++` TOML frontmatter (the repo's own
checks enforce it). Keys seen: `term`,
`kind`, `category`, `grammar` (EBNF rule names), `canonical`, `summary`,
`syntax`, `aliases`, `related`, `locale`, `diagnostics` (a reject exemplum's
oracle: `diagnostics = ["E####", …]`, the flat `[EWI]nnnn` codes `faber check`
must draw, enforced by `scripta/grammar-reject-harness.py`), plus package keys.
The `locale` key
selects the reader pack for that file: most exempla are `en`, a minority are
`la`.

Below that, most files carry a `#` comment block: `What this teaches`,
`Common mistakes`, `See also`. Some also carry `GRAMMAR:`, `EXPECTED OUTPUT:`
and `BACKEND:` lines. These are for humans and `faber explain`; they do not
replace `grammar/sources/source.fg`.

Not every exemplar shows current style: some exist to cover a migration or a
rejected form. Check one with `faber check`, and prefer a same-locale exemplar
from the keyword's own directory.

## How To Find An Example

1. Search `corpus/` frontmatter for the file whose `explains` lists the keyword.
2. Open that `.fab` file; files sharing its `term` are further examples.
3. If the term is user-facing, try `faber explain <term>` in the spelling of
   the code locale you are reading (`faber explain fn` in en).
4. For package-shaped proofs, search `corpus/product/`.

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
| null type / null value, nullable unions | `type/nihil/nihil.fab`, `literal/nulla/nulla.fab`, `keyword/est/est.fab`; grammar in `grammar/sources/source.fg` |
| `optional` slots (la `sponte`) | `keyword/sponte/sponte.fab` |
| output | `keyword/nota/`, `keyword/mone/`, `keyword/vide/` (the `scribe` term maps to `keyword/scribe/nota.fab`) |
| failure / exit | `keyword/iace/`, `keyword/mori/`, `keyword/fac/`, `annotation/cape/`, `keyword/exitus/` |
| async / streams | `keyword/fiet/`, `keyword/fiunt/`, `operator/await-assign/` |
| tests | `keyword/proba/`, `keyword/probandum/` |
| package frontmatter | `annotation/annotation/directiva.fab`; package fixtures under `corpus/product/` |
| collection intrinsics | the intrinsic family terms (`keyword/copia/`, `concept/vacua/`, …) |
| tensors / device types | `type/tensor/`, `type/vector/`, `type/sparsa/`, `type/` device families |
| kernels | `kernel/` |
| kernel tiers and device regions | `annotation/nucleum/tier.fab`, `annotation/nucleum/tier-la.fab`, `keyword/machina/region.fab`, `reject/machina/region-reject.fab` |
| lane-local return placement (execution still pending) | `reject/itera-filum-return-thread/filum-return-thread.fab` (intentional rejection); grammar `redde_stmt` |
| list length ranges and destination-sized short literals | `operator-group/list-t-size-lo-dot-dot-hi/ranged-length.fab`, `ranged-short-literal.fab`, `keyword/genus/ranged-list-field-literal.fab` |
| first matching tensor or matrix element | `concept/reducta-first-en/reducta-first-en.fab`, `reject/reducta-first-decline/reducta-first-decline.fab` |
| list search and whole-list append | `concept/reperta-over-optional-elements/find-optional-element.fab`, `concept/extende/methodi-extende.fab`, `reject/extende-reject/methodi-extende-reject.fab` |
| ranged integer store policies | `operator-group/saturating-w-lo-dot-dot-hi/ranged-saturating.fab`, `operator-group/trapping-w-lo-dot-dot-hi/ranged-trapping.fab`, `operator-group/wrapping-w-lo-dot-dot-hi/ranged-wrapping.fab` |
| tensor rank, norm and English edge policies | `type/tensor/rank-norm.fab`, `type/tensor-edge-shift-policies/edge-shift-policies.fab` |
| locale-sealed record imports | `reject/importa/braced-field-latin-reject.fab`, `reject/importa/braced-field-english-reject-la.fab` |
| mixed template-hole warning | `existing-home/scriptum/template-mixed-holes.fab` |
| callable console output | `keyword/importa/selective-import-console-print.fab` |
| sized numerics (bare `i32`, `u8`, `f32`) | `keyword/numerus/sized-numerus.fab`; wrapper-hole reject `float<_>` in `reject/numerus/numerus-hole-error.fab` and `inf` rejects in `reject/inf/` |
| unbounded integer `inf` | `existing-home/lista/literal-reuse.fab`, `reject/inf/inf-literal-range-error.fab` |
| conversions (`↦`, `↤`, `via` hint) | `operator-group/conversion/conversio.fab`, `conversio/via/via-hint.fab`, `operator-group/conversion-assign/conversio-assign.fab` |
| float to integer rounding (`via floor\|ceil\|half_even\|trunc`) | `operator-group/conversion/float-to-int-via.fab` (reject: `reject/conversion/float-to-int-reject.fab`) |
| sort expression (`sort via asc\|desc from xs`) and `SortedMap<K, V, via asc\|desc>` | `concept/sort-list/`, `existing-home/ordina/ordina-clavis.fab`, `corpus/norma/sorted-map/`; rejects `reject/sorted-key-retired/sorted-key-retired.fab`, `reject/itera-sort-source-reject-en/sort-source-reject-en.fab` |
| three collection reads (`xs[i]`, `get`, `at`) | `existing-home/lista/reads-three-ways.fab` |
| copy / own / deep const | `concept/mutabilitas/copy-bind-deep.fab`, `alias-on-bind.fab`, reject `reject/mutabilitas/const-share-into-var-reject.fab` |
| inferred constructor `_ { }` / `_ [ ]` and bare literals | `keyword/genus/inferred-constructor.fab`, `inferred-literals.fab` |
| tensor `axis` reductions, `mean` | `method/tensor/axis-builtins.fab`, `concept/mean-sugar/mean-sugar.fab` |
| loop shape change | `reject/itera-loop-shape-reject/loop-shape-reject.fab`, `type/tabula/loop-store-adds-key-trap.fab` |
| compile-time (`const` constant, `comptime`, `embed`; la `fixum`, `praefixum`, `insere`) | `keyword/fixum/fixum.fab`, `keyword/praefixum/praefixum.fab`, `keyword/insere/insere.fab` |
| shared union fields | `annotation/commune/commune.fab` |
| bounded types (`ascii`, bounded `list`) | `type/ascii/`, `operator-group/bounded-collection-push/` |
| decimals | `operator-group/d64/`, `type/param-decimal/param-decimal.fab` (`d64`, `decimal[W, S]`, `decimal[S]`, `decimal`) |
| operator tours | `operator/`, `operator-group/` |
| multi-feature flows | `concept/integratio/` |

## Grouped Families Worth Knowing

| Directory | Purpose |
| --------- | ------- |
| `operator/`, `operator-group/` | comparison, bitwise, optional-chain, function-type, metadata and other operator families |
| `method/`, `type/` | compiler-owned `set`, `string`, `signed`, `float` method and type surfaces (`type/lista/` and `type/tabula/` cover the collections) |
| `concept/integratio/` | multi-construct happy paths |
| `conversio/`, `operator-group/conversion/`, `operator-group/conversion-assign/` | conversions, casts and conversion-directed assignment |
| `operator-group/assign/` | assignment operators |
| `concept/mutabilitas/`, `reject/mutabilitas/` | access markers: `mut` / `own` / `copy` / `ref`, call-site markers (`call-marker.fab`), writable `own`/`copy` parameters (`own-param-writable.fab`, `copy-param-writable.fab`), own-argument and use-after-own rules (`own-arg-*.fab`) and their semantic rejections |
| `keyword/ex/destructuring.fab`, `operator-group/cup/` | destructuring and pattern forms |
| `literal/` | literal forms including JSON |
| `annotation/` | compiler metadata directives: `@` itself (`annotation/annotation/directiva.fab`), `nondum` (en `unstable`, including `nondum-function`/`nondum-method` for bodiless unavailable functions and class methods), `versio`, `commune`, `cli`, `optio`, `nucleum`, `cape`, `ad`. Throw (`iacit`), require (`requirit`) and reject (`reice`) are modifier/keyword forms, not annotations: `modifier/iacit/`, `keyword/requirit/`, `keyword/reice/`, with rejects in `reject/requirit/` and `reject/reice/` |

Package-shaped proofs live under `corpus/product/`, not in the language tree.

## Output Contracts

Exempla carry their expected stdout in a `+++ text stdout` section of the `.fab` file (add one to pin output).

A single corpus file checks and runs through the product binary (`faber check <file>`, `faber run <file>`; probe: `keyword/numerus/sized-numerus.fab` output equals its stdout section). Package fixtures run through `faber`.

To validate the corpus, run `faber corpus corpus/reference --target clif-jit` (or omit `--target`, which defaults to `clif-jit`; `--target interpreter` requires a source build with `--features interpreter`) from the repo root.

Narrow corpus work with `--domain`, `--category`, `--case` or `--filter`; the selectors add together (a case runs if any selector names it). Domain and category selection need a suite that declares domains, and an unknown exact case ID is an error. Ordered scans are described by `scan_expr` in `grammar/sources/source.fg`; there is no `corpus/reference/scan/` path.

## Corpus sidecars

- Excluded explain terms: `corpus/reference/excluded-terms.toml`
- Variant-cell ledger (which variant cells a corpus exemplum teaches): `corpus/reference/variant-cells.toml`

## Rule

Prefer opening the exact example file that declares the term in `explains` over relying on prose summaries here. When this file and the live corpus disagree, the corpus wins.
