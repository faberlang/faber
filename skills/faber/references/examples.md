# Faber Example Corpus

Use this file to navigate exempla. Do not treat it as a hand-maintained file
list; count or search the live tree when needed.

## Canonical Index

- **Language corpus:** `corpus/reference/` — single-file exempla embedded into
  the `faber` binary for `faber explain` and `faber corpus`. Frontmatter lists
  owned explain terms under `explains = [...]`.
- **Behavior corpus:** `corpus/behavior/` — focused semantic and runtime
  behavior proofs.
- **Package fixtures:** `corpus/product/` — multi-file `faber.toml` packages
  (such as `corpus/product/contract-import/` and per-locale suites under
  `corpus/product/reader-locale/`).
- **Format goldens:** `corpus/format/` (`*.fab` paired with `*.format.expected`).
- **Norma exempla:** `native/norma/exempla/` (for example
  `native/norma/exempla/error-conversio/`).
- **Locale exemplars:** `locale/<id>/exemplars/salve-munde.<id>.fab` (one per
  shipped pack).

`faber explain` looks up terms by the active reader locale's spelling
(`--locale <id>`, else package `faber.toml` `[locale]`, else `en`): `fn`,
`match`, `norma:console` in `en`; `functio`, `discerne` in `la`. Corpus
frontmatter `explains` keys remain stable Latin identities mapped through the
active pack. Two entries sharing one spelling list as `spelling` and
`spelling (category)`.

## Layout & Metadata Rules

- Every `corpus/reference/` entry is a self-contained single `.fab` file under
  `corpus/reference/<kind>/<term-slug>/<file>.fab` (derived from frontmatter
  `kind` + `term` via `scripta/derive-corpus-reference`; see
  `corpus/reference/README.md`).
- Kinds include `keyword`, `modifier`, `reject`, `operator`, `operator-group`,
  `concept`, `type`, `conversio`, `method`, `annotation`, `conformance`,
  `literal`, `kernel`, and `existing-home`.
- Frontmatter (`+++ toml` … `+++ faber`) records `term`, `explains`, `kind`,
  `category`, `grammar`, `canonical`, `summary`, `syntax`, `related`, `locale`,
  and `diagnostics = ["E####", …]` on reject exempla (verified by
  `scripta/grammar-reject-harness.py`). Many entries also carry a
  `+++ latex explain` documentation section extracted by `faber explain`.
- Prefer a same-locale exemplar from the construct's own directory, and verify
  with `faber check` before mirroring (some files intentionally cover rejects
  or edge cases).

## How to Find an Example

1. Run `faber explain <term>` or `faber corpus search <query>` (also
   `faber corpus search --diagnostic E####`).
2. Search `corpus/reference/` frontmatter by stable Latin identity:
   ```sh
   rg -n '^explains = .*"discerne"' corpus/reference
   ```
3. Open the matched `.fab` file and check its `locale` frontmatter before
   copying spellings.
4. For multi-file package proofs, search `corpus/product/`.

## High-Value Entry Points

Paths are under `corpus/reference/` unless a full repo path is shown.

| Need | Start here |
| --- | --- |
| First program | `keyword/incipit/salve-munde.fab` |
| Console output (`console.out ⇇`, `norma:console`) | `operator/transfer/transfer.fab`, `keyword/importa/selective-import-console-print.fab`, `native/norma/src/console.fab` |
| `arena` scoped child-arena modifier | `modifier/arena/arena.fab`, `modifier/arena/arena-promoted-returns.fab` |
| Route declarations (`answer` / `external`), `call`, and `open` channels | `keyword/responsum/answer-decl.fab`, `corpus/behavior/ad-routes/direct-call-and-open/` |
| `pass` no-op & `void` unit literal (`tacet`) | `keyword/tacet/tacet.fab` |
| `do eligible` placement scope (`idonea`) | `keyword/idonea/eligible.fab` |
| `until` loop stop guard (`donec`) | `keyword/donec/donec-en.fab` |
| Model A bounded text `string[N]` & scalar reads | `type/textus/bounded-string-literal.fab`, `type/textus/textus-methods.fab` |
| Zero-copy UTF-8 bytes borrow `s.bytes()` | `corpus/behavior/text-bytes-view/` |
| Guillemet raw strings `«…»` | `existing-home/guillemet/guillemet-quotes.fab` |
| CLI framework tour | `annotation/cli/cli.fab` |
| Function declarations & inferred locals | `keyword/functio/functio.fab`, `keyword/sit/` |
| Optional params & chaining | `operator-group/question-dot/optionalis.fab` |
| Classes, interfaces, tagged unions, records | `keyword/genus/genus.fab`, `keyword/implendum/implendum.fab`, `keyword/discretio/discretio.fab`, `keyword/ratio/ratio.fab` |
| Pattern `match` & `switch` dispatch | `keyword/discerne/discerne.fab`, `keyword/elige/elige.fab` |
| Imports & locale-sealed record imports | `keyword/importa/importa.fab`, `reject/importa/braced-field-latin-reject.fab` |
| Null type / null value / type satisfaction | `type/nihil/nihil.fab`, `literal/nulla/nulla.fab`, `keyword/est/est.fab` |
| `optional` fields (la `sponte`) | `keyword/sponte/sponte.fab` |
| Failure, guards, `do/catch`, exit | `keyword/iace/`, `keyword/mori/`, `keyword/fac/`, `annotation/cape/`, `keyword/requirit/`, `keyword/reice/`, `keyword/exitus/` |
| Error-conversion seam (`@ conversion`) | `native/norma/exempla/error-conversio/` |
| Async / generators / await-assign | `keyword/fiet/`, `keyword/fiunt/`, `operator/await-assign/` |
| Tests & suites | `keyword/proba/`, `keyword/probandum/` |
| Tensors, vectors, matrices, sparse, rank/norm/edges | `type/tensor/rank-norm.fab`, `type/tensor-edge-shift-policies/edge-shift-policies.fab`, `type/vector/`, `type/sparsa/` |
| Kernels, tiers, `f64` CPU, `do device` regions | `kernel/f64-cpu/f64-cpu.fab`, `annotation/nucleum/tier.fab`, `keyword/machina/region.fab`, `reject/machina/region-reject.fab` |
| `return thread` placement rules | `reject/itera-filum-return-thread-lowering-pending/return-thread-lowering-pending.fab` |
| List length ranges & short literals | `operator-group/list-t-size-lo-dot-dot-hi/ranged-length.fab`, `operator-group/list-t-size-lo-dot-dot-hi/ranged-short-literal.fab`, `keyword/genus/ranged-list-field-literal.fab` |
| First-match, carried-state & lockstep reductions | `concept/reducta-first-en/reducta-first-en.fab`, `concept/reducta-range-en/reducta-lockstep-check.fab` |
| Ordered prefix scans (`scan via`) | `corpus/behavior/scan/inclusive-exclusive-and-descending-sum-scans-keep-source-order/` |
| List search & whole-list append | `concept/reperta-over-optional-elements/find-optional-element.fab`, `concept/extende/methodi-extende.fab` |
| Ranged store policies (`saturating`, `trapping`, `wrapping`) | `operator-group/saturating-w-lo-dot-dot-hi/ranged-saturating.fab`, `operator-group/trapping-w-lo-dot-dot-hi/ranged-trapping.fab`, `operator-group/wrapping-w-lo-dot-dot-hi/ranged-wrapping.fab` |
| Sized numerics, numeric generics & `inf` | `keyword/numerus/sized-numerus.fab`, `type/inf/inf.fab`, `concept/float-param/float-param.fab`, `concept/signed-param/`, `concept/unsigned-param/` |
| Decimals (`d64`, `decimal[W, S]`) | `operator-group/d64/`, `type/param-decimal/param-decimal.fab` |
| Conversions (`↦`, `↤`, `via`, float-to-int) | `operator-group/conversion/conversio.fab`, `conversio/via/via-hint.fab`, `operator-group/conversion-assign/conversio-assign.fab`, `operator-group/conversion/float-to-int-via.fab` |
| Sort expression & `SortedMap` | `concept/sort-list/`, `existing-home/ordina/ordina-clavis.fab`, `corpus/norma/sorted-map/` |
| Three collection reads (`xs[i]`, `.get()`, `.at()`) | `existing-home/lista/reads-three-ways.fab` |
| Ownership markers (`copy`/`own`/`ref`/`mut`) | `concept/mutabilitas/copy-bind-deep.fab`, `concept/mutabilitas/alias-on-bind.fab`, `concept/mutabilitas/call-marker.fab`, `concept/mutabilitas/own-param-writable.fab`, `concept/mutabilitas/copy-param-writable.fab` |
| Inferred constructors `_ { }` & bare literals | `keyword/genus/inferred-constructor.fab`, `keyword/genus/inferred-literals.fab` |
| Tensor `axis` reductions & `mean` | `method/tensor/axis-builtins.fab`, `concept/mean-sugar/mean-sugar.fab` |
| Loop mutation & shape checks | `reject/itera-loop-shape-reject/loop-shape-reject.fab`, `type/tabula/loop-store-adds-key-trap.fab` |
| Compile-time (`const`, `comptime`, `embed`) | `keyword/fixum/fixum.fab`, `keyword/praefixum/praefixum.fab`, `keyword/insere/insere.fab` |
| Shared union fields & `@ unstable` | `annotation/commune/commune.fab`, `annotation/nondum/nondum-function.fab`, `annotation/nondum/nondum-method.fab` |
| Bounded `ascii` & bounded `list` | `type/ascii/`, `operator-group/bounded-collection-push/` |
| Set/range inclusion & math prefix words | `operator-group/set-inclusion/set-inclusion-glyphs.fab`, `type/intervallum/range-inclusion.fab`, `operator-group/math-word/` |
| Multi-feature flows | `concept/integratio/` |

## Grouped Families Worth Knowing

| Directory (under `corpus/reference/`) | Purpose |
| --- | --- |
| `operator/`, `operator-group/` | Comparisons, bitwise, optional-chain, function types, conversions, assignments, transfer `⇇` |
| `method/`, `type/` | Compiler-owned type and method surfaces (`type/lista/`, `type/tabula/`, `type/textus/`, `type/tensor/`) |
| `concept/mutabilitas/`, `reject/mutabilitas/` | `mut` / `own` / `copy` / `ref` binding, call-site, and escape rules |
| `conversio/`, `operator-group/conversion/` | Explicit `↦`, `↤`, `via` hints, and checked conversion failures |
| `keyword/ex/destructuring.fab`, `operator-group/cup/` | Destructuring and union/pattern forms |
| `annotation/` | Compiler metadata directives: `@`, `unstable` (`nondum`), `version`, `shared` (`commune`), `cli`, `option`, `kernel`, `catch` (`cape`) |
| `modifier/` | Postfix callable modifiers (`arena`, `iacit` / `⇥`) |

## Output Contracts & Running Corpus Verification

Exempla pin expected output inline via `+++ text stdout` (or `json`, `jsonl`,
`base64 sha256:…`) sections inside the `.fab` file.

- Verify a single exemplar: `faber check <file>` and `faber run <file>`.
- Verify the reference suite: `faber corpus corpus/reference` (defaults to
  `clif-jit` on `--device cpu`; pass `--device metal|cuda|amd` for GPU runs).
- Narrow a run with `--domain`, `--category`, `--case`, or `--filter` (union
  semantics: a case runs if any selector names it; unknown `--case` IDs error).
- Corpus sidecars: `corpus/reference/excluded-terms.toml` and
  `corpus/reference/variant-cells.toml`.

## Rule

Open the exact exemplar file declaring the term in `explains` rather than
relying on prose summaries. When this index and the live corpus disagree, the
live corpus wins.
