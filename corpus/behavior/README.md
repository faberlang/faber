# corpus/behavior

Behavior cases extracted from Rust unit tests: run-this-
program, expect-this-output tests, as single-file corpus cases. Named and
shaped by the operator's case-directory standard and container ruling of
2026-11-04; it is one of the `corpus/` subtrees, beside `corpus/product/`
and `corpus/simulations/`, and is the suite at `corpus/behavior/`.
Graduation into `corpus/reference/` happens later, family by family, as
export-worthiness is decided.

## Numerical compositions

Run the [numerical compositions](numerical-compositions/) together from the
repository root. Each command reports a separate result for every case.

```sh
faber corpus corpus/behavior --filter numerical-compositions/ --device cpu
faber corpus corpus/behavior --filter numerical-compositions/ --device metal
```

The five workloads are row normalization, pairwise squared distances,
nearest-neighbor selection, stable softmax and two steps of heat diffusion.
The `host-*` cases exercise tensor expressions on the host even when a device
is selected. The `axis-sum-center` case isolates an axis sum consumed by a
second kernel. Compare it with the explicit grouped sum in row normalization.

Read the individual `status` and `reason` fields as well as the summary. A
successful suite can contain `refused` cases. The three `kernel-*` cases check
specific diagnostics for expanded views, grouped argmin and superscript powers
inside a reduction. Their stdout sections give the expected numerical answers
for use when support lands. Remove the corresponding diagnostic expectation
when converting one of these cases to an execution test.

## The standard (operator rulings 2026-11-04)

- **The unit is the case directory**, named for what it tests:
  `<subject>/<case-name>/main.fab`. A single-file case carries **no
  manifest** — a `faber.toml` is required only when a case is
  manifest-shaped (multi-file project, package identity, entry or
  build-kind declaration), and none of these are.
- **Grouping directories are by subject, ad hoc**, never by provenance.
  Provenance survives only as data: each case's `origin =` key names the
  Rust test it came from. Groups may nest only where a case count
  genuinely warrants it; this container is flat.
- **Oracles live in the file** (no runtime state in Git):
  - `+++ text|json|jsonl|base64 stdin|stdout|stderr` sections are the
    stream oracles and stdin; a missing section is not checked, a
    present-but-empty text section expects exactly empty output.
  - `[case.expect]` carries the case's own exit oracle
    (`exit`, `exit_nonzero`, `stdout_contains`, `stderr_contains`,
    `check_only`).
  - `diagnostics = ["CODE:issue", ...]` (top-level header key) is the
    reject oracle: the case must be refused with every token present.
    The corpus runner judges it on any target the invocation names. A
    target-specific expectation cannot be combined with this reject oracle.
- **CPU worker sweeps are a per-case target pin.** A case with
  `[case.targets.interpreter] engine = "cpu"` and `threads = [...]` runs
  `faber run --device cpu --threads N` at each declared count and is judged
  byte-identical across them; `[1, 2, 3, 7, 8]` is the default list. The
  `kernel-launch/` family uses this to exercise chunk publication at several
  cuts.
- **Device workloads are a target-side contract, not a per-file key.** Every
  case here is an ordinary host program; the gpu lane accepts only device
  workloads (numeric reference fixtures) and refuses this container wholesale
  at its fixture phase — a property of that lane, documented here once rather
  than declared in 716 files. A future device-workload case would declare
  itself, cfg-style, where the distinction matters.
- **Target expectations.** Targets are normally invocation-scoped
  (`faber corpus corpus/behavior --target <t>`). A case's own `[case.expect]`
  block judges the row on every target the invocation names unless a
  `[case.targets.<target>.expect]` block supplies that target's oracle instead.
  Target-specific oracles are not inherited by other targets. The
  `omitte/runner-rejects-omitte-without-incipit` case carries the case-wide
  oracle (nonzero exit, stderr containing `no entry function in MIR program`),
  and every executable target refuses a program with no `incipit` at startup
  with that text: the runner, C, S-expression, Python, Swift and TypeScript.
  A target-level `check_only` pin still makes the harness re-judge an
  entry-less library case by `check --lower`.

## What runs red, and where that is recorded

The 716 cases run on every target; a divergence is a failed row, not a
pin. The rows that fail on this checkout, each with its filed finding:

| Lane | Failed rows | Finding |
| --- | ---: | --- |
| runner | 10 session-vs-run (analysis accepts, reference run refuses) + 1 vector-shared SEM004 | `6ded3722`, `541c7a18` |
| clif-jit | 6 of the session-vs-run rows | `6ded3722` |
| clif-jit | 2 modular-division trap-text rows, 1 entry-less exit-0 row | `3dc2af9b` |
| clif-jit | 1 saturating<u64> clamp to i64::MAX, 1 octeti hex-vs-decimal list rendering | `61183dc9`, `dbfa0477` |

## Grouping map

Subjects were derived from the Rust source-file stems each case's
`origin` names (the stems were already thematic), dasherized, with three
classes of judgment cleanup:

1. **Provenance-shaped stems renamed.** `expr_test` (its cases read
   static fields) → `static-field/`; `empty_suite_test` (nested
   `probandum` suites) → `probandum-suite/`; every `*_run_test` stem
   loses the route suffix (`bounded_octeti_run` → `bounded-octeti/`,
   …); `ordo_conversio_test`/`ordo_order_test` merge into `ordo/`.
2. **Same subject across crates merged.** `copy_into_run_test` (MIR) +
   `copy_into_test` (semantic) → `copy-into/`; likewise `sink-into/`;
   `decimal_constant_join_test` existed in both crates and is one
   `decimal-constant-join/`.
3. **`runner_pipeline_test.rs` is provenance, not a subject**: its 222
   cases are split by their evident subjects below (the `runner-`/`mir-`
   name prefixes are the old lane, not the subject). Where a
   runner-pipeline subject matches a stem group, it merges in
   (`bounded-octeti`, `ordo`, `statica`, `text-get`).

| runner-pipeline name shape | Group |
| --- | --- |
| `mir-modular-word-*` | `modular-word/` |
| `conversio-assign-*`, `conversio-expr-*`, `runner-runs-conversio-assign-*` | `conversio-assign/` |
| `k11-*`, `runner-keeps-ordinary-index-strict` | `k11/` |
| `textus-to-*`, `runner-converts-textus-to-*` | `textus-conversio/` |
| `valor-*`, `octeti-to-valor-*` | `valor-conversio/` |
| `at-read-*` | `at-read/` |
| `cursor-stream-*`, `async-cursor-*` | `cursor-stream/` |
| `stepped-range-*` | `stepped-range/` |
| `lista-slice-*` | `lista-slice/` |
| `lista-take-*`, sums/longitudo/appends, list literals, `scribe-grouping`, `lista-u8-*`, `empty-list-literal` | `lista/` |
| `bounded-octeti-append-*` | `bounded-octeti/` (merged with the MIR stem group) |
| `regex-consentit-*` | `regex-consentit/` |
| `json-*`, `runner-rejects-direct-json-*` | `json-genus/` |
| `itera-ordo-*`, `ordo-order-compare-*` | `ordo/` |
| failable/generator/call-default/try-call/conversio-failure control flow | `failable-call/` |
| `figendum-*` | `figendum/` |
| `perge`/`rumpe`/numeric-loop | `loops/` |
| `runner-runs-<type>-conversio-fixture`, octeti-unify | `conversio-runtime/` |
| integer reports/traps/shifts, zero-divisor true-division, potentia exponent | `numerus-faults/` |
| tensor fixtures, tensor bracket/shape/ponde/narrowing, sparsa | `tensor/` |
| register/vector/matrix lane traps, lifts and glyph products | `register-lane/` |
| optional-slot stores | `optional/` |
| match/switch/variant/union rows | `match/` |
| textus concat/format/mone | `textus/` |
| `text-get-*` | `text-get/` (merged with the semantic stem group) |
| captured closures | `closures/` |
| `runner-initializes-top-level-const` | `statica/` (merged with the semantic stem group) |
| fractus fixtures | `fractus/` |
| nonnull/assertion rows | `assertio/` |
| singles: adfirma, lege, logic, function-call, tabula, nota, omitte | one group each |

127 groups hold the 716 cases; the largest are `register-lane/` (35),
`reduction/` (28), `optional-into-plain/` (21), `register-conversio/`
(20), `tensor/` (21).

## What is still in Rust, and why

The extraction reports (git history, `corpus-suites/extracted/**/*.report.json`
until commit `4dcfc94557`'s child removed them) recorded every Rust test
the extractor could not convert. Per provenance family, what remains and
why:

| Family | Cases out | Leftovers in Rust | Why they stay |
| --- | ---: | ---: | --- |
| runner-pipeline | 222 | 140 | 45 expects-failure (converted by later passes or hand work), 63 corpus-wrapper(+property) (re-run a corpus file; delete, some with a property to move), 9 no-run-call, 7 no-output-expectation, 6 non-literal-expectation, 6 other-assertion, 2 ignored-in-rust, 2 non-literal-source/statement |
| module-mir | 136 | 172 | 44 no-run-call (classifier/MIR-dump tests), 47 non-literal-source, 40 several-runs, 18 expects-failure, 10 other-assertion, 7 non-literal-expectation, 4 unrecognized-statement, 1 no-output-expectation, 1 unrecognized-run-tail |
| radix-semantic | 347 | 639 | 316 no-run-call (analysis-shape asserts), 84 kind-checked-rejection, 73 semantic-multi-assert, 66 non-literal-source, 58 unrecognized-statement, 30 no-assert-call, 8 expects-failure, 2 non-literal-issue |

Compiler-internal tests (MIR/HIR dump shape, lowering form, kernel host
and device split, classifiers) stay in Rust by ruling; the rest are
extraction backlog, not permanent residents.

## Running

```bash
cargo build --locked -p faber --bin faber-bare
target/debug/faber-bare corpus corpus/behavior --target clif-jit
```

The suite at `corpus/behavior/corpus.toml` points at this container
(`cases_dir = "."`); the container is the source of truth and no case is
copied into a separate suite.
