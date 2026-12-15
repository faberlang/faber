# One case runner for `faber test`, `faber corpus` and `faber perf`

**Status:** proposed, awaiting operator approval (2026-11-21, against
`d150f81de0658122a63bc527f5dc662ce6c58fe9`). This document is the inventory and
migration plan. It changes no manifest and no CLI surface until approved.

**Delivered here:** the inventory and the proposal below. **Still open:** the
operator's sign-off (Phase 0) and Phases 1-6, the implementation. The tracking
issue stays open until the three commands run on the shared runner and the old
manifests are migrated.

## Why

The operator asked for one runner and one manifest format because the three
commands already do the same job:

- discover cases;
- select a subset;
- build or prepare each case;
- run processes with a wall-clock bound;
- compare an outcome with an expectation;
- print a row per case, and JSON Lines for the automation results database.

Today each command owns its own discovery, selection, manifest reader, process
loop, judging vocabulary and row shape. `faber corpus` and `faber perf` share
only the low-level TOML loader, directory walker, bounded child runner and JSONL
writer (`crates/faber/src/commands/corpus/shared.rs`). `faber test` uses none of
that. Each new selection flag or reporting field is implemented two or three
times.

The goal is not to make one command do everything. It is to have one case
model and one execution pipeline underneath three command names, with the
command choosing the case kind it serves.

## Inventory

Counts are for this checkout: 12 `corpus/*/corpus.toml` suites, 73
`case.toml` files, 13 `perf.toml` scenarios, and 108 `.fab` files carrying a
`+++ faber test` section. There are no `.proba` files in the tree at this
commit.

### Already shared

| Piece | Location | Used by |
| --- | --- | --- |
| Strict TOML parse with file context | `corpus/shared.rs::parse_toml` | corpus, perf |
| Deterministic directory walk helper | `corpus/shared.rs::directory_entries` | corpus, perf |
| Bounded process-group child (pipes, timeout, group kill) | `corpus/shared.rs::run_bounded` | corpus, perf, corpus `test_section` |
| JSONL writer | `corpus/shared.rs::write_jsonl` | corpus, perf |

Nothing above knows what a case, a target, a kind or a result row is. That is
why the sharing stops at the process boundary.

### `faber test`

| Axis | Today |
| --- | --- |
| Input | A package directory, a `.fab` file, or a `.proba` file; a manifest-less directory is refused. |
| Discovery | Proba inventory from analyzed HIR (`proba::inventory_cases`): `proba`/`probandum` metadata in source. `+++ faber test` sections, test-only `.fab` files and `.proba` files are all source cases. |
| Manifest | None. `faber.toml` only supplies package identity, layout, locale and device policy. Inline tests are declared in source. |
| Selection | `--filter` (repeatable and positional), `--skip`, `--include`, `--exclude`, `--name`, `--suite`, `--tag`, `--exact`, `--focused`, `--include-ignored`, `--fail-fast`, `--list`, `--test-timeout`. |
| Build | Package analysis, HIR to MIR lowering, MIR validation. No external build. |
| Execution | One Cranelift JIT process per case (`package::clif_cases`), serial. `--device cpu` dispatches kernels through a CPU session; `auto` opens none; interpreter and GPU devices are refused. |
| Expectation | Assertions inside the case, plus `erratur`, `omitte`, `futurum`, `solum`, `solum-in`, `tag`, `temporis`, `metior`, `repete`, `fragilis` modifiers. A JIT decline is `blocked`, never a pass. |
| Statuses | `passed`, `failed`, `blocked`, `skipped`; list mode prints `listed` with no execution. |
| Report | Text lines and a summary; `--json` prints one object `{success, passed, failed, blocked, skipped, cases, census}` with per-case `{path, unit, name, suite, status, duration_ms, reason, gap}`. |
| Exit | Nonzero on any failed/blocked case; empty selection is an error unless `--allow-no-tests`; configuration, source and analysis diagnostics keep their shared exit classes. |
| Remote | None. |

### `faber corpus`

| Axis | Today |
| --- | --- |
| Input | A suite directory containing `corpus.toml`, or a bare `.fab` file/package (only the built-in `interpreter` and `clif-jit` lanes accept a bare input). |
| Discovery | `find_cases` walks `cases_dir`: a directory with `case.toml` is a case, a directory with `faber.toml` is a package case, any other `.fab` file is a self-describing case; an explicit `cases` list replaces the walk. `[roots]` names input roots that may live outside the suite. |
| Manifest | Two files plus an inline form: `corpus.toml` (suite), `case.toml` (case), and a `+++ toml` header's `[case]` table in a `.fab` case. Stream sections (`+++ text stdin|stdout|stderr`, `json`, `jsonl`, `base64 ... sha256:`) carry input and output goldens. |
| Suite manifest keys | `version`, `cases_dir`, `cases`, `group`, `embedded_only`, `[targets.<name>]`, `[roots]`, `[domains]`, `[product_categories]`. |
| Case manifest keys | `version`, `id`, `group`, `category`, `domain`, `input_root`, `input`, `args`, `[expect]` (`exit`, `exit_nonzero`, `stdout_contains`, `stderr_contains`, `files`, `check_only`), `[targets.<name>]` (invocation only: `args`, `device_mode`, `timeout_secs`). |
| Targets | Invocation-scoped. Built-in lanes: `interpreter`, `clif-jit`. Recipe lanes: `rust`, `canonical`, `gpu`, plus standard `go`, `ts`, `python`, `wasm`, `clif`, `sexp`, `c`, `swift`, `roundtrip`, `mir`. A suite `[targets.<name>]` table overrides the harness default whole. |
| Recipe keys | `runtime`, `runtime_tool`, `mode`, `emit`, `extension`, `prepare`, `build`, `run`, `package_run`, `product`, `release`, `files`, `links`, `stdout_lines`; command templates use `{suite}`, `{runtime}`, `{workspace}`, `{case_dir}`, `{source}`, `{artifact}`. |
| Execution | Built-in lanes run in memory through this `faber` binary; recipe lanes emit/build/run external artifacts (`rust` and `canonical` compile Cargo); `gpu` uses the GPU executor. Bounded children, per-case workspace. |
| Expectation | Case-owned oracle shared by every target: exit, streams, fragments, file SHA-256, diagnostic reject tokens, `check_only`. Named target capability refusals are `refused`; no program for a lane is `not-applicable`; timeouts, crashes and tool failures are failures. On the `clif-jit` and `interpreter` lanes, a `+++ faber test` section runs through `faber test` after a passing program and can fail the case. |
| Statuses | `pass`, `fail`, `refused`, `not-applicable`, plus `skip`/`blocked` in the test sub-step. |
| Report | One JSON object per case on stdout (`schema:1`, `type:"case"`, `case`, `target`, `status`, `reason`, `command`, `exit`, `timing_ms`, optional `tests`/`phase`/`lower_command`), a summary row, and a human summary on stderr. |
| Exit | A completed run returns zero regardless of verdicts; configuration/setup failures keep classified exits. Consumers decide policy from rows. |
| Remote | None. |

### `faber perf`

| Axis | Today |
| --- | --- |
| Input | A scenario directory with `perf.toml`, or a parent directory whose descendants contain `perf.toml`. |
| Discovery | Deterministic walk for `perf.toml`, skipping `target`, `.git` and dot entries. |
| Manifest | Strict version-1 `perf.toml`: `version`, `cases_dir`, `[baseline]` (`setup`, `run`), `[[variant]]` (`name`, `directory`, `device`, optional `build_flags`), `[input]` (exactly one of `command`, `file`), `[sizes.smoke]`/`[sizes.medium]`/`[sizes.large]` (all three required, each `parameters`), `[check]` (`command`), `[timing]` (`warmups`, `repetitions`). Unknown keys fail. |
| Selection | `--size` (`smoke`, `medium`, or `large`; default `medium`), `--variant`, `--reps`, `--json`. |
| Build | For every selected variant: copy the package to `$TMPDIR`, keep only the entry file's first Faber code section, run `faber build --release --target rust` (hard-coded target) with `CARGO_TARGET_DIR` in scratch, then locate the Cargo-named binary. |
| Execution | One untimed baseline reference run; then warm-ups and measured repetitions of baseline and variants in a rotating interleaved order, each in a fresh process, wall-clock timed. Setup and input generation are outside timing; checks run outside timing. |
| Expectation | The scenario's `[check].command` compares candidate output with the reference and input. Checks gate; timings are observations and never gate. |
| Report | A comparison table (median, linear p10/p90, ratio to baseline, check verdict) and optional JSONL rows `{scenario, variant, device, size, baseline_samples_seconds, samples_seconds, baseline_median_seconds, median_seconds, p10_seconds, p90_seconds, ratio_to_baseline, check, commit, host, load_average_at_start}`. |
| Exit | Nonzero when a check fails; zero when all checks pass, regardless of ratio. |
| Remote | None. |

`performance/*/scenario.toml` is scenario-local Python metadata read by
scenario adapters (`verify.py`, `scenario.py`, `bench.py`), not by
`faber perf`. It is not a runner manifest and is not part of this migration.

### What differs, and what must not change

| Concern | test | corpus | perf |
| --- | --- | --- | --- |
| Case identity | source case | suite path / manifest id | scenario + variant + size |
| Manifest | none | `corpus.toml` + `case.toml` + header | `perf.toml` |
| Build | JIT only | recipe-driven | hard-coded release Rust |
| Compare | in-source assertions | streams, exit, files, diagnostics | shell checker |
| Status words | passed/failed/blocked/skipped | pass/fail/refused/not-applicable | pass/fail |
| Exit policy | nonzero on a bad case | zero on a completed run | nonzero on a bad check |
| Selection | rich source filters | suite/domain/category/case | size/variant/reps |
| Output | text or one JSON object | JSONL + summary | table + JSONL |

The migration must preserve every row identity, status word, filter meaning,
exit policy and measurement rule above. Unifying the implementation is not
permission to change what a verdict means.

### Retired and out of scope

- `--on runpod` and `--on droplet` do not exist in this tree. Remote GPU
  execution lives in the separate `scripta/runpod` and `scripta/droplet`
  verification harnesses, not in these commands. The RunPod half of the
  original request is retired. The design leaves an executor seam (below) but
  does not add a remote flag.
- `performance/*/scenario.toml` and the Python scenario adapters stay
  scenario-local.
- GPU performance environments (`scripta/gpu-perf`) stay separate.
- The MIR interpreter is not used to verify this work.

## Proposal

### Vocabulary

- **Suite**: an optional directory container with a suite manifest. It supplies
  discovery root, build recipes, input roots and the category/domain table.
- **Case**: one runnable unit. It has one kind and one case manifest (or a
  self-describing `.fab` file, or an inline `[case]` header). A case never
  requires a suite.
- **Kind**: what the case is and therefore how it is prepared, run and judged:
  `unit`, `program` or `performance`.
- **Target**: the build/execution lane (`clif-jit`, `rust`, `c`, ...). For the
  `unit` kind the only executor is the Cranelift JIT.
- **Device**: the runtime device (`auto`, `cpu`, `metal`, `cuda`, `amd`) where
  the target supports one. Target and device are separate axes; today `perf`
  conflates the Rust build target with the `device` label.
- **Selector**: the normalized filter set shared by all commands.
- **Row**: one canonical result record; each command renders its current view
  from it.

### Kinds

| Kind | What it is | Where it runs | Expectation section | Timing section |
| --- | --- | --- | --- | --- |
| `unit` | Source-declared proba cases in a package/file, or a source file's `+++ faber test` section | Cranelift JIT, one process per case | In-source assertions plus modifiers; `[unit]` pins selection and policy | None |
| `program` | A Faber source or package run by a target; corpus behavior and corpus reference are both this kind | Built-in JIT/interpreter, or a recipe-built artifact | `[expect]`, stream sections, `[targets.<name>]` pins | None (checks only) |
| `performance` | A candidate program measured against a baseline, with sizes and repetitions | Recipe-built artifact, fresh process per sample | `[check].command` against `{reference}` | `[baseline]`, `[[variant]]`, `[input]`, `[sizes.*]`, `[timing]` |

Behavior and reference are not separate kinds. They are the same `program`
kind in different suites; a reference case's oracle is in its own file, and a
behavior case may add diagnostics or a test section. Keeping them one kind is
what makes the existing corpus suites migrate without semantic edits. If the
operator wants `behavior` and `reference` as distinct kind names, they become
metadata on the same kind, not a fourth execution path.

### One case manifest

`case.toml` is the one case format. It keeps its existing name because it
already names the unit, and gains a required `kind` and `version = 2`.
`perf.toml` retires into this format. The inline `+++ toml` `[case]` table is
the same format minus the keys that locate the case (`version`, `id`, `kind`
defaults to `program`, `input`, `input_root`); it cannot declare
`performance`, which needs external processes.

```toml
# Program case (corpus behavior/reference).
version = 2
kind = "program"
id = "reference/literal/float-fold"   # default: manifest path below cases_dir
group = "language"                    # metadata; suite default when absent
category = "literal"                  # in the suite [domains] partition
domain = "text"                       # optional; must agree with category
input = "main.fab"                    # or a package directory
args = []

[expect]
exit = 0
stdout_contains = "ok"
check_only = false
files = [{ path = "out.bin", sha256 = "..." }]

[targets.rust]                        # invocation only, never an outcome
args = ["--release"]
timeout_secs = 240

[program]
tests = "auto"                        # auto | require | none: the +++ faber test step
```

```toml
# Unit case: a manifest face for source-declared proba cases.
version = 2
kind = "unit"
id = "norma/math"
input = "."
group = "norma"

[unit]
include = ["math/*"]                  # source-path patterns, as faber test --include
exclude = []
forbid_only = true                    # a focused test fails instead of hiding others
only_in = "linux"
timeout_secs = 120
```

```toml
# Performance case: the former perf.toml, with kind and version added.
version = 2
kind = "performance"
id = "perf/numba-heat2d"
group = "performance"

[baseline]
setup = "cd {root} && bash performance/numba-heat2d/baseline/setup.sh"
run = "python3 perf_adapter.py baseline {input} {output}"

[[variant]]
name = "scalar"
directory = "faber"                   # relative to this case manifest
device = "cpu"
build_flags = []
target = "rust"                       # optional build recipe; default rust

[input]
command = "printf '%s\\n' {size} > {output}"

[sizes.smoke]
parameters = "9 13 3"
[sizes.medium]
parameters = "127 193 12"
[sizes.large]
parameters = "512 512 10"

[check]
command = "python3 perf_adapter.py check {output} {reference} {input}"

[timing]
warmups = 1
repetitions = 3
```

Rules that stay:

- Unknown keys fail the load (`deny_unknown_fields`).
- `version = 2` is required for new files. The loaders read `version = 1` for
  one migration cycle (below) and reject anything else.
- A section that does not belong to the case's kind is an unknown key for that
  kind (for example `[baseline]` in a `program` case).
- `input`, `args`, `[expect]` and `[targets.*]` keep their current meanings for
  `program`; `[baseline]`, `[[variant]]`, `[input]`, `[sizes.*]`, `[check]` and
  `[timing]` keep their current meanings for `performance`. The three sizes
  (`smoke`, `medium`, `large`) stay required exactly as today.
- `cases_dir` is dropped for performance cases: all 13 manifests use `"."`, so
  paths resolve from the case manifest directory, as a case's `input` already
  does. A suite may still use `cases_dir`.
- `[unit]` never carries output goldens. A unit case's expectation is its
  assertions; `[unit]` only selects source cases and pins runner policy.
- A `program` case with a `+++ faber test` section still runs that section
  through the unit executor after a passing program on the in-memory lanes;
  `[program].tests` defaults to `auto` (run when present), `require` fails
  when absent, and `none` skips it.

### One suite container

The suite file stays `corpus.toml`, at `version = 2`. It is a container index,
not a case format: it supplies discovery, build recipes, roots and the
category/domain partition. A case directory needs no suite file.

```toml
version = 2
cases_dir = "."
cases = []                 # explicit list replaces discovery when non-empty
group = "bench"
default_kind = "program"   # kind for self-describing .fab/package cases
embedded_only = false

[targets.rust]
runtime = "../../runtime/rust"
release = true

[roots]
corpus = "../../corpus"

[domains]
numerics = ["integer", "float"]
```

`default_kind` is new but only matters for self-describing `.fab`/package
cases: today's corpus defaults to `program`, and `unit` cases are declared by a
`case.toml` so they can carry `[unit]`. A suite with `default_kind = "unit"`
lets a test-only directory be self-describing.

### Result rows

One canonical row, one JSONL stream, with the current per-command keys kept in
their existing places where a consumer already reads them:

```json
{
  "schema": 2,
  "type": "case",
  "kind": "program",
  "case": "reference/literal/float-fold",
  "suite": "reference",
  "group": "language",
  "category": "literal",
  "domain": "text",
  "target": "clif-jit",
  "device": "auto",
  "status": "pass",
  "reason": null,
  "command": {"argv": ["faber", "run", "..."], "cwd": "/repo/corpus/reference/literal/float-fold"},
  "exit": 0,
  "timing_ms": {"discover": 0.0, "build": 0.0, "run": 0.0, "compare": 0.0, "total": 0.0},
  "program": {"tests": {"passed": 2, "failed": 0, "skipped": 0, "blocked": 0}},
  "unit": null,
  "performance": null
}
```

- `status` is the union: `pass`, `fail`, `skipped`, `blocked`, `refused`,
  `not-applicable`. `listed` stays a display/report state, not a verdict.
- `unit` carries `{path, unit, name, suite, duration_ms, gap, stdout, stderr}`
  for the test view.
- `performance` carries the former perf row fields
  (`scenario`, `variant`, `size`, samples, medians, ratio, check, commit,
  host, load average) unchanged.
- A summary row uses the same envelope with `type = "summary"` and counts. The
  current corpus summary and the current `faber test` report stay as
  compatibility projections over the same counts.
- During the migration window the corpus view keeps `schema: 1` and its current
  keys, the perf view keeps its current schema-less keys, and the test report
  keeps its current object; only the canonical row and the final row switch
  use `schema: 2`.
- A per-command `ExitPolicy` decides the process status. It is not part of the
  row: corpus stays zero on a completed run, test stays nonzero on a bad case,
  perf stays nonzero on a bad check.

The automation database contract is user-facing. The migration updates
`scripta/render-corpus-matrix.py` and any in-tree perf consumer in the same
change as the row switch, and the external ingestion contract is an approval
item below.

### The runner

A new `crates/faber/src/commands/runner/` module owns the pipeline. The three
command files become thin adapters that parse their own flags and choose a kind.

| Stage | Shared responsibility | Kind-specific hook |
| --- | --- | --- |
| Discover | Walk a directory deterministically; find suite/case manifests, `.fab` files and packages | `unit` also inventories source cases; `performance` looks for performance-kind cases |
| Load | Parse and validate the kind, the suite recipes and the selector tables | `program` resolves sections and target pins; `performance` resolves sizes and variants |
| Select | `Selector` with positive substring filters, skips, exact, suite, tag, name, case ids, domain/category, include/exclude globs | Command flags map onto it |
| Plan | Resolve the target recipe, working directory, timeout, scratch and environment | `unit` lowers MIR; `program` chooses built-in vs recipe lane; `performance` builds each variant once |
| Execute | Bounded child, process-group cleanup, captured streams, optional timing | `unit` runs one JIT case process; `program` runs the program (and optional test step); `performance` interleaves baseline and variants |
| Judge | Merge `[expect]` with kind-specific evidence into a status and reason | `unit` maps proba outcomes; `program` compares streams/exit/files/diagnostics; `performance` runs `[check]` |
| Report | Canonical row, JSONL, human table/summary | Command-specific text and compatibility views |

The executor seam is a small trait with three implementations:
`jit` (unit, and the in-memory program lane), `external` (recipe build/run),
and `measured` (external plus interleaved timing). A remote executor would fit
here, but none is added; the retired RunPod/droplet surface stays outside.

Build recipes move to one type (today's corpus `[targets.<name>]` is already
the superset). Perf's hard-coded Rust release build becomes the default `rust`
recipe plus `[[variant]].target`; the recipe still adds `--release` for a
performance case and still keeps only the entry file's first Faber code section
before building.

### CLI surface

No command is renamed and no existing flag is removed. Each command implies its
kind; an explicit `--kind` is not needed for the three current entry points.

| Command | Kind | Existing flags kept | New or changed |
| --- | --- | --- | --- |
| `faber test` | `unit` | every flag listed in the inventory | accepts a suite or case path in addition to a package/file; reads `[unit]` when present; uses `--json` for machine-readable output |
| `faber corpus` | `program` | `--target`, `--filter`, `--domain`, `--category`, `--case` | accepts a parent directory of cases; `--target` still names the recipe lane |
| `faber perf` | `performance` | `--size`, `--variant`, `--reps`, `--json` | reads `case.toml`; legacy `perf.toml` accepted during migration |

`faber test` keeps source discovery as its default. A package with no manifest
keeps running its inline and test-only cases exactly as today; the manifest is
an opt-in way to pin selection and policy, not a new requirement.

## Migration order

The order is chosen so each step is independently reversible and no step
leaves a command without a working reader.

### Phase 0 — Approval

Operator approves or amends the choices in the sign-off list. No code before
this.

### Phase 1 — Extract the runner, no user-facing change

- Move `corpus/shared.rs` into `runner/process.rs` and `runner/manifest.rs`.
- Add the canonical `CaseRow`, `Status`, `Selector`, `TargetRecipe` and the
  stage traits.
- Keep `commands/test.rs`, `commands/corpus.rs` and `commands/perf.rs` as the
  only entry points; their current paths call the new stages through v1
  adapters.
- Acceptance: no manifest file changes; targeted `cargo test -p faber` passes;
  a fixed corpus subset (`--target clif-jit`), one perf smoke scenario and one
  test package produce the same case ids, statuses, flags and exit codes as
  before, with timings normalized.

### Phase 2 — `faber perf` on the runner

- Read `perf.toml` as a v1 performance case; emit canonical rows through the
  perf compatibility view.
- Replace the hard-coded build with the `rust` recipe default; preserve the
  setup/input/reference order, rotating interleave, warm-up discard, and
  "checks gate, timings do not".
- Acceptance: `faber perf performance/<scenario> --size smoke --json` has the
  same check verdict, sample count and row keys as before; run two scenarios,
  including one with multiple variants.

### Phase 3 — Migrate the performance manifests

- Add a deterministic migrator (under `scripta/`) that writes `case.toml` from
  each of the 13 `perf.toml` files: `version = 2`, `kind = "performance"`, `id`,
  drop `cases_dir`, keep every other key and relative path.
- Keep the v1 `perf.toml` reader for one cycle; a directory with both files
  prefers `case.toml` and reports the stale `perf.toml`.
- Acceptance: all 13 scenario directories run from `case.toml`; removing
  `perf.toml` changes no verdict.

### Phase 4 — `faber corpus` on the runner and corpus manifest migration

- Route both the suite path and the bare-input path through the runner.
- Add `kind = "program"` and `version = 2` to the 73 `case.toml` files; add
  `version = 2` to the 12 suite manifests. Inline `[case]` headers keep working
  and default to `program`.
- Preserve lane dispatch (`clif-jit`, `rust`, `canonical`, `gpu`, external
  recipes), the `+++ faber test` step, capability refusals, file oracles and
  completed-run exit zero.
- Acceptance: the corpus matrix for a fixed subset on `clif-jit` and one
  recipe lane (for example `c`) is row-for-row identical; the renderer script
  reads the new rows.

### Phase 5 — `faber test` on the runner

- Route package/file source discovery through the shared discovery and
  selection stages, with the JIT executor.
- Add `kind = "unit"` case support. No bulk manifest is created: the 108
  existing test sections remain source-declared, and a suite that wants a
  unit case adds one `case.toml`.
- Keep the text and JSON report shapes, including `census`, `list`,
  `--allow-no-tests`, and the fail/block/skip policy.
- Acceptance: `faber test` on a package with inline tests and on a test-only
  file produces the same case paths, statuses and exit code; a manifest unit
  case pins `forbid_only`/include/exclude as specified.

### Phase 6 — Remove the old readers

- Delete `perf.toml` loading, the v1 `corpus.toml`/`case.toml` versions and the
  duplicate discovery/selection code.
- Update `performance/README.md`, the `faber` and `faberlang` skills, and the
  corpus authoring notes to describe the one format and kind sections.
- Acceptance: `./scripta/test --check` passes; no tree references the retired
  keys or files.

## Verification

The targeted proof for each phase:

- Unit tests for the manifest loader (kind gating, unknown keys, v1 rejection at
  the end), selector semantics, status mapping, and the row serializer.
- Parity fixtures that capture the current corpus row stream, perf JSONL and
  test JSON report, then compare normalized output after each migration step.
- Corpus: `faber corpus corpus/reference --target clif-jit --filter <term>`
  and one recipe lane; compare rows and summary.
- Perf: one scenario at `--size smoke` and one multi-variant scenario; compare
  checks and sample counts; do not treat ratio drift as a gate.
- Test: one package with inline tests, one test-only file, one manifest unit
  case; compare case paths, statuses and exit codes.
- Static gates and formatting as usual: `./scripta/test --check` and the
  changed-crate tests, never the whole workspace or the MIR interpreter.

## Sign-off checklist

The operator is asked to approve or amend:

1. `case.toml` remains the single case-manifest name, `corpus.toml` remains the
   suite container, `perf.toml` retires.
2. Kinds are `unit`, `program`, `performance`; behavior and reference are the
   `program` kind in different suites, not separate kinds.
3. `version = 2` for both manifests, with v1 readers for one migration cycle.
4. The performance sections stay top-level (`[baseline]`, `[[variant]]`,
   `[input]`, `[sizes.*]`, `[check]`, `[timing]`) and are legal only for
   `kind = "performance"`; `cases_dir` is dropped for performance cases.
5. `[unit]` pins source selection/policy only; unit expectations remain the
   in-source assertions, and `faber test` keeps source discovery when no
   manifest exists.
6. A `program` case keeps its `+++ faber test` step under
   `[program].tests = "auto" | "require" | "none"`.
7. The canonical row schema is `schema = 2` with the common envelope above;
   corpus, perf and test each keep a compatibility view for the migration
   window, `faber test --json` emits the JSON report, and the
   automation ingestion contract moves to the canonical row at the end.
8. Each command's exit policy is preserved exactly (completed corpus run zero;
   test nonzero on a bad case; perf nonzero on a bad check).
9. Remote execution stays out of scope; the executor seam is left for a future
   operator-approved feature.
10. Migration order is perf, corpus, test, then removal, as above.
