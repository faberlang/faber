# `charon-import`

Standalone, offline pure-Faber entry point for inspecting, validating, and emitting verified Faber library packages from caller-supplied structured LLBC JSON inputs.

## Documentation & Measured Matrix

- **[`WORKFLOW.md`](WORKFLOW.md)** — End-to-end library-author guide with copyable commands for all five stages (extraction, offline import, `faber check --lower`, native CLIF execution, and revision comparison), toolchain requirements by stage, 4-way local adapter ownership, and the one-time `#23` migration handoff.
- **[`SUPPORTED_SUBSET.md`](SUPPORTED_SUBSET.md)** — Published measured support matrix across all six verified suites (`calendar`, `lexer`, `alignment`, `controls`, `hamming`, `closures`), temp elision (`#466`), two-revision comparison (`#469`), scale/resource findings (`#465`), unsupported refusal reasons, target assumptions, trap semantics, remaining blockers, and API-slice vs whole-crate coverage.
- **[`matrix.json`](matrix.json)** — Canonical sorted-key machine-readable matrix cross-checked against live `stage_report.fab` receipts by `fsh tools/charon-diff/tests/workflow_replay_test.fab`.

## Posture

- **Pure Faber:** Runs directly with `fsh` or `faber run`; no Cargo dependency, no Charon build dependency, and no new `faber` production CLI target.
- **Extraction stays separate:** Accepts a caller-supplied LLBC JSON file path rather than invoking `cargo` or `charon`.
- **Pinned contract only:** Targets Charon `0.1.343` structured LLBC extracted with the canonical `charon-clean` profile (see [`WORKFLOW.md`](WORKFLOW.md) and [`../charon-extract/README.md`](../charon-extract/README.md)), which drops `--preset aeneas` block duplication and foreign `--opaque` flags on matched enum crates. Unstructured ULLBC is rejected explicitly, and the importer never falls back to parsing embedded Rust. For legacy replay fixtures, `src/validate.fab` still enforces `--no-dedup-serialized-ast` (`Untagged` AST encoding) and companion provenance records with `schema_version = "1"` until deduplicated-AST ingestion lands.
- **Bounded before parsing:** Enforces `--max-bytes` via `fs.byte_length` before reading file contents into memory, and enforces `--max-depth` via a single-pass iterative byte scanner before recursive JSON parsing.
- **Stage, verify, then promote:** `translate` / `import` run CLI, intake, validation, indexing, reachability, admission, and monomorphic direct-call lowering, stage the generated library package plus `import-report.json` in a fresh temporary directory, verify the staged package with live `faber check --lower`, and only then promote it to `--dest`. Failures never overwrite an existing package or expose incomplete output.

## Key Entry Points

- `src/main.fab` — executable CLI (`inspect`, `translate` / `import`, `help`) for bounded intake, validation, indexing, reachability, and scalar direct-call emission.
- `src/calendar_import.fab` — executable CLI for the `time-core` calendar slice (`days_in_year`, `is_leap_year`).
- `src/hamming_import.fab`, `src/lexer_import.fab`, `src/alignment_import.fab`, `src/lower_closure.fab`, `src/elide_temps.fab`, `src/inventory.fab`, `src/revision_diff.fab` — specialized pure-Faber library modules (no `main { }`) exercised by the verification suites listed in [`WORKFLOW.md`](WORKFLOW.md).

## Quick Start

```sh
# Inspect a pinned fixture offline (does not create --dest)
fsh tools/charon-import/src/main.fab inspect \
  --input fixtures/charon/scalar/scalar.llbc.json \
  --root charon_scalar_fixture::add_pair \
  --root charon_scalar_fixture::clamp_u8 \
  --dest /tmp/unused-inspect-dest \
  --record fixtures/charon/scalar/scalar.provenance.json

# Replay the complete offline workflow and cross-check matrix.json + SUPPORTED_SUBSET.md
fsh tools/charon-diff/tests/workflow_replay_test.fab
```

## Flags & Subcommands (`src/main.fab`)

- `--input <path>` (required) — path to structured LLBC JSON file.
- `--root <item>` (required, repeatable) — non-empty item selector. When `--record` is supplied, every requested `--root` must appear in `selection.start_from`.
- `--dest <path>` (required) — destination directory path (must not already exist; never created on failure or during `inspect`).
- `--record <path>` (optional) — companion `schema_version = "1"` provenance JSON record.
- `--package-name <name>` (optional) — lowercase ASCII `[a-z][a-z0-9-]*` library package and provider name for `translate` / `import`.
- `--max-bytes <N>` (optional, default `67108864` / 64 MiB) — positive integer byte limit checked before reading into memory.
- `--max-depth <N>` (optional, default `256`) — positive integer JSON nesting depth limit checked iteratively before `norma:json.parse`.

Both `--flag value` and `--flag=value` forms are accepted.

## Generated Library Layout

```text
<dest>/
  faber.toml            # [package], [library] provider, [paths], [build] kind = "lib", [locale]
  src/
    generated.fab       # isolated lowered module (helpers private, requested roots @ public)
    adapters/           # user-owned adapters (never overwritten on re-import)
  notices/              # verbatim upstream NOTICE files (when emitted via inventory.fab)
  charon-inventory.json # 4-way ownership inventory (generated / notice / adapter / user)
  import-report.json    # deterministic sorted-key provenance and dependency report
```

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | `inspect`, `translate` / `import` verified success, or `--help` |
| `2` | Reserved legacy `not_implemented` code |
| `64` | Invalid arguments, empty `--root` selection, invalid `--package-name`, or existing `--dest` |
| `65` | Oversized file, excessive JSON nesting, malformed/truncated JSON, validation/admission/lowering refusal, or unresolved dependency blocker |
| `66` | Missing, directory, or unreadable `--input` or `--record` |
| `70` | Staged verification failed (`faber check --lower` non-zero exit or unavailable) |
| `74` | Staging or destination promotion I/O failure |

## Testing

```sh
faber test tools/charon-import
fsh tools/charon-import/tests/smoke.fab
fsh tools/charon-import/tests/validate_test.fab
fsh tools/charon-import/tests/index_test.fab
fsh tools/charon-import/tests/reach_test.fab
fsh tools/charon-import/tests/package_emit_test.fab
fsh tools/charon-import/tests/elide_temps_test.fab
fsh tools/charon-import/tests/lower_closure_test.fab
fsh tools/charon-import/tests/revision_diff_test.fab
fsh tools/charon-diff/tests/workflow_replay_test.fab
```
