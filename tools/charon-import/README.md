# `charon-import`

Standalone, offline pure-Faber entry point for inspecting and validating caller-supplied structured LLBC JSON inputs before translation.

## Posture

- **Pure Faber:** Runs directly with `fsh` or `faber run`; no Cargo dependency, no Charon build dependency, and no new `faber` production CLI target.
- **Extraction stays separate:** Accepts a caller-supplied LLBC JSON file path rather than invoking `cargo` or `charon`.
- **Pinned contract only:** Accepts only Charon `0.1.343` structured LLBC extracted with `--no-dedup-serialized-ast` (`Untagged` AST encoding) and companion provenance records with `schema_version = "1"`. Unstructured ULLBC and deduplicated AST encodings are rejected explicitly. Never falls back to parsing embedded Rust.
- **Bounded before parsing:** Enforces `--max-bytes` via `fs.byte_length` before reading file contents into memory, and enforces `--max-depth` via a single-pass iterative byte scanner before recursive JSON parsing.
- **Translation intentionally unimplemented:** `translate` / `import` run all CLI, intake, and validation checks, then fail explicitly with a structured diagnostic without mutating `--dest`.

## Layout

- `faber.toml` — standalone package manifest (`name = "charon-import"`, `edition = "balbus"`, `locale = "en"`)
- `src/main.fab` — executable entry point (`#!/usr/bin/env fsh`), validation wiring, and exit handling
- `src/cli.fab` — argument parser (including `--max-bytes` and `--max-depth`), validation, and colocated unit tests
- `src/validate.fab` — file-size guard, iterative JSON depth/truncation pre-scanner, Charon/schema version checks, dedup/ULLBC rejection, target/pointer-width/overflow/SHA-256/root cross-validation, and colocated unit tests
- `src/diagnostic.fab` — diagnostic/inspection JSON envelope builders (via `norma:json`) and colocated unit tests
- `tests/smoke.fab` — offline end-to-end smoke suite using the pinned `fixtures/charon/scalar/` input with `cargo` and `charon` absent from `PATH`
- `tests/validate_test.fab` — offline validation suite exercising all Issue #439 acceptance and rejection cases with `cargo` and `charon` absent from `PATH`

## Invocation

Direct via `fsh` (recommended for clean stdout/stderr JSON envelopes):

```sh
fsh tools/charon-import/src/main.fab inspect \
  --input fixtures/charon/scalar/scalar.llbc.json \
  --root charon_scalar_fixture::add_pair \
  --root charon_scalar_fixture::clamp_u8 \
  --dest path/to/fresh-output-dir \
  --record fixtures/charon/scalar/scalar.provenance.json \
  [--max-bytes 67108864] \
  [--max-depth 256]
```

Via `faber run`:

```sh
faber run tools/charon-import -- inspect \
  --input fixtures/charon/scalar/scalar.llbc.json \
  --root charon_scalar_fixture::add_pair \
  --dest path/to/fresh-output-dir \
  --record fixtures/charon/scalar/scalar.provenance.json
```

Flags:

- `--input <path>` (required) — path to structured LLBC JSON file.
- `--root <item>` (required, repeatable) — non-empty item selector. When `--record` is supplied, every requested `--root` must appear in `selection.start_from`.
- `--dest <path>` (required) — destination directory path (must not already exist; never created on failure or during `inspect`).
- `--record <path>` (optional) — companion `schema_version = "1"` provenance JSON record; enables SHA-256 digest, target, pointer-width, overflow-mode, runtime-checks, representation, dedup-flag, and root-selection verification.
- `--max-bytes <N>` (optional, default `67108864` / 64 MiB) — positive integer byte limit checked before reading `--input` or `--record` into memory.
- `--max-depth <N>` (optional, default `256`) — positive integer JSON nesting depth limit checked iteratively before calling `norma:json.parse`.

Subcommands:

- `inspect` — validates flags, bounded file access, JSON nesting/syntax, pinned Charon/schema versions, structured non-dedup encoding, target/pointer-width/overflow facts, and (when `--record` is provided) SHA-256 digest and root selection; writes a deterministic JSON summary to stdout without creating `--dest`.
- `translate` / `import` — runs the same CLI, intake, and validation checks, then fails explicitly with `stage: "translate"`, `reason: "not_implemented"`, `item: <first root>` on stderr without creating `--dest`.
- `help` / `--help` / `-h` — prints usage to stdout and exits `0`.

Both `--flag value` and `--flag=value` forms are accepted.

## Output Streams & Diagnostic Envelope

- **Success (`inspect`):** compact sorted-key JSON object on **stdout**:
  ```json
  {"byte_length":67375,"charon_version":"0.1.343","command":"inspect","dest":"out","digest_verified":true,"fun_decl_count":7,"input":"scalar.llbc.json","input_kind":"object","max_depth_seen":42,"ok":true,"overflow_checks":true,"pointer_width":64,"record":"scalar.provenance.json","roots":["charon_scalar_fixture::add_pair"],"schema_version":"1","sha256":"ffc24dcd1f8cce973a2758a7277f59058fe41e1b0f3c2089387d28465ccf144d","stage":"validate","target":"aarch64-apple-darwin","translation":"not_implemented","type_decl_count":3}
  ```
- **Failure (all errors and unimplemented translation):** compact sorted-key JSON diagnostic on **stderr**:
  ```json
  {"item":"charon_scalar_fixture::does_not_exist","message":"requested root `charon_scalar_fixture::does_not_exist` is not present in provenance `selection.start_from`","reason":"root_selection_mismatch","source":null,"stage":"validate"}
  ```

Diagnostic fields:

| Field | Type | Notes |
| --- | --- | --- |
| `stage` | `string` | `"cli"`, `"intake"`, `"validate"`, or `"translate"` |
| `reason` | `string` | CLI: `"invalid_arguments"`, `"empty_selection"`, `"destination_exists"`; Intake: `"missing_input"`, `"invalid_input"`, `"unreadable_input"`, `"file_too_large"`, `"nesting_depth_exceeded"`, `"invalid_json"`; Validate: `"unsupported_charon_version"`, `"unsupported_schema_version"`, `"unsupported_representation"`, `"unstructured_llbc_unsupported"`, `"unsupported_dedup_encoding"`, `"llbc_has_errors"`, `"invalid_llbc_structure"`, `"invalid_provenance_record"`, `"missing_target_info"`, `"digest_mismatch"`, `"target_mismatch"`, `"pointer_width_mismatch"`, `"overflow_mode_mismatch"`, `"runtime_checks_mismatch"`, `"root_selection_mismatch"`; Translate: `"not_implemented"` |
| `item` | `string \| null` | Selected root item (or offending token) when applicable |
| `source` | `{"file": string, "line": int, "column": int} \| null` | Optional source location (populated for `invalid_json` and `nesting_depth_exceeded`) |
| `message` | `string` | Human-readable explanation |

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | `inspect` succeeded (or `--help`) |
| `2` | Unimplemented translation (`translate` / `import`) |
| `64` | Invalid arguments, empty `--root` selection, or existing `--dest` |
| `65` | Oversized file, excessive JSON nesting, malformed/truncated JSON, or validation mismatch |
| `66` | Missing, directory, or unreadable `--input` or `--record` |

## Testing

```sh
# Unit tests (CLI parsing, JSON envelope, depth pre-scanner, version matching)
faber test tools/charon-import

# Offline smoke suite (pinned scalar fixture, restricted PATH with cargo and charon absent)
fsh tools/charon-import/tests/smoke.fab

# Offline validation suite (18 cases covering all Issue #439 checks)
fsh tools/charon-import/tests/validate_test.fab
```
