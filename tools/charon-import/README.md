# `charon-import`

Standalone, offline pure-Faber entry point for inspecting and validating caller-supplied structured LLBC JSON inputs before translation.

## Posture

- **Pure Faber:** Runs directly with `fsh` or `faber run`; no Cargo dependency, no Charon build dependency, and no new `faber` production CLI target.
- **Extraction stays separate:** Accepts a caller-supplied LLBC JSON file path rather than invoking `cargo` or `charon`.
- **Command wiring and diagnostic envelope only:** Translation (`translate` / `import`) is intentionally unimplemented and fails explicitly with a structured diagnostic without mutating `--dest`.

## Layout

- `faber.toml` — standalone package manifest (`name = "charon-import"`, `edition = "balbus"`, `locale = "en"`)
- `src/main.fab` — executable entry point (`#!/usr/bin/env fsh`), intake checks, and exit handling
- `src/cli.fab` — argument parser, validation, and colocated unit tests
- `src/diagnostic.fab` — diagnostic/inspection JSON envelope builders (via `norma:json`) and colocated unit tests
- `tests/smoke.fab` — offline end-to-end smoke suite run in a temporary directory with `cargo` and `charon` absent from `PATH`

## Invocation

Direct via `fsh` (recommended for clean stdout/stderr JSON envelopes):

```sh
fsh tools/charon-import/src/main.fab inspect \
  --input path/to/input.llbc.json \
  --root my_crate::entry \
  --dest path/to/fresh-output-dir \
  [--record path/to/provenance.json]
```

Via `faber run`:

```sh
faber run tools/charon-import -- inspect \
  --input path/to/input.llbc.json \
  --root my_crate::entry \
  --dest path/to/fresh-output-dir
```

Subcommands:

- `inspect` — validates flags, verifies `--input` exists/is readable/parses as JSON, verifies at least one non-empty `--root` (repeatable), verifies `--dest` does not already exist, and writes a deterministic JSON summary to stdout without creating `--dest`.
- `translate` / `import` — runs the same intake/CLI checks, then fails explicitly with `stage: "translate"`, `reason: "not_implemented"`, `item: <first root>` on stderr without creating `--dest`.
- `help` / `--help` / `-h` — prints usage to stdout and exits `0`.

Both `--flag value` and `--flag=value` forms are accepted.

## Output Streams & Diagnostic Envelope

- **Success (`inspect`):** compact sorted-key JSON object on **stdout**:
  ```json
  {"command":"inspect","dest":"out","input":"input.llbc.json","input_kind":"object","ok":true,"record":null,"roots":["my_crate::entry"],"stage":"intake","translation":"not_implemented"}
  ```
- **Failure (all errors and unimplemented translation):** compact sorted-key JSON diagnostic on **stderr**:
  ```json
  {"item":"my_crate::entry","message":"LLBC translation is not implemented in this standalone entry point","reason":"not_implemented","source":null,"stage":"translate"}
  ```

Diagnostic fields:

| Field | Type | Notes |
| --- | --- | --- |
| `stage` | `string` | `"cli"`, `"intake"`, or `"translate"` |
| `reason` | `string` | `"invalid_arguments"`, `"empty_selection"`, `"destination_exists"`, `"missing_input"`, `"invalid_input"`, `"unreadable_input"`, `"invalid_json"`, or `"not_implemented"` |
| `item` | `string \| null` | Selected root item (or offending token) when applicable |
| `source` | `{"file": string, "line": int, "column": int} \| null` | Optional source location (populated for `invalid_json`) |
| `message` | `string` | Human-readable explanation |

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | `inspect` succeeded (or `--help`) |
| `2` | Unimplemented translation (`translate` / `import`) |
| `64` | Invalid arguments, empty `--root` selection, or existing `--dest` |
| `65` | Malformed JSON in `--input` |
| `66` | Missing, directory, or unreadable `--input` |

## Testing

```sh
# Unit tests (CLI parsing and diagnostic JSON envelope)
faber test tools/charon-import

# Offline smoke suite (restricted PATH with cargo and charon absent)
fsh tools/charon-import/tests/smoke.fab
```
