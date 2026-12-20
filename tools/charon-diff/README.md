# charon-diff

Standalone pure-Faber differential test runner for comparing a Rust reference
driver against a Faber candidate driver compiled with `faber build --target clif`.

The runner compiles each driver once into a temporary build directory, feeds the
same case inputs (CLI arguments and optional stdin) to both executables, and
emits a deterministic JSON report with separate raw records for each side.
Drivers stay separate from the subject functions they invoke.

## Invocation

```sh
fsh tools/charon-diff/src/main.fab \
  --cases tools/charon-diff/controls/scalar/cases.json \
  --rust-driver tools/charon-diff/controls/scalar/rust \
  --faber-driver tools/charon-diff/controls/scalar/faber \
  --report report.json \
  --timeout-ms 5000
```

Options:

- `--cases <json>`: path to the case manifest JSON file (required).
- `--rust-driver <path>`: `.rs` file or directory containing `driver.rs` / `main.rs` (required).
- `--faber-driver <path>`: `.fab` file or package directory containing `faber.toml` (required).
- `--report <json>`: output path for the JSON report (optional; writes JSON to stdout when omitted).
- `--timeout-ms <ms>`: default per-case timeout in milliseconds (optional; defaults to manifest `timeout_ms` or `5000`).
- `--work-dir <dir>`: directory for compiled executables (optional; defaults to a temporary directory).
- `--keep-artifacts`: retain the temporary build directory after running.

Exit status:

- `0`: both drivers compiled and every case passed.
- `1`: at least one compile failure, case failure, or manifest/report error.
- `64`: CLI usage error.

## Case Manifest Format

A manifest is either a JSON array of cases or an object containing `"cases"` and
an optional default `"timeout_ms"`:

```json
{
  "timeout_ms": 5000,
  "cases": [
    {
      "case_id": "add_positive",
      "args": ["add", "2", "3"],
      "stdin": "",
      "expected": { "kind": "ok", "value": "5" }
    },
    {
      "case_id": "div_by_zero",
      "args": ["div", "10", "0"],
      "stdin": "",
      "expected": { "kind": "error", "failure_class": "execution_failure" }
    }
  ]
}
```

Expected-error cases match on failure class and exit status rather than relying
on error-message wording alone.

## Report Format

Reports use canonical sorted-key JSON via `norma:json` (`stringify_pretty`):

- `schema_version`: `1`
- `cases_path`, `rust_driver`, `faber_driver`, `timeout_ms`, `passed`
- `summary`: `{ total, passed, failed, counts: { pass, compiler_refusal, execution_failure, timeout, wrong_output, missing_output, unexpected_success } }`
- `compile`: `{ rust: SideResult, faber: SideResult }`
- `cases`: array of `{ case_id, expected, rust: SideResult, faber: SideResult, verdict, diff }`

Each `SideResult` records `status`, raw `stdout`, raw `stderr`, `timed_out`,
`elapsed_ms`, and `classification`.

## Classifications / Verdicts

- `pass`: both sides satisfy the case expectation (and match each other on `ok` cases).
- `compiler_refusal`: `rustc` or `faber build --target clif` failed to produce an executable.
- `execution_failure`: process exited non-zero when success was expected (or unmatched failure class).
- `timeout`: process exceeded `timeout_ms` and was terminated.
- `wrong_output`: process exited `0` with non-empty output that disagrees with the expected value or peer output.
- `missing_output`: process exited `0` with empty output when a non-empty expected value was required.
- `unexpected_success`: process exited `0` when an error was expected.

## Control Suite

`tools/charon-diff/controls/scalar/` contains a tiny scalar example with
separate subject files (`rust/subject.rs`, `faber/src/subject.fab`) and CLI
drivers (`rust/driver.rs`, `faber/src/main.fab`).

Run all six automated controls (passing, wrong-result, missing-output,
unexpected-success, compiler-refusal, and timeout):

```sh
fsh tools/charon-diff/tests/verify_controls.fab
```
