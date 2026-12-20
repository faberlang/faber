# Test-Emission Reference Fixtures & Oracle Suite

Reference Faber packages for **#824** (part of **#817**: native test emission
`--with-tests`). Each package isolates a distinct semantic area so focus,
refusal, and intentional-failure cases never mask one another.

`faber test --json` is the authoritative oracle for unit/suite/case identities,
counts, statuses, skip/refusal reasons, and exit codes. Use
`faber test --nocapture -j 1` to observe deterministic stdout hook and repeat
traces. Machine-readable expectations live in [manifest.toml](manifest.toml).

## Packages

| Package | Kind | `faber check` | Default `faber test --json` | Coverage |
| --- | --- | --- | --- | --- |
| `core-discovery/` | `lib` | exit `0` | exit `0` (`5 passed, 0 failed, 0 skipped`) | Co-located `+++ faber test` accessing `@ public` + `@ private` class members (`vault.fab`), zero-export paired owner (`no_exports.fab`), standalone `*.proba` (`public_api.proba`), standalone test-only `.fab` (`standalone_only.fab`), ordinary `+++ faber` module with inline `test` (`inline_module.fab`) |
| `binary-only/` | `bin` | exit `0` | exit `0` (`2 passed, 0 failed, 0 skipped`) | Binary-only package (`main { ... }`, zero library exports) with both co-located `+++ faber test` (`main.fab`) and standalone `*.proba` (`cli_smoke.proba`) |
| `hooks-trace/` | `lib` | exit `0` | exit `1` (`4 passed, 1 failed, 0 skipped`) | Nested `describe` hooks (`setup`, `setup all`, `teardown`, `teardown all`), inherited async hook promoting sync body (`HirFunction.is_async == true`, `HirTestMetadata.is_async == false`), failing case skipping teardown while siblings continue |
| `isolation-repeat/` | `lib` | exit `0` | exit `1` (`3 passed, 2 failed, 0 skipped`) | Failure inside called helper + passing sibling, `repeat 3` fresh mutable state + stop-on-first-failure, strict `expect_failure` (`xfail`) |
| `modifiers/` | `lib` | exit `0` | exit `0` (`2 passed, 0 failed, 4 skipped`) | `skip` and `todo` with reasons, `tag "smoke"`, `only_in` for runtime OS (`linux`/`macos`) and explicit `--only-in ci` alias |
| `focus-only/` | `lib` | exit `0` | exit `0` (`1 passed, 0 failed, 0 skipped`) | Package-wide `only` focus spanning `alpha.fab` and `beta.fab` (unfocused cases omitted across files) |
| `refusal-flaky/` | `lib` | exit `0` | exit `1` (`0 passed, 1 failed, 0 skipped`) | Negative fixture: `flaky 2` refused by name |
| `refusal-bench/` | `lib` | exit `0` | exit `1` (`0 passed, 1 failed, 0 skipped`) | Negative fixture: `bench` refused by name |
| `intentional-failure/` | `lib` | exit `0` | exit `1` (`0 passed, 2 failed, 0 skipped`) | Unexpected pass on `expect_failure` (`xpass-fail`) + ordinary failing assertion (`fail`) |

## Oracle Classifications

- **`pass`** — executes cleanly and reports `status = "passed"`.
- **`skip`** — not executed (`skip`, `todo`, or unmatched `only_in`); reports `status = "skipped"` with reason.
- **`xfail`** — `expect_failure` body failed as expected; normalized to `status = "passed"`.
- **`xpass-fail`** — `expect_failure` body completed cleanly; reports `status = "failed"` with `"faber: erratur expected the test body to fail, but it completed cleanly"`.
- **`fail`** — assertion failure; reports `status = "failed"` with `"assertion failed"`.
- **`refuse`** — unsupported modifier rejected by name before execution (`fragilis` / `metior`); reports `status = "failed"`.
- **`omitted`** — excluded by package-wide `only` focus and absent from the default report.

## Verification Commands

```sh
for pkg in core-discovery binary-only hooks-trace isolation-repeat modifiers focus-only refusal-flaky refusal-bench intentional-failure; do
  faber check "fixtures/test-emission/$pkg"
  faber test --json "fixtures/test-emission/$pkg"
done

# Modifier flag variations
faber test --json --only-in ci fixtures/test-emission/modifiers
faber test --json --tag smoke fixtures/test-emission/modifiers

# Focus prohibition check (pass -j 1 for full 3-case reporting; see notes below)
faber test --json --forbid-only -j 1 fixtures/test-emission/focus-only

# Deterministic stdout traces
faber test --nocapture -j 1 fixtures/test-emission/hooks-trace
faber test --nocapture -j 1 fixtures/test-emission/isolation-repeat
```

## Notes for Parity Harness (#830)

- **Hook execution order (`hooks-trace/`):** Only `setup all` / `teardown all` propagate into nested `describe` suites, and teardown hooks are appended in inherited declaration order rather than reversed (`outer:setup_all`, `inner:setup_all`, `inner:setup_each`, `inner:case`, `outer:teardown_all`, `inner:teardown_each`, `inner:teardown_all`). Teardown is trailing code (not `finally`), so an assertion failure in a case body skips teardown.
- **Repeat stdout (`isolation-repeat/`):** Passing repeated cases execute all `N` isolated attempts and retain only the last attempt's stdout (`repeat:fresh`). Failing repeated cases stop on the first non-pass (`repeat:stop_on_fail` printed once).
- **Standalone `.proba` privacy boundary:** `core-discovery/src/public_api.proba` stays passing by importing only `@ public` items from `./vault`. Reading `v.secret` from a standalone `.proba` file fails `faber test` analysis with `E1649` (`MemberPrivateRead`).
- **`--forbid-only` on `focus-only/`:** With `--forbid-only -j 1`, all three cases report and fail (`focused case in alpha` fails with `"faber: solum is forbidden here — a focused case would hide every other case"`, and both unfocused cases in `alpha.fab` and `beta.fab` execute and fail). With `--forbid-only` and `-j > 1` (multi-core default), `alpha.fab::test`'s unfocused sibling is currently omitted because `run_proba_cases` receives the whole unit slice and computes `has_focused = has_solum_cases(cases)` without checking `!forbid_solum()`.
- **Cross-OS `modifiers/` counts:** Default counts stay `2 passed; 4 skipped` on both macOS and Linux (with `only in macos os` and `only in linux os` swapping roles). Adding `--only-in ci` yields `3 passed; 3 skipped`.
- **Stdout is outside `--json`:** `faber test --json` reports structured statuses, reasons, counts, and census gaps without captured stdout lines; parity checks for hook/repeat traces should inspect `--nocapture -j 1` (or equivalent runner stdout capture).
