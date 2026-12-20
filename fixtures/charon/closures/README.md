# Charon Closure Fixtures (Issue #467)

Pinned Charon `0.1.343` (`--mono`) structured LLBC JSON fixtures for exercising
statically resolved noncapturing closures with receiver elision and fail-closed
refusal of escaping mutable captures.

## Artifacts

| File | Description |
| --- | --- |
| `Cargo.toml` | Zero-dependency offline Rust fixture crate (`charon_closures_fixture`) |
| `Cargo.lock` | Pinned Cargo lockfile |
| `src/lib.rs` | Minimal Rust source with `apply_twice`, `double_plus_one_twice`, and `escaping_mutable_capture` |
| `noncapturing.llbc.json` | Normalized, source-stripped, path-redacted, key-sorted compact LLBC JSON for `double_plus_one_twice` (`104,875` bytes) |
| `escaping_capture.llbc.json` | Normalized, source-stripped, path-redacted, key-sorted compact LLBC JSON for `escaping_mutable_capture` (`78,054` bytes) |
| `provenance.json` | Schema v1 provenance record for `noncapturing.llbc.json` plus recorded metadata and digests for `escaping_capture.llbc.json` |

## Fixture Roots

- **Positive (`noncapturing.llbc.json`):** `charon_closures_fixture::double_plus_one_twice`
  - Passes noncapturing closure `|v| v * 2 + 1` to generic helper `apply_twice<F: Fn(i32) -> i32>`.
  - Under `--mono`, Charon emits:
    - Zero-sized closure struct `struct {closure} {}` (0 fields, empty environment)
    - Monomorphic `call(&{closure}, (i32,)) -> i32`
    - Specialized `apply_twice::<{closure}>(i32, {closure}) -> i32`
  - Note: because `-C overflow-checks=yes` is enabled, `v * 2 + 1` lowers to `mul_with_overflow::<i32>` and `add_with_overflow::<i32>` paired with `Assert(Overflow)`.
- **Negative (`escaping_capture.llbc.json`):** `charon_closures_fixture::escaping_mutable_capture`
  - Returns an escaping `impl FnMut(i32) -> i32 + 'a` closure capturing `&'a mut i32`.
  - Under `--mono`, Charon emits:
    - Capturing closure struct `struct {closure}<'a, '_1> { _0: &'_1 mut i32 }` (non-empty mutable reference environment)
    - Escaping return type `{closure}<'_, 'a>`
    - Mutable receiver method `call_mut(&mut {closure}, (i32,)) -> i32`

## Pinned Extraction Settings

- **Charon:** `0.1.343 (a6031c2cc17e5e9612bcaa7257c715e2d3d49a61)` (`nightly-2026.12.19`)
- **Rust toolchain:** `nightly-2026-11-25`
- **Flags:** `charon cargo --sysroot default --no-dedup-serialized-ast --no-doc-comments --mir elaborated --mono --format json --start-from <root> -- --locked --offline`
- **RUSTFLAGS:** `-C overflow-checks=yes`
- **Target:** `aarch64-apple-darwin` (64-bit pointer width)

## Hygiene

- Both LLBC files strip `translated.files[].contents`, `item_meta.source_text`,
  `comments`, `comments_before`, and `DocComment` attributes, and redact all
  local filesystem prefixes.
- Zero private home-directory paths appear in any tracked file.
- Every tracked file is strictly under `256 KiB`.
