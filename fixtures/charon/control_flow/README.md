# Charon Control-Flow Fixture (Issue #662)

Pinned Charon `0.1.343` (`--mono`) structured LLBC JSON fixtures exercising:

- Nested labeled loops with `Break(0)`, `Continue(0)`, `Break(1)`, `Continue(1)`, and 3-deep `Break(2)`.
- Dense integer and `char` `SwitchInt` dispatch with negative values, grouped arms, range checks in fallback blocks, and explicit fallbacks (`i32`, `u32`, `u8`, `char`).
- Monomorphized `Try::branch` / `ControlFlow` / `FromResidual::from_residual` `?` propagation chains on concrete `Result<i64, ErrCode>` and `Option<i64>`.
- Negative control: cross-type `From<ErrCode> for OuterErr` residual conversion (`res_convert_unsupported`).

## Artifacts

| File | Description |
| --- | --- |
| `Cargo.toml` | Zero-dependency offline Rust fixture crate (`charon_control_flow_fixture`) |
| `Cargo.lock` | Pinned Cargo lockfile |
| `src/lib.rs` | Minimal Rust source covering nested labeled loops, `SwitchInt`, and `?` chains |
| `control_flow.llbc.json` | Normalized, source-stripped, path-redacted, key-sorted compact LLBC JSON for loops and `SwitchInt` (`160,241` bytes, `< 256 KiB`) |
| `try_chain.llbc.json` | Normalized, source-stripped, path-redacted, key-sorted compact LLBC JSON for `Result`/`Option` `?` chains and cross-type residual refusal (`205,391` bytes, `< 256 KiB`) |
| `provenance.json` | Schema v1 provenance record covering both LLBC artifacts and SHA-256 digests |

## Extraction Settings

- **Charon:** `0.1.343`
- **Flags:** `charon cargo --sysroot default --no-doc-comments --no-dedup-serialized-ast --mir elaborated --erase-body-lifetimes --remove-unused-clauses --mono --hide-allocator --hide-marker-traits --opaque alloc::_ --opaque std::_ --opaque core::_ --format json --start-from <roots>`
- **RUSTFLAGS:** `-C overflow-checks=yes`
- **Target:** `aarch64-apple-darwin` (64-bit pointer width)

## Hygiene

- Both LLBC files strip `translated.files[].contents`, `item_meta.source_text`, `comments`, `comments_before`, and `DocComment` attributes, and redact all local filesystem prefixes (`<crate-root>`, `<sysroot>`, `<temp-dir>`, `<home>`).
- Zero private home-directory paths appear in any tracked file.
- Every tracked file is strictly under `256 KiB`.
- `control_flow.llbc.json` and `try_chain.llbc.json` retain all function bodies, spans, and `short_names` verbatim (zero collapsed bodies).
