# `faber-emit-rust`

In-process Rust HIR emitter and builder library for the [Faber](https://github.com/faberlang/faber) compiler (`faber emit --target rust`, `faber build --target rust`), linked into both `faber-full` and `faber-thin` (`crates/faber-bundle`).

- **IR tier:** `+++ sexp hir` (decoded via `radix-hir-fhir::loaded::load_sexp`)
- **Dependencies:** Strictly bottom-tier HIR contract crates from public [`faberlang/faber`](https://github.com/faberlang/faber) + `serde`/`serde_json`/`tempfile` — zero parser, zero semantic analyzer, zero MIR/KIR, zero device runtime, zero private `radix` crates.
- **Library surface (`faber_emit_rust`):** single-module `emit_rust_document` / `build_rust_document`, multi-module package `emit_rust_package_dir` / `build_rust_package_dir` / `emit_emitter_package`, the low-level `RustCodegen` / `ModuleGenerationRequest` API, and `pub static PLUGIN: in_process::Emitter` (plus `STAGE1_EXTERNAL_NORMA_PLUGIN` for Stage-1 builds) speaking protocol v1 with `supports_package: true`, `supports_build: true`, `distinct_build_verb: true`, and `library_output_extension: "rlib"`.

This crate is library-only (no standalone `faber-emit-rust` binary).

## Module Layout

| Path | Responsibility |
| --- | --- |
| `src/in_process.rs` | In-process `faber_emitter_api` adapter exported as `faber_emit_rust::PLUGIN` |
| `src/protocol.rs` | Capabilities descriptor (`target = "rust"`, `supports_package = true`, `supports_build = true`, `distinct_build_verb = true`, `library_output_extension = "rlib"`, `input_tiers = ["hir"]`), structured JSON refusals, and standard exit codes |
| `src/document.rs` | `+++ sexp hir` section extraction, `radix-hir-fhir` decoding, and end-to-end single-document emission |
| `src/package.rs` | Multi-module crate assembly over `radix_hir_fhir::emitter_package::EmitterPackage` (`package.json` v1 transport directory: sibling linking, transitive types, carried providers, package-wide borrow plans, `@ ad` static routes, crate joining) |
| `src/build.rs` | Standalone `rustc` compilation for runtime-free crates, Cargo crate generation + `faber` runtime resolution (`FABER_RUNTIME_PATH`, `~/.faber`, `~/.cache/faber/faber-runtime-*`) for runtime-backed binaries and `.rlib` libraries |
| `src/loaded_adapter.rs` | `LoadedUnit` → `RustCodegen` / `ModuleGenerationRequest` adapter (resolver snapshot bridge, semantic side tables, provider modules) |
| `src/` | Rust HIR codegen backend (types, declarations, statements, expressions, borrows, tensors, CLI, AD routes) |
| `tests/` | `plugin_cli.rs`, `emit_integration.rs`, `runtime_contract_crosscheck.rs`, and targeted regression suites |

## Runtime Crate Resolution (`build`)

Programs that do not reference `faber::` or `tokio::` compile directly with `rustc --edition 2021` (binary or `.rlib`) with zero Cargo overhead. Programs referencing the `faber` Rust runtime compile via `cargo build` using a shared dependency target cache (`$XDG_CACHE_HOME/faber/emit-rust-cargo-target` or `~/.cache/faber/emit-rust-cargo-target`, overridable via `FABER_EMIT_RUST_TARGET_DIR`) and resolve the `faber` runtime crate in order:

1. `FABER_RUNTIME_PATH` (explicit path to `runtime/rust` or a repo-shaped root containing `runtime/rust/Cargo.toml`; fails closed if set and invalid).
2. `~/.faber/runtime/rust` or `~/.faber/share/faber/runtime/rust`.
3. The runtime that the emitter carries. The first build writes it to `$XDG_CACHE_HOME/faber/emit-rust-runtime-<digest>` (or below `~/.cache/faber`).

The runtime's source is [`runtime/rust`](runtime/rust). `build.rs` embeds it together with `crates/faber-leaf` from the pinned `faberlang/faber` revision. Run its own tests with `cargo test --manifest-path runtime/rust/Cargo.toml`.

If `FABER_RUNTIME_PATH` is invalid or the carried runtime cannot be written, `build` fails closed with a structured JSON refusal (`kind: "refusal"`, `category: "build"`, `issue: "rust_runtime_not_found"`, exit code `69`).

## Usage

Invoke through a bundled `faber` executable (`faber-full` or `faber-thin`):

```bash
faber emit --target rust path/to/file.fab
faber emit --target rust path/to/package-dir
faber build --target rust path/to/file.fab -o ./out
faber build --target rust path/to/package-dir -o ./out
```

## Verification

```bash
cargo check --locked -p faber-emit-rust --all-targets
cargo test --locked -p faber-emit-rust <test_filter>
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

## Reference tests

`reference-tests/` preserves unwired historical test sources for reference; they are not compiled.
