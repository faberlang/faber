# faber-emit-ts

In-process Rust TypeScript HIR emitter and Node builder library for Faber, linked into `faber-full` via `faber_bundle::register()`.

`faber-emit-ts` is library-only (no standalone binary) and exports `pub static PLUGIN: in_process::Emitter` (`src/in_process.rs`). It consumes canonical `+++ sexp hir` documents and `EmitterPackage` v1 directories via `radix-hir-fhir` from [`faberlang/faber`](https://github.com/faberlang/faber), and emits TypeScript source or self-contained Node ESM executables backed by the embedded `@faber/runtime` TypeScript runtime.

## Usage

Invoke through a bundled `faber` executable (`faber-full`):

```bash
faber emit --target ts path/to/file.fab
faber build --target ts path/to/file.fab --out-dir out
faber build --target ts path/to/package --package --out-dir out
```

## Verification

```bash
cargo check --locked -p faber-emit-ts --all-targets
cargo test --locked -p faber-emit-ts <test_filter>
```

## License

Dual-licensed under MIT or Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`).
