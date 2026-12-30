# faber-emit-go

In-process Rust Go HIR emitter and builder library for Faber, consuming canonical `+++ sexp hir` documents via `radix-hir-fhir` from public [`faberlang/faber`](https://github.com/faberlang/faber) and linked into `faber-full` via `faber_bundle::register()`.

## In-process plugin surface

`faber-emit-go` is library-only (no standalone binary) and exports `pub static PLUGIN: in_process::Emitter` (`src/in_process.rs`) implementing emitter protocol v1:

- `capabilities` — returns the protocol v1 capability descriptor.
- `emit` — emits Go source from a `+++ sexp hir` document or `EmitterPackage` v1 directory.
- `build` — emits and compiles a native Go executable with the bundled runtime (`faber_rt`).

Invoke it through a bundled `faber` executable (`faber emit --target go ...`, `faber build --target go ...`).

## Development

```bash
cargo check --locked -p faber-emit-go --all-targets
cargo test --locked -p faber-emit-go <test_filter>
```
