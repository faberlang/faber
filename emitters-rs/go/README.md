# faber-emit-go

Standalone Go HIR emitter and builder plugin for Faber, consuming canonical `+++ sexp hir` documents via `radix-hir-fhir` from public [`faberlang/faber`](https://github.com/faberlang/faber).

## Commands

- `faber-emit-go capabilities` — prints the protocol v1 capability descriptor (JSON).
- `faber-emit-go emit [--json] [-o <path>] [path|dir|-]` — emits Go source from a `+++ sexp hir` document or `EmitterPackage` v1 directory.
- `faber-emit-go build [-o <path>] [path|dir|-]` — emits and compiles a native Go executable with the bundled runtime (`faber_rt`).

## Development

```bash
cargo test --locked
```
