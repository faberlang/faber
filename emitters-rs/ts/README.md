# faber-emit-ts

Standalone TypeScript HIR external emitter and Node builder plugin for Faber.

`faber-emit-ts` consumes canonical `+++ sexp hir` documents and `EmitterPackage` v1
directories via `radix-hir-fhir` from [`faberlang/faber`](https://github.com/faberlang/faber),
and emits TypeScript source or self-contained Node ESM executables backed by the
embedded `@faber/runtime` TypeScript runtime.

## Commands

```bash
faber-emit-ts capabilities
faber-emit-ts emit [--json] [-o <path>] [<input.fab|package-dir> | -]
faber-emit-ts build [-o <path>] [<input.fab|package-dir> | -]
```

## Integration with `faber`

Install the plugin under `~/.faber/emitters/faber-emit-ts` (or via `faber library install @faberlang/faber-emit-ts`) and invoke:

```bash
faber emit --target ts path/to/file.fab
faber build --target ts path/to/file.fab --out-dir out
faber build --target ts path/to/package --package --out-dir out
```

## License

Dual-licensed under MIT or Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`).
