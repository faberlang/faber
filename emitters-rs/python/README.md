# `faber-emit-python`

Standalone Python HIR external emitter and package builder plugin for the [Faber](https://github.com/faberlang/faber) compiler (`faber emit|build|run --target python`).

- **IR tier:** `+++ sexp hir`
- **Protocol:** External emitter plugin protocol v1 (`capabilities`, `emit`, `build`, `build-files`)
- **Runtime:** Python 3.9+ (host-launched by `faber run --target python`)
- **Dependencies:** Strictly HIR-contract crates from public `faberlang/faber` — zero parser, zero semantic frontend, zero MIR/KIR, zero device runtime.

## Commands

```sh
faber-emit-python capabilities
faber-emit-python emit [--json] [-o <path>] [<input-file-or-package-dir> | -]
faber-emit-python build [-o <path>] [<input-file-or-package-dir> | -]
faber-emit-python build-files [-o <path>] <package-dir>
```

## Build and test

```sh
cargo test --locked
cargo build --locked --release --bin faber-emit-python
```

## License

Dual-licensed under MIT or Apache-2.0.
