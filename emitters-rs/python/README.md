# `faber-emit-python`

In-process Rust Python HIR emitter and package builder library for the [Faber](https://github.com/faberlang/faber) compiler (`faber emit|build|run --target python`), linked into `faber-full` via `faber_bundle::register()`.

- **IR tier:** `+++ sexp hir`
- **Protocol:** Emitter protocol v1 via `pub static PLUGIN: in_process::Emitter` (`src/in_process.rs`: `capabilities`, `emit`, `build`, `build-files`)
- **Runtime:** Python 3.9+ (host-launched by `faber run --target python`)
- **Dependencies:** Strictly HIR-contract crates from public `faberlang/faber` — zero parser, zero semantic frontend, zero MIR/KIR, zero device runtime.

## Usage

This crate is library-only (no standalone `faber-emit-python` binary). Invoke it through a bundled `faber` executable (`faber-full`):

```sh
faber emit --target python path/to/file.fab
faber build --target python path/to/file.fab -o ./out
faber run --target python path/to/file.fab
```

## Development

```sh
cargo check --locked -p faber-emit-python --all-targets
cargo test --locked -p faber-emit-python <test_filter>
```

## License

Dual-licensed under MIT or Apache-2.0.
