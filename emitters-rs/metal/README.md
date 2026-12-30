# `faber-emit-metal`

In-process Rust Apple Metal Shading Language (MSL) emitter library for the [Faber](https://github.com/faberlang/faber) compiler (`faber emit --target metal`), linked into `faber-full` via `faber_bundle::register()` (and into `faber-thin` when feature `emit-metal` is enabled).

- **IR tier:** `+++ sexp kir` (`metal` / `metal4` profile, decoded via `radix-kir::program_codec`)
- **Production & test dependencies:** Strictly KIR-only `[dependencies]` (`faber-emitter-api`, `radix-kir`, `radix-kir-math`, `serde`, `serde_json`), and all `[dev-dependencies]` come strictly from public `faberlang/faber` crates plus crates.io — zero private runtime or oracle crates.
- **Output:** Apple Metal Shading Language (MSL) kernel source for execution on Apple Silicon GPUs.

## Module Layout

| Path | Responsibility |
| --- | --- |
| `src/in_process.rs` | In-process `faber_emitter_api` adapter exported as `faber_emit_metal::PLUGIN` |
| `src/protocol.rs` | Capabilities descriptor (with embedded `metal` KIR target profile), structured JSON refusals, and exit codes |
| `src/document.rs` | `+++ sexp kir` section extraction, `radix-kir::program_codec` decoding, and multi-program MSL module assembly |
| `src/kir.rs`, `src/kir/`, `src/d64_msl.rs` | Apple Metal Shading Language direct KIR printer (types, expressions, statements, folds, tiles, math expansions, `d64` decimals) |
| `tests/` | Metal KIR integration suites (`kir_int32_arithmetic`, `kir_u32_perf`, `lowered_msl`) + `plugin_cli.rs` |
| `edge-probe.json` | Native edge-compatibility probe fixture for compiler checks |

## Usage

This crate is library-only (no standalone `faber-emit-metal` binary). Invoke it through a bundled `faber` executable (`faber-full`):

```bash
faber emit --target metal path/to/kernel.fab
```

Run targeted verification with Cargo:

```bash
cargo check --locked -p faber-emit-metal --all-targets
cargo test --locked -p faber-emit-metal <test_filter>
```
