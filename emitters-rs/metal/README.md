# `faber-emit-metal`

Standalone Rust Apple Metal Shading Language (MSL) external emitter plugin for the [Faber](https://github.com/faberlang/faber) compiler (`faber emit --target metal`).

- **IR tier:** `+++ sexp kir` (`metal` / `metal4` profile, decoded via `radix-kir::program_codec`)
- **Production & test dependencies:** Strictly KIR-only `[dependencies]` (`radix-kir`, `radix-kir-math`, `serde`, `serde_json`), and all `[dev-dependencies]` come strictly from public `faberlang/faber` crates plus crates.io — zero private runtime or oracle crates.
- **Output:** Apple Metal Shading Language (MSL) kernel source for execution on Apple Silicon GPUs.

## Module Layout

| Path | Responsibility |
| --- | --- |
| `src/main.rs` | Thin CLI entrypoint (`capabilities` / `emit [path\|-] [-o path] [--kir] [--json]`) |
| `src/protocol.rs` | Capabilities descriptor (with embedded `metal` KIR target profile), structured JSON refusals, and exit codes |
| `src/document.rs` | `+++ sexp kir` section extraction, `radix-kir::program_codec` decoding, and multi-program MSL module assembly |
| `src/kir.rs`, `src/kir/`, `src/d64_msl.rs` | Apple Metal Shading Language direct KIR printer (types, expressions, statements, folds, tiles, math expansions, `d64` decimals) |
| `tests/` | Metal KIR integration suites (`kir_int32_arithmetic`, `kir_u32_perf`, `lowered_msl`) + `plugin_cli.rs` |
| [`metal/`](metal/README.md) | Pure-Faber Metal KIR emitter preview package (`faber build metal --target clif`), with Swift Metal test harnesses and `metal/tests/verify.py` |
| `edge-probe.json` | Native edge-compatibility probe fixture for compiler checks |

## Commands

```bash
# 1. Inspect plugin capabilities
cargo run -p faber-emit-metal -- capabilities

# 2. Emit MSL from a `+++ sexp kir` document (pipe or file path)
faber emit --target kir --kir-target metal path/to/kernel.fab \
  | cargo run -p faber-emit-metal -- emit

# 3. Run unit, integration, and plugin CLI tests
cargo test -p faber-emit-metal
```
