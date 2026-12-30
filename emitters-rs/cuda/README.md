# `faber-emit-cuda`

In-process Rust NVIDIA CUDA PTX emitter library for the [Faber](https://github.com/faberlang/faber) compiler (`faber emit --target cuda`), linked into `faber-full` via `faber_bundle::register()`.

- **IR tier:** `+++ sexp kir` (`nvptx-sm80` profile, decoded via `radix-kir::program_codec`)
- **Production & test dependencies:** All `[dependencies]` (`faber-emitter-api`, `radix-kir`, `radix-kir-math`, `serde`, `serde_json`) and `[dev-dependencies]` come strictly from public `faberlang/faber` crates plus crates.io. Building and testing `faber-emit-cuda` requires neither LLVM, a CUDA toolkit, nor private device crates.
- **Output:** Direct NVIDIA PTX 7.8 (`.target sm_80`, `.address_size 64`) assembly that the CUDA driver JIT-compiles via `cuModuleLoadData`

## Usage

This crate is library-only (no standalone `faber-emit-cuda` binary). Invoke it through a bundled `faber` executable (`faber-full`):

```sh
faber emit --target cuda path/to/kernel.fab
```

Emitting PTX works without a GPU. Executing the module requires a compatible NVIDIA driver and device.

## Module Layout

| Path | Responsibility |
| --- | --- |
| `src/in_process.rs` | In-process `faber_emitter_api` adapter exported as `faber_emit_cuda::PLUGIN` |
| `src/protocol.rs` | Capabilities descriptor (with embedded `nvptx-sm80` KIR target profile), structured JSON refusals, and exit codes |
| `src/document.rs` | `+++ sexp kir` section extraction, `radix-kir::program_codec` decoding, and multi-program PTX bundling |
| `src/` | NVIDIA PTX 7.8 (`sm_80`) direct KIR printer (`lib.rs`, types, memory, expressions, statements, folds, tiles, math expansions, `d64` decimals, trapping) |
| `tests/` | PTX structural lint, transcendental, decimal, trapping, fold, fragment, ABI, and refusal suites + `plugin_cli.rs` + `verify.py` |
| `edge-probe.json` | Native edge-compatibility probe fixture for compiler checks |

## Verification

```bash
# Targeted unit/integration checks
cargo check --locked -p faber-emit-cuda --all-targets
cargo test --locked -p faber-emit-cuda <test_filter>
```
