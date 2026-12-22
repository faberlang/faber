# `faber-emit-cuda`

Standalone Rust NVIDIA CUDA PTX external emitter plugin for the [Faber](https://github.com/faberlang/faber) compiler (`faber emit --target cuda`).

- **IR tier:** `+++ sexp kir` (`nvptx-sm80` profile, decoded via `radix-kir::program_codec`)
- **Production & test dependencies:** All `[dependencies]` (`radix-kir`, `radix-kir-math`, `serde`, `serde_json`) and `[dev-dependencies]` come strictly from public `faberlang/faber` crates plus crates.io. Building and testing `faber-emit-cuda` requires neither LLVM, a CUDA toolkit, nor private device crates.
- **Output:** Direct NVIDIA PTX 7.8 (`.target sm_80`, `.address_size 64`) assembly that the CUDA driver JIT-compiles via `cuModuleLoadData`

## Install

Faber 1.36 can install the released emitter on macOS arm64 and Linux x86_64.

```sh
faber library install @faberlang/faber-emit-cuda
faber emit --target cuda path/to/kernel.fab
```

The package catalog identifies the binary and checksum for the host. Emitting PTX works without a GPU. Executing the module requires a compatible NVIDIA driver and device.

## Module Layout

| Path | Responsibility |
| --- | --- |
| `src/main.rs` | Thin CLI entrypoint (`capabilities` / `emit [path\|-] [-o path] [--kir] [--json]`) |
| `src/protocol.rs` | Capabilities descriptor (with embedded `nvptx-sm80` KIR target profile), structured JSON refusals, and exit codes |
| `src/document.rs` | `+++ sexp kir` section extraction, `radix-kir::program_codec` decoding, and multi-program PTX bundling |
| `src/` | NVIDIA PTX 7.8 (`sm_80`) direct KIR printer (`lib.rs`, types, memory, expressions, statements, folds, tiles, math expansions, `d64` decimals, trapping) |
| `tests/` | PTX structural lint, transcendental, decimal, trapping, fold, fragment, ABI, and refusal suites + `plugin_cli.rs` + live `verify.py` |
| `edge-probe.json` | Native edge-compatibility probe fixture for compiler checks |

## Commands

```bash
# 1. Inspect plugin capabilities
cargo run -- capabilities

# 2. Emit PTX from a `+++ sexp kir` document (pipe or file path)
faber emit --target kir --kir-target nvptx-sm80 path/to/kernel.fab \
  | cargo run -- emit

# 3. Build release binary
cargo build --release
```

## Verification

```bash
# Full unit, PTX structural/numeric/ABI, and plugin CLI integration suite
cargo test

# Live end-to-end `faber emit --target kir` -> `faber-emit-cuda emit` (+ `ptxas -arch=sm_80` when installed)
FABER=/path/to/faber python3 tests/verify.py
```
