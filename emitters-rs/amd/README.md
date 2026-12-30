# `faber-emit-amd`

In-process Rust AMD `gfx942` emitter library for the [Faber](https://github.com/faberlang/faber) compiler over `+++ sexp kir`, linked into `faber-full` via `faber_bundle::register()`.

- **IR tier:** `+++ sexp kir` (`amdgcn-gfx942` profile, decoded via `radix-kir::program_codec`)
- **Production & test dependencies:** Every `[dependencies]` and `[dev-dependencies]` entry across `faber-emit-amd` and all five subcrates (`radix-amd`, `radix-amd-lower`, `radix-amd-gfx942`, `radix-amd-hsaco`, `radix-kir-llvm`) resolves exclusively to sibling subcrates, public `faberlang/faber` crates, and crates.io.
- **Output:** AMDGCN LLVM IR (`.ll`, default), linked HSACO code objects (via `clang` + `ld.lld`), or toolchain-free direct `gfx942` HSACO (via `radix-amd-gfx942`)

## Layout

| Path | Responsibility |
| --- | --- |
| `src/in_process.rs` | In-process `faber_emitter_api` adapter exported as `faber_emit_amd::PLUGIN` |
| `src/protocol.rs` | Capabilities descriptor (with embedded `amdgcn-gfx942` KIR target profile), structured JSON refusals, and exit codes |
| `src/document.rs` | `+++ sexp kir` section extraction, `radix-kir::program_codec` decoding, and LLVM / direct HSACO emission |
| `src/amd.rs`, `src/llvm_host.rs` | Build-time AMDGPU LLVM IR to HSACO compilation and host LLVM toolchain discovery |
| `crates/radix-kir-llvm` | AMDGCN/NVPTX LLVM IR KIR printer |
| `crates/radix-amd`, `crates/radix-amd-lower`, `crates/radix-amd-gfx942`, `crates/radix-amd-hsaco` | Direct AMD wavefront IR, KIR lowering, `gfx942` instruction encoder, and AMDHSA code object writer |
| `edge-probe.json` | Native edge-compatibility probe fixture for compiler checks |

## Usage

This crate is library-only (no standalone `faber-emit-amd` binary). Invoke it through a bundled `faber` executable (`faber-full`):

```bash
faber emit --target amd path/to/kernel.fab -o kernel.ll
faber targets
```

Run targeted verification with Cargo:

```bash
cargo check --locked -p faber-emit-amd --all-targets
cargo test --locked -p faber-emit-amd <test_filter>
```
