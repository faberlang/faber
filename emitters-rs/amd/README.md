# `faber-emit-amd`

Standalone Rust AMD `gfx942` external emitter plugin for the [Faber](https://github.com/faberlang/faber) compiler over `+++ sexp kir`.

- **IR tier:** `+++ sexp kir` (`amdgcn-gfx942` profile, decoded via `radix-kir::program_codec`)
- **Production & test dependencies:** Every `[dependencies]` and `[dev-dependencies]` entry across `faber-emit-amd` and all five subcrates (`radix-amd`, `radix-amd-lower`, `radix-amd-gfx942`, `radix-amd-hsaco`, `radix-kir-llvm`) resolves exclusively to sibling subcrates, public `faberlang/faber` crates, and crates.io.
- **Output:** AMDGCN LLVM IR (`.ll`, default), linked HSACO code objects (`--hsaco` via `clang` + `ld.lld`), or toolchain-free direct `gfx942` HSACO (`--direct` via `radix-amd-gfx942`)

## Layout

| Path | Responsibility |
| --- | --- |
| `src/main.rs` | Thin CLI entrypoint (`capabilities` / `emit [path\|-] [-o path] [--kir] [--json] [--direct \| --hsaco [--amd-device-libs path]]`) |
| `src/protocol.rs` | Capabilities descriptor (with embedded `amdgcn-gfx942` KIR target profile), structured JSON refusals, and exit codes |
| `src/document.rs` | `+++ sexp kir` section extraction, `radix-kir::program_codec` decoding, and LLVM / direct HSACO emission |
| `src/amd.rs`, `src/llvm_host.rs` | Build-time AMDGPU LLVM IR to HSACO compilation and host LLVM toolchain discovery |
| `crates/radix-kir-llvm` | AMDGCN/NVPTX LLVM IR KIR printer |
| `crates/radix-amd`, `crates/radix-amd-lower`, `crates/radix-amd-gfx942`, `crates/radix-amd-hsaco` | Direct AMD wavefront IR, KIR lowering, `gfx942` instruction encoder, and AMDHSA code object writer |
| `edge-probe.json` | Native edge-compatibility probe fixture for compiler checks |

## Commands

```bash
faber-emit-amd capabilities
faber-emit-amd emit kernel.kir -o kernel.ll
faber-emit-amd emit kernel.kir --hsaco -o kernel.hsaco
faber-emit-amd emit kernel.kir --direct -o kernel.hsaco
faber-emit-amd emit kernel.kir --json
faber-emit-amd emit kernel.kir --direct --json
```
