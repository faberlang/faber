# `faber-emit-isa`

Standalone Rust direct-ISA native external emitter plugin for the [Faber](https://github.com/faberlang/faber) compiler over `+++ sexp lir`.

- **IR tier:** `+++ sexp lir` (schema 1, decoded and validated via `radix-lir`)
- **Zero compiler-backend dependencies:** no Cranelift, no LLVM, no external assembler — emits direct machine-code bytes into relocatable Mach-O / ELF `.o` objects (and links runnable binaries for `faber build --target isa` / `faber run --target isa`).
- **Role:** Reference native ISA backend validated differentially against `radix-lir-oracle`, and bit-for-bit differential oracle for the parallel pure-Faber `faber-emit/isa` implementation.

## Planned Architecture

| Path | Responsibility |
| --- | --- |
| `src/` (`faber-emit-isa`) | `Tier::Lir` (`schema 1`) external plugin CLI (`capabilities`, `emit`, `build`, `run`), `+++ sexp lir` extraction, capability gating, and structured JSON refusals |
| `crates/isa-core` | Thin ISA-neutral helpers: block ordering (`BlockHint::Cold` sinking), stack-slot layout, parallel-copy resolution for block arguments, and shared diagnostics |
| `crates/isa-aarch64` | LIR -> AArch64 lowering, `FaberFast` (2-return in `x0`/`x1`) + `PlatformC` (AAPCS64) ABI, fixed 32-bit instruction encoder, and textual `.s` printer |
| `crates/isa-macho` | Direct Mach-O 64-bit relocatable `.o` writer (`__TEXT,__text`, `__TEXT,__const`, symbols, ARM64 relocations) |
| `crates/isa-x86_64`, `crates/isa-elf` | *(Phase 3)* SysV AMD64 lowering/encoder and ELF64 `.o` writer |

## Dependency Boundary

- `[dependencies]` pins `radix-lir` only (zero `radix-mir`, zero Cranelift, zero LLVM).
- `[dev-dependencies]` uses `radix-lir-oracle` (and `radix-lir-lower` where helpful for end-to-end fixtures) for differential verification.
- Pins `ssh://git@github.com/faberlang/radix.git` until `radix-lir` is available on authoritative `faberlang/faber`.
