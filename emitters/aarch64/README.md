# `emitters/aarch64` (`faber-emit-aarch64`)

Pure-Faber AArch64 direct-ISA emitter plugin (`faber-emit-aarch64`) over
`norma:isa`, `norma:object/{macho,elf}`, and canonical `+++ sexp lir`.

This package is currently a Wave 0 CLI and protocol scaffold (`#2682`): it
implements the `capabilities` handshake and `emit` argument validation, and
fails closed with structured protocol-v1 JSON refusals until Wave 4 (`#2695`)
wires the ARM64 encoder, assembly printer, and object container adapter.

## CLI

```text
faber-emit-aarch64 capabilities
faber-emit-aarch64 emit [--asm] [--arch <triple>] [--opt <none|basic>] [--token-true <s>] [--token-false <s>] [--token-none <s>] [--token-tuple <s>] [-o|--output <path>] [path|-]
```

Supported `--arch` targets:

- `aarch64-apple-darwin` (ARM64 Mach-O)
- `aarch64-unknown-linux-gnu` (AArch64 ELF64)
- `aarch64`, `arm64`, `arm64-apple-darwin`

## Verification

```sh
python3 scripta/check-public-emitters
faber format --common --check emitters/aarch64/src/main.fab
faber check --library-home native --deny W0046 emitters/aarch64
faber test --library-home native emitters/aarch64
```
