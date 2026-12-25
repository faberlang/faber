# `emitters/x86_64` (`faber-emit-x86_64`)

Pure-Faber x86-64 direct-ISA emitter plugin (`faber-emit-x86_64`) over
`norma:isa`, `norma:object/elf`, and canonical `+++ sexp lir`.

This package is currently a Wave 0 CLI and protocol scaffold (`#2682`): it
implements the `capabilities` handshake and `emit` argument validation, and
fails closed with structured protocol-v1 JSON refusals until Wave 4 (`#2696`)
wires the x86-64 encoder, assembly printer, and ELF64 container adapter.

## CLI

```text
faber-emit-x86_64 capabilities
faber-emit-x86_64 emit [--asm] [--arch <triple>] [--opt <none|basic>] [--token-true <s>] [--token-false <s>] [--token-none <s>] [--token-tuple <s>] [-o|--output <path>] [path|-]
```

Supported `--arch` targets:

- `x86_64-unknown-linux-gnu` (x86-64 ELF64)
- `x86_64-pc-windows-msvc` (reserved for future COFF support)
- `x86_64`, `x86-64`, `amd64`

## Verification

```sh
python3 scripta/check-public-emitters
faber format --common --check emitters/x86_64/src/main.fab
faber check --library-home native --deny W0046 emitters/x86_64
faber test --library-home native emitters/x86_64
```
