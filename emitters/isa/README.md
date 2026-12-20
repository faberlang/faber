# `faber-emit-isa`

Pure-Faber direct-ISA emitter for schema-1 `+++ sexp lir` documents. It
produces relocatable x86-64 ELF or AArch64 Mach-O objects and does not accept
HIR or package documents.

## Build and verify

```sh
faber build --target clif --out-dir target .
ISA=target/faber-emit-isa python3 tests/verify.py
```

The smoke test feeds a checked schema-1 LIR fixture to the binary and checks
that both supported object formats contain their text section. Set `ISA` to a
different built binary when needed.

## Direct use

```sh
target/faber-emit-isa capabilities
target/faber-emit-isa emit [--arch <triple>] [--opt <none|basic>] [--token-true <s>] [--token-false <s>] [--token-none <s>] [--token-tuple <s>] < lir-document > output.o
```

The input may be a standalone LIR S-expression or a document containing one
`+++ sexp lir` section. Unsupported LIR operations are refused with a JSON
diagnostic on stderr rather than being silently lowered.
