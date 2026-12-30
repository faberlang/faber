# `faber-emit-evm`

Pure-Faber Shanghai EVM bytecode emitter plugin for the [Faber](https://github.com/faberlang/faber) compiler (`faber emit --target evm`).

- **IR tiers:** `+++ sexp hir` (HIR 176 type table, interner, `@ contract { target = "evm" }` class/method metadata, validated via `norma:hir/envelope`) + `+++ sexp mir` (serialized MIR program, schema 2), parsed via `norma:sexp` and `norma:emitter`
- **Dependencies:** Zero Rust crates; pure Faber targeting Cranelift (`clif` / `fsh`), including pure-Faber Keccak-256 ABI selector hashing
- **Output:** Raw Shanghai EVM deployment bytecode (`init` + appended `runtime`) written directly to stdout, supporting both raw-word `evm_entry` units and field-free `@ contract { target = "evm" }` classes with strict static ABI selector dispatch and nonpayable guards

## Module Layout

| File | Responsibility |
| --- | --- |
| `src/main.fab` | Thin CLI entrypoint (`capabilities` / `emit`), stdin/file reading, `hir` + `mir` unpacking, and raw bytecode output |
| `src/protocol.fab` | Capabilities descriptor (`hir` + `mir`), stdin reader, and structured JSON refusal reporting on stderr |
| `src/keccak.fab` | Pure-Faber Keccak-256 (Ethereum padding `0x01..0x80`) and 4-byte canonical ABI function selector computation |
| `src/assemble.fab` | Shanghai EVM bytecode assembler (`PUSH1..PUSH32`, checked absolute jump labels, 24 KiB code-size guard, deployment framing) |
| `src/numeric.fab` | Scalar integer/bool/void classification, `i128` signed bounds, trapping/saturating/wrapping observation codegen, and canonical ABI type names |
| `src/hir.fab` | HIR schema, interner, type-table, `DefId`, and `@ contract { target = "evm" }` metadata decoding |
| `src/mir.fab` | Serde MIR and shared S-expression query helpers plus interner symbol resolution |
| `src/wrapping.fab` | Conservative single-consumer wrapping ring-chain analysis (`Add`/`Sub`/`Mul` ending in a named plain wrapping cell) |
| `src/frame.fab` | Reachable acyclic call-graph ordering (recursion guard) and disjoint static 32-byte memory frame allocator |
| `src/operations.fab` | Scalar operand, constant, unary, binary, unmasked shift, and floor division/modulo lowering with EVM stack discipline |
| `src/emitter.fab` | `EvmEmitter` orchestration for raw `evm_entry` and `@ contract { target = "evm" }` ABI dispatch, statements, calls, and terminators |

## Commands

```bash
# 1. Inspect plugin capabilities
faber run evm/src/main.fab -- capabilities

# 2. Build a standalone native binary
faber build --target clif evm/src/main.fab -o bin/faber-emit-evm
```

## Verification

```bash
python3 evm/tests/verify.py
```

Override the compiler path with `FABER=/path/to/faber python3 evm/tests/verify.py`.
