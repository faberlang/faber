# `faber-emit-basic`

Pure-Faber Commodore 64 BASIC V2 emitter plugin for the [Faber](https://github.com/faberlang/faber) compiler (`faber emit --target basic`).

- **IR tiers:** HIR schema 174 (`+++ sexp hir`, type table, interner, display tokens; validated via `norma:hir/envelope`) + MIR schema 2 (`+++ sexp mir`, canonical guarded serialized MIR program), parsed via `norma:sexp`, `norma:mir`, and `norma:emitter`
- **Dependencies:** Zero Rust crates; pure Faber targeting Cranelift (`clif` / `fsh`)
- **Output:** Line-numbered Commodore 64 BASIC V2 listings (enforcing the 63999 line limit and 80-character line width), with single-use temporary folding, constant inlining, rank-1/rank-2 tensors, and exact base-256 limb arithmetic emitted on demand for widened integer intermediates. Canonical `norma:console` `print` calls are accepted; legacy `print`/Output lowering is retired in HIR 167.

## Module Layout

| File | Responsibility |
| --- | --- |
| `src/main.fab` | Thin CLI entrypoint (`capabilities` / `emit`), stdin/file reading, and `hir` + `mir` section unpacking |
| `src/protocol.fab` | Capabilities descriptor, stdin reader, and structured JSON refusal output |
| `src/listing.fab` | Symbolic line/label assembly, 10-step numbering, and BASIC V2 length/range enforcement |
| `src/names.fab` | Global 260-name `A0..Z9` scalar/array namer and `DIM` declaration tracking |
| `src/mir.fab` | HIR type-table/interner/display-token extraction and serde MIR S-expression query helpers |
| `src/exact.fab` | On-demand base-256 sign-and-magnitude exact integer runtime (`EX_ADD`, `EX_SUB`, `EX_MUL`, floor `EX_DIVMOD`, `EX_PRINT`, etc.) |
| `src/analysis.fab` | Per-function slot typing, single-use temporary folding, copy-parameter detection, and list-array usage analysis |
| `src/emitter.fab` | `BasicEmitter` program/function admission, recursion & tensor alias guards, and full MIR-to-BASIC V2 codegen |

## Commands

```bash
# 1. Inspect plugin capabilities
faber run basic/src/main.fab -- capabilities

# 2. Build a standalone native binary
faber build --target clif basic/src/main.fab -o bin/faber-emit-basic
```

## Verification

```bash
python3 basic/tests/verify.py
```

Override the compiler or interpreter paths with `FABER=/path/to/faber CBMBASIC=/path/to/cbmbasic python3 basic/tests/verify.py`.
