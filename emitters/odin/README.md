# `faber-emit-odin`

Pure-Faber Odin emitter plugin for the [Faber](https://github.com/faberlang/faber) compiler (`faber emit --target odin`).

- **IR tier:** `+++ sexp hir` (aligned to `norma:hir/envelope` schema 176, parsed via `norma:hir/envelope`, `norma:sexp`, and `norma:emitter`)
- **Dependencies:** Zero Rust crates; pure Faber targeting Cranelift (`clif` / `fsh`)
- **Output:** Self-contained Odin (`package main`) with inline `core:fmt` and exact-integer helpers emitted only when used

## Module Layout

| File | Responsibility |
| --- | --- |
| `src/main.fab` | Thin CLI entrypoint (`capabilities` / `emit`), stdin/file reading, and `+++ sexp hir` artifact unpacking |
| `src/protocol.fab` | Capabilities descriptor, stdin reader, and structured JSON refusal output |
| `src/hir.fab` | S-expression HIR query helpers, type classification, and refusal construct labels |
| `src/exact.fab` | Exact integer arithmetic model (`i64` / `i128` cap), range/lockstep loop emitters, and inline Odin runtime helpers |
| `src/text.fab` | Norma-backed (`norma:text`, `norma:encoding`, built-in `char` methods) Odin string escaping and identifier sanitization |
| `src/emitter.fab` | `OdinEmitter` module, statement, expression, range, and reduction lowering over `norma:emitter.CodeWriter` |

## Commands

```bash
# 1. Inspect plugin capabilities
faber run odin/src/main.fab -- capabilities

# 2. Emit Odin from a +++ sexp hir document (pipe or file path)
faber emit --target hir odin/tests/fixtures/run/scalars.fab \
  | faber run odin/src/main.fab -- emit

# 3. Build a standalone native binary
faber build --target clif odin/src/main.fab -o bin/faber-emit-odin
```

## Verification

```bash
python3 odin/tests/verify.py
```

Override the compiler binary with `FABER=/path/to/faber python3 odin/tests/verify.py`.
