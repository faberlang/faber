# `emitters/wasm32` (`faber-emit-wasm32`)

Greenfield pure-Faber WebAssembly (`wasm32`) emitter plugin consuming verified
`norma:isa` stack plans over canonical `+++ sexp lir`.

Legacy `emitters/wasm/` (`-t wasm`, HIR) remains completely untouched as the
differential reference.

## Pipeline

1. `src/lir_scalar.fab` — Fail-closed local scalar stack-slot promotion (mem2reg)
   and unused leading arena-pointer elimination before `norma:lir/validate`.
2. `norma:isa/lower` → `norma:isa/effects` (`if_convert_diamonds` → Wasm `select`)
   → `norma:isa/legalize` (`check_encoding_ready`) → `norma:isa/validate`
   → `norma:isa/stack_plan` (`loop + br_table` dispatcher & swap-safe edge copies)
   → `norma:isa/stack_validate` (`VerifiedModuleStackPlan`).
3. `src/encode.fab` — Fail-closed proof-checked Wasm 1.0 encoder (including
   branchless floored signed division/remainder and narrow `i8`/`i16` semantics).
4. `src/binary.fab` — Packed `list<b8>` WebAssembly 1.0 binary section, LEB128,
   grouped-local, global, memory-argument, `br_table`, and opcode encoder.
5. `src/pipeline.fab` & `src/main.fab` — In-process pipeline and external plugin
   CLI (`capabilities`, `emit [--opt <none|basic>] [-o <path>] [path|-]`).

## Verification

```sh
faber check --library-home native --lower emitters/wasm32
faber test --library-home native emitters/wasm32/src/binary.fab
faber test --library-home native emitters/wasm32/src/pipeline.fab
faber run --library-home native emitters/wasm32/tests/verify.fab
```
