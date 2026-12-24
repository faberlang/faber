# `emitters/wasm32` (`faber-emit-wasm32`)

Greenfield pure-Faber WebAssembly (`wasm32`) emitter plugin consuming verified
`norma:isa` stack plans over canonical `+++ sexp lir`.

Legacy `emitters/wasm/` (`-t wasm`, HIR) remains completely untouched as the
differential reference.

## Layout

- `src/binary.fab` — Packed WebAssembly 1.0 binary section, LEB128, grouped-local,
  global, memory-argument, `br_table`, and instruction encoder with co-located
  byte-vector tests.
- `src/main.fab` — External emitter plugin CLI entry point (`capabilities`, `emit`).
- `edge-probe.json` — Public emitter workspace smoke fixture.

## Verification

```sh
faber check --library-home native --lower emitters/wasm32
faber test --library-home native emitters/wasm32/src/binary.fab
faber run --library-home native emitters/wasm32/src/main.fab -- capabilities
```
