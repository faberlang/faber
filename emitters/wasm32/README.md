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
cargo build --locked -p radix-lir-oracle --bin radix-lir-oracle
faber check --library-home native --lower emitters/wasm32
faber test --library-home native emitters/wasm32/src/binary.fab
faber test --library-home native emitters/wasm32/src/pipeline.fab
faber run --library-home native emitters/wasm32/tests/verify.fab -- --lir-oracle target/debug/radix-lir-oracle
```

`verify.fab` probes `<oracle> --version` (default `radix-lir-oracle`, override
with `--lir-oracle <path>`). If the provider binary cannot be spawned, the
harness prints `skip lir-oracle differential: radix-lir-oracle unavailable` once
and runs the hand-pinned checks; a broken provider (bad exit code or unexpected
version line) fails immediately. When available, every scalar value and trap
call in `scalar_suite.lir` is compared against `radix-lir-oracle` (exit 0
`returned ...`, exit 3 `trap ...`; exit 2 fails immediately with stderr
included). The legacy HIR Wasm comparison is printed as skipped on every run
because `scalar_suite.lir` has no same-input Faber twin.

## Sermo host entries

For `-t wasm32`, the CLI retains externally reachable answer handlers and
generates the dispatcher as ordinary LIR. Both sealed and document inputs use
the same lowering. The standard LIR schema and the other targets stay unchanged.
Use a compiler with the new lowering and a matching wasm32 provider. A generic
`-t lir` dump can omit these host roots.

The Wasm entry is `__faber_answer(i32, i32) -> i32`. The two arguments are host
text handles for the route and opener. The result is a text handle, including
an empty string for a void reply, or -1 when the route is unknown. Both
authored and canonical route names dispatch to the same function. The module
exports memory for the existing `faber_rt_v1` text imports. The zero-argument
`main` and `incipit` exports share one wrapper when a main function exists.

The Sermo stack planner accepts synchronous text calls and a restricted set of
handler bodies. It checks local and call indices, stack widths, branch targets
and return shapes before binary encoding. The existing host throws on an
unavailable outbound route. Exceptions propagate to the host. There is no
streaming channel runtime or host exception recovery in this path. General
aggregate payloads, generators and failable handlers remain unsupported.
Passing a signature check alone does not establish that every operation in the
body is supported.

Run the host regression from the repository root with an installed provider.

```sh
out=$(mktemp -d)
faber emit -t wasm32 "$PWD/emitters/wasm32/tests/sermo/package" > "$out/routes.wasm"
wasm-tools validate "$out/routes.wasm"
node emitters/wasm32/tests/sermo/host.mjs "$out/routes.wasm"
```
