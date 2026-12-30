# `emitters/wasm32` (`faber-emit-wasm32`)

Greenfield pure-Faber WebAssembly (`wasm32`) emitter plugin consuming verified
`norma:isa` stack plans over canonical `+++ sexp lir`.

Legacy `emitters/wasm/` (`-t wasm`, HIR) remains completely untouched as the
differential reference.

## Pipeline

1. `src/pipeline.fab` & `src/lir_arena.fab` — Extracts `+++ sexp lir` payloads,
   decodes via `norma:lir.decode`, strips unused leading arena pointer
   parameters, and validates via `norma:lir.validate_proof`.
2. `norma:isa/lower` → `norma:isa/opt_scalar` & `src/wasm_lower.fab`
   (non-escaping scalar stack-slot promotion, wasm32 pointer/memory lowering,
   DCE, and CFG cleanup) → `norma:isa/effects` (`if_convert_diamonds` → Wasm
   `select`) → `norma:isa/legalize` (`check_encoding_ready`) →
   `norma:isa/validate` → `norma:isa/stack_plan` (`loop + br_table` dispatcher &
   swap-safe edge copies) → `norma:isa/stack_validate`
   (`VerifiedModuleStackPlan`).
3. `src/encode.fab` — Fail-closed proof-checked Wasm 1.0 encoder (including
   branchless floored signed division/remainder and narrow `i8`/`i16` semantics).
4. `src/binary.fab` — Packed `list<b8>` WebAssembly 1.0 binary section, LEB128,
   grouped-local, global, memory-argument, `br_table`, and opcode encoder.
5. `src/pipeline.fab` & `src/main.fab` — In-process pipeline and external plugin
   CLI (`capabilities`, `emit [--opt <none|basic>] [-o <path>] [path|-]`).

## wasm32 linear memory

The scalar pipeline allocates one private, fixed 64 KiB page for modules with
reachable integer or pointer loads and stores. The memory plan binds each
operation to the current SSA values and the corresponding stack locals.
Both reads and writes may trap, so diamond conversion preserves their branches.

The wasm32 consumer transfers pointers as four bytes. LIR field offsets and
array strides retain the canonical eight-byte pointer layout. Explicit pointer
bitcasts truncate or zero-extend, while ordinary i64 words keep all bits.
Only explicit pointer conversions and pointer operands use address semantics.
The encoder wraps each signed offset in i32, traps on an effective address of
zero, then performs a zero-immediate memory instruction. Wasm checks the entire
transfer span. The raw Wasm C1 example permits address zero, whereas the LIR
oracle rejects it.

`tests/memory.lir` exercises wrapping, signed offsets, exact-end transfers,
cross-boundary traps, high words, a guarded access, and canonical layouts.
The nested tuple's final pointer is at +24. An array with an eight-byte header
and 32-byte stride places the corresponding pointers at +32 and +64.
For oracle comparisons reserve 65,520 zero-filled mutable bytes after the
oracle's initial 16 bytes. The emitter needs no data segment for this fixture.
Static data, unpromoted stack slots and allocation remain outside this slice.

## Verification

Run from the repository root with a compiler that supports CLIF builds and LIR
emission. The verifier accepts `--emit-faber <path>` for a separate LIR compiler.
The Rust oracle and Wasmtime both exercise `tests/memory_suite.lir`. The raw
carry comparison uses `tests/memory_c1.wat`.

```sh
out=$(mktemp -d)
cargo build --locked -p radix-lir-oracle --bin radix-lir-oracle
faber check --library-home native --lower emitters/wasm32
faber test --library-home native emitters/wasm32
cargo test --locked -p radix-lir-oracle wasm32
faber build -t clif --library-home native -o "$out" emitters/wasm32
faber run --library-home native emitters/wasm32/tests/verify.fab -- --emitter "$out/faber-emit-wasm32" --lir-oracle target/debug/radix-lir-oracle
```

`src/slot_promote_test.fab` hosts the shared `lower_and_promote_isa` helper and
the standalone `opt_scalar` operand-remapping and `Switch` slot-promotion tests
so they execute independently of `src/pipeline.fab`'s encoder import graph.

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
