# `emitters/llvm` (`faber-emit-llvm`)

Pure-Faber external emitter plugin targeting textual LLVM 18+ IR (`.ll`) with
opaque pointers (`ptr`) over canonical `+++ sexp lir` (`norma:lir`).

See [`docs/design/llvm-lir-contract.md`](../../docs/design/llvm-lir-contract.md)
for the normative lowering contract and fail-closed refusal taxonomy.

## CLI

```text
faber-emit-llvm capabilities
faber-emit-llvm emit [-o|--output <path>] [--arch <triple>] [--opt <none|basic|O2|O3>] [--emit <ll|bc|o|asm>] [path|-]
```

- Default output is textual LLVM IR (`output_extension: "ll"`), requiring no
  host LLVM tools on `PATH`.
- Non-`ll` `--emit` modes (`bc`, `o`, `asm`) fail closed with
  `llvm_unsupported_emit_mode` until toolchain compilation is wired.
- All errors emit structured protocol-v1 JSON refusals on `stderr` via
  `norma:emitter/protocol` and never publish partial output.

## Pipeline Status (Phase 0 Scaffold)

- Protocol-v1 `capabilities` handshake and CLI argument parsing.
- `+++ sexp lir` section extraction (or bare LIR S-expression input).
- `norma:lir/decode` and `norma:lir/validate` ingress with contract refusal
  codes (`llvm_invalid_envelope`, `llvm_unsupported_schema`,
  `llvm_unsupported_format`, `llvm_legacy_target_field`, `llvm_malformed_lir`,
  `llvm_limit_exceeded`, `llvm_validation_failed`).
- Minimal target profile header resolution (`aarch64-apple-darwin`,
  `aarch64-unknown-linux-gnu`, `x86_64-unknown-linux-gnu`,
  `x86_64-pc-windows-msvc`, or target-neutral preview when `--arch` is omitted);
  refuses `wasm32` (`llvm_narrow_ptr_unsupported`) and unknown triples
  (`llvm_unknown_target`).
- Single-block scalar emission slice (`const` integers/`null-ptr`, `int add`,
  `stack.addr`, `load`, `store`, `ret` 0/1, `unreachable`, `export`/`test`
  wrappers with reserved-symbol guards). All other constructs fail closed.

## Verification

```sh
python3 scripta/check-public-emitters
faber check --library-home native --lower emitters/llvm
faber test --library-home native emitters/llvm
```

### Differential & Target Verification Scripts

Run the batched pure-Faber differential execution suite (`-O0` and `-O3` via
`faber build -t llvm` vs `clif` via `faber run` vs `emitters/isa`, plus
low-level LIR edge cases, `volatile` preservation at `-O3`, multithreaded
atomics, `EntryKind::Main` exit-code traps, CLI `--token-*` overrides, and
`PlatformC` C-interop ABI checks):

```sh
fsh --library-home native emitters/llvm/tests/verify.fab [--llvm-dir <bin-dir>] [--faber <path>]
```

Optional flags:

- `--llvm-dir <dir>` — override the LLVM 18+ `bin/` directory (`clang`,
  `llvm-as`, `opt`). Defaults to `$LLVM_HOME/bin`, Homebrew LLVM, or `PATH`.
- `--faber <path>` — override the `faber` CLI binary. Defaults to `$FABER_BIN`,
  `target/debug/faber`, `target/release/faber`, or `faber` on `PATH`.
- `--llvm-plugin <path>` / `--isa-plugin <path>` — reuse prebuilt
  `faber-emit-llvm` / `faber-emit-isa` binaries instead of compiling them once
  at startup.
- `--rt-archive <path>` — override the `libfaber_rt_clif-*.a` runtime archive
  (defaults to `$LLVM_RT_ARCHIVE` or the local `faber` cache).

Companion verification scripts under `emitters/llvm/tests/`:

- `oracle_diff.fab` — Optimizing-oracle differential runner comparing
  `llvm -O0`, `llvm -O3`, `clif` (`faber run`), host `emitters/isa`
  (`--opt none` and `--opt basic`), and optionally `emitters/wasm32`
  (`wasmtime`, when detected on `PATH`) and `radix-lir-oracle` (when
  available). Pre-compiles emitter plugins once in parallel and covers both
  shared fixtures (defaulting to `emitters/isa/tests/fixtures/`) and a built-in
  optimizer-sensitive regression suite (checked overflow/cold traps,
  `SDivFloor`/`SRemFloor` edge values, `FloatToSInt`/`FloatToUInt` rounding and
  traps, wrapping shifts across `i8`–`i128`, `volatile` non-elision under
  `-O3`, escaping stack slots, and `FaberFast` 2-value error propagation):

  ```sh
  fsh --library-home native emitters/llvm/tests/oracle_diff.fab [--fixtures <dir>] [--llvm-dir <bin-dir>] [--faber <path>]
  ```

  Supported flags: `--fixtures <dir>` (repeatable; overrides default
  `emitters/isa/tests/fixtures`), `--no-builtin`, `--llvm-dir <dir>`,
  `--faber <path>`, `--llvm-plugin <path>`, `--isa-plugin <path>`,
  `--wasm32-plugin <path>`, `--rt-archive <path>`, and `--lir-oracle <path>`.
- `verify_scalar.fab` — Phase 1 multi-triple scalar IR verification
  (`llvm-as` + `opt -passes=verify` across all 5 targets) and host `-O0`/`-O3`
  trap-capturing C harness.
- `verify_rt_v1.fab` — Phase 2 end-to-end verification against
  `libfaber_rt_clif.a` for full-LIR Faber programs, traps, atomics, and
  `PlatformC` ABI fixtures.
- `verify_longtail.fab` — Cross-target object, relocation, symbol-visibility,
  and disassembly checks for `riscv64-unknown-linux-gnu` and
  `x86_64-pc-windows-msvc`.
