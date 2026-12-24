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
