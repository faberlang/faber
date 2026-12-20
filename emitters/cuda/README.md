# `faber-emit-cuda`

Pure-Faber external emitter plugin targeting NVIDIA CUDA **PTX 7.8 (`sm_80`)** directly from physical-v1 KIR (`+++ sexp kir`), built hermetically with `faber build --target clif` and Norma stdlib (no LLVM, no CUDA toolkit, no Rust, and no Charon required at build or runtime).

## Usage

```sh
# Print protocol v1 capabilities and nvptx-sm80 target descriptor JSON
faber-emit-cuda capabilities
faber-emit-cuda --capabilities

# Emit PTX from a file or stdin
faber-emit-cuda emit path/to/program.kir
faber-emit-cuda emit - < path/to/program.kir

# Emit to a file, include KIR comments, or wrap output in JSON
faber-emit-cuda emit path/to/program.kir -o out.ptx
faber-emit-cuda emit path/to/program.kir --kir
faber-emit-cuda emit path/to/program.kir --json
```

## Target Coverage (`nvptx-sm80`)

- **Core:** PTX 7.8, `sm_80`, 64-bit addressing, vector `v2`/`v4` loads/stores, natural alignment, constants block layout, record scalar parameters, constant and mutable private arrays.
- **Arithmetic & control flow:** `i8`–`i64`, `u8`–`u64`, `f16`, `bf16`, `f32`, `f64`, floor div/rem, wrapping ops, shifts, mixed comparisons, `Select`, `If`/`Else`, counted `For` loops, `Loop`/`Break`, `Return`.
- **Memory & concurrency:** global/shared/local addressing (`mad.wide.u32` when range-proven, else `mad.lo`), `bar.sync`, `membar`, shared/device atomics, trapping/saturating narrow stores, fault record emission, signed-64 overflow detection.
- **Packed, dot, & tensor cores:** packed loads, SWAR/dp4a integer dot, `f16`/`bf16` bit conversions, `Dot`, and MMA `m16n8k{8,16,32,64}` fragments (`tf32`, `f16`, `bf16`, `i8`, `u8`, `i4`, `u4`).
- **Math & decimal:** parameterized `f32` and `f64` transcendental expansions + `sincos` pairing, `fmod`, `ldexp`, and `decimal128` PTX runtime library.
- **Explicit refusals:** non-`nvptx-sm80` targets, `Scan` statements, relaxed fences, `decimal128` private arrays, unsupported `f64` transcendentals (e.g. `tanh`), missing `+++ sexp kir` sections, and malformed S-expressions.

## Verification

```sh
FABER_EMIT_CUDA_BIN=/path/to/faber-emit-cuda python3 emitters/cuda/tests/verify.py
```

`tests/charon-inventory.json` records the real Charon `0.1.343` extraction measurements and `charon-import` intake results from the KIR Emitter Pilot 1 evaluation alongside the 21 Norma-adapted pure-Faber source modules under `src/`.

## License

Dual-licensed under either **MIT** or **Apache-2.0**, at your option, matching the repository licensing terms.
