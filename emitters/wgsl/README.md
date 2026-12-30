# `faber-emit-wgsl`

Pure-Faber external emitter plugin for [Faber](https://github.com/faberlang/faber) that consumes canonical `+++ sexp hir` (schema `169`) documents and emits standards-compliant WebGPU Shading Language (`.wgsl`) modules.

## Building

```bash
faber check --lower --deny-warnings wgsl/src/main.fab
faber build --target clif wgsl/src/main.fab -o build-wgsl
```

Place `faber-emit-wgsl` on `PATH` and verify discovery:

```bash
faber targets | grep wgsl
faber emit --target wgsl path/to/shader.fab
faber emit --target wgsl-text path/to/shader.fab
```

## Supported Subset & Fail-Closed Guarantees

- Scalar types: `i32`, `u32`, `f32`, `bool`, and `void`.
- User-defined `struct` (`class`) records, module constants, functions, conditionals, guarded `for` loops, and counted `for range` loops.
- Entry block emitted as `@compute @workgroup_size(1) fn main()`.
- **Fail-closed on unsupported GPU constructs**: 64-bit integers (`int`, `i64`, `u64`), 64-bit floats (`float`, `f64`), strings, dynamic lists, host I/O, and async constructs fail closed with a structured JSON refusal on stderr and exit code `2`.

## Testing

Run the full verification suite (including HIR plugin checks when paired with a matching schema-169 compiler; HIR schema sync is tracked separately in `#3323`):

```bash
python3 emitters/wgsl/tests/verify.py
```

Regenerate or check the compiler-produced WGSL-target KIR lane fixtures (`tests/fixtures/kir/`) without sibling checkouts or browser hardware:

```bash
fsh --library-home native emitters/wgsl/tests/generate_kir_fixtures.fab --write
fsh --library-home native emitters/wgsl/tests/generate_kir_fixtures.fab --check
faber test --library-home native emitters/wgsl/tests/generate_kir_fixtures.fab
python3 emitters/wgsl/tests/verify.py --kir-only
```

When `naga` (from `naga-cli`) is installed on `PATH`, `verify.py` validates every emitted `.wgsl` module with `naga`.
