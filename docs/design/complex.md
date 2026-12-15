# Complex Floating-Point Values (`complex<T>`, `cf32`, `cf64`)

This document specifies Faber's first-class scalar complex value type `complex<T>` (Latin `complexus<T>`) and its width sugars `cf32` (`complex<f32>`) and `cf64` (`complex<f64>`), composing with parameterized binary floats (`docs/design/parameterized-floats.md`).

## Surface and Component Contract

- **Type form**: `complex<T>` (Latin `complexus<T>`; locale-sealed per pack).
- **Width sugar**: `cf32` (`complex<f32>`) and `cf64` (`complex<f64>`). Both are locale-invariant and never take bracket shapes (`cf32[4]` is rejected with `PARSE040:complex_sugar_bracket_form`).
- **Admitted components**: Bare, signed IEEE binary floating-point types (`S = 1, M ≥ 1`): `f16`, `bf16`, `f32`, `f64`, and signed `float[E, M]` (`E ≥ 2, M ≥ 1`). Generic type parameters (`complex<T>`) and symbolic parameterized floats (`complex<float[E, M]>`) are accepted in generic signatures and validated upon specialization.
- **Refused components** (structured `SEM008` diagnostics):
  - Unsigned binary floats (`S = 0`, e.g. `complex<float[0, 4, 3]>`): `complex_component_unsigned_float`.
  - Exponent-only floats (`M = 0`, e.g. `complex<float[0, 8, 0]>`, `complex<float[1, 8, 0]>`): `complex_component_exponent_only_float`.
  - Policy/ranged float wrappers (`complex<trapping<f32>>`, `complex<saturating<f32, 0.0…1.0>>`): `complex_component_policy_float`.
  - Non-binary-float types (`i32`, `d64`, `bool`, `string`, `complex<cf32>`, etc.): `complex_component_not_binary_float`.

## Construction, Value Semantics, and Field Access

- **Braced constructor**: `cf32 { re ← a, im ← b }`, `complex<T> { re ← a, im ← b }`, copy-with-changes `cf32 { re ← a } from z` (Latin `ex z`), and zero value `cf32 {}` / `complex<T> {}` (`0.0 + 0.0i`). Missing `re`/`im` is `SEM004:complex_field_missing`; duplicate is `SEM011:complex_field_duplicate`; unknown field is `SEM004:complex_field_unknown`.
- **Imaginary glyph**: `b ⅈ` constructs `(0, b)` for a signed binary float; `z ⅈ` rotates a complex value to `(-z.im, z.re)`. Thus `a + b ⅈ` expresses a complex value. Invalid operands report `SEM011`.
- **Component fields**: `.re` and `.im` both have the component type `T`, are readable and mutable lvalues (`z.re ← ...`, `z.im ← ...`), and obey value-copy semantics (mutating a copy never mutates the original).
- **Formatting**: Displays as `a + bi` when `im ≥ 0` (including `-0.0` formatted at component width) and `a - |b|i` when `im < 0`, matching `f32` precision for narrow formats and `f64` precision for `f64`.

## Operations and Elementary Math

All arithmetic computes in `f64` with Smith-scaled division and rounds `(re, im)` to the component's `FloatFormat` at each operation:

- **Arithmetic** (same-width complex or real–complex operands in either order; mixed widths require explicit `↦`):
  - `+`, `-`, `*`, `/` (`÷`), unary `-`.
  - Division uses Smith's overflow-safe scaling (`|d| ≤ |c|` vs `|c| < |d|`).
- **Equality**:
  - Same-width exact: `≡`, `≢`, `=`, `!=` (componentwise IEEE equality).
  - Same- or mixed-width promoted exact: `≅`, `≇`.
  - Same- or mixed-width fuzzy: `≈`, `≉` (`|a - b| ≤ 1e-9 · max(|a|, |b|)` using Euclidean modulus).
- **Refused operators**: Ordering (`≺`, `≻`, `≤`, `≥` → `SEM011:complex_ordering_refused`), modulo (`%`), and bitwise operators (`SEM011:complex_operator_refused`).
- **Methods**:
  - `.conj() → complex<T>`: complex conjugate `(re, -im)`.
  - `.abs() → T`: Euclidean modulus `hypot(re, im)` rounded to `T`.
  - `.norm() → T`: Euclidean modulus alias of `.abs()` (`hypot(re, im)` rounded to `T`, consistent with `vector.norm()` and `tensor.norm()`), lowering to the same `MirComplexOp::Abs` operation.
  - `.exp() → complex<T>`: `e^re · (cos(im) + i sin(im))`.
  - `.ln() → complex<T>`: principal natural logarithm `ln(|z|) + i atan2(im, re)`.
  - `.sqrt() → complex<T>`: principal square root with branch cut along the negative real axis.
  - `.sin() → complex<T>`, `.cos() → complex<T>`: complex trigonometric functions.

## Conversions and Binary I/O (`via le|be`)

- **Scalar casts** (no `via` clause allowed; `SEM016:complex_via_not_allowed`):
  - `complex<A> ↦ complex<B>`: rounds both components to `B`.
  - `float ↦ complex<B>` (any binary float width): lifts `(x, 0.0)` and rounds to `B`.
- **Byte codecs** (explicit `via le` or `via be` required; `SEM016:complex_endian_hint_required`):
  - Admitted only for byte-aligned component formats (`total_bits ∈ {8, 16, 32, 64}`; non-byte-aligned formats fail with `SEM016:complex_endian_width_unsupported`).
  - Layout: packed `[re, im]` in contiguous component bytes (`2 * byte_width` bytes per element), each component encoded in its IEEE binary format in the specified byte order.
  - Scalar: `list<b8> ↔ complex<T> via le|be` (decode fails / triggers `⊥` recovery if byte count ≠ `2 * byte_width`).
  - List: `list<b8> ↔ list<complex<T>> via le|be` (decode fails / triggers `⊥` recovery if byte count is not a multiple of `2 * byte_width`).
  - Tensor: `list<b8> ↔ tensor<complex<T>, S> via le|be`; decode requires exactly `product(S) * 2 * byte_width` bytes, with run-time recovery on mismatch. Both the MIR runner and CLIF implement the codec for component widths of 8, 16, 32, and 64 bits.

## Target Support Matrix (Scalar Phase)

| Target | Status | Notes |
| --- | --- | --- |
| `clif` / `clif-jit` | Supported | Native runtime helpers (`faber-host-clif::complex`) with `ComplexCell` value semantics and exact `FloatFormat` rounding |
| `interpreter` (MIR) | Supported | Exact `radix_types::complex_math` evaluation, projections, and `via le|be` codecs |
| `faber` (formatter) | Supported | Preserves `cf32`/`cf64` short form, `complex<T>`/`complexus<T>` long form, and braced constructors |
| `fhir` | Supported | Schema v96 with strict `HirTypeForm` validation for `cf32`/`cf64` vs `complex<T>` |
| `fmir` | Supported | Artifact v15 preserving `MirProjection::ComplexPart`, `MirIntrinsic::Complex`, and `MirAggregateKind::Complex` |
| `rust`, `go`, `ts`, `python`, `swift`, `c`, `haskell`, `wasm`, `wgsl`, `sexp`, others | Refused | Structured `CODEGEN001:complex_type_target_unsupported_not_yet` via `radix_codegen_shared::reject_complex_type`; no silent widening or imaginary-part drop |

## Packed Storage and Native Interop ABI

The native interop layout contract for `complex<T>` is a contiguous two-component struct `{ T re; T im; }`:

- `re` at byte offset `0`, `im` at byte offset `sizeof(T)`
- size and stride `2 · sizeof(T)`
- alignment `alignof(T)` (compatible with C99 `_Complex`, Rust `#[repr(C)]`, Metal `float2`, cuFFT, and Accelerate vDSP)

`radix_mir_values::complex_abi` implements that carrier (`ComplexAbi<T>`, `ComplexAbiLayout`) and the per-component `[re, im]` endian byte codec (`encode_packed` / `decode_packed`); its tests pin the offsets, size, stride, and alignment and refuse component formats without a byte-aligned carrier.

- **Packed tensors (`DenseStorage::Complex`)**: Stores the contiguous `[re, im]` image as native little-endian component bytes in `AlignedBytes` across byte decodes, tensor creation/fills/materialization, lifts, and `list<complex<T>> ↦ tensor<complex<T>, S>` conversions.
- **Packed lists (`ComplexListCell` / `Value::ComplexList`)**: Stores the same contiguous `[re, im]` image across construction, scalar and range-window indexing, mutation, `append` / `added`, `first` / `last`, `remove_first` / `remove_last`, `reverse` / `invert`, `slice` / `take` / `take_last` / `drop`, `contains`, spread, keyed `sort`, iteration, map/ledger snapshots, dynamic extraction, `tensor_flatten`, and `list<complex<T>> ↔ tensor<complex<T>, S>` conversions (copying packed bytes directly when source and target formats agree). Direct unkeyed `sort` keeps its semantic ordering refusal.
- **Fallback and target boundaries**: Component formats without a byte-aligned native carrier (for example `float[4, 7]`) retain boxed list and tensor storage. On CLIF, complex tensor flattening (`list<complex<T>> ↔ tensor<complex<T>, S>`) supports byte-aligned component formats; tensor byte codecs require an 8-, 16-, 32-, or 64-bit component carrier. The remaining complex tensor operations stay tracked in prior work. Shaped elementwise lifts (`↠` / `↞`) and KIR/GPU kernels remain separate.
