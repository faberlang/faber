# Parameterized binary floats (`float[E, M]`, `float[S, E, M]`) and `.ldexp(k)`

Normative encoding, store-policy, and target-support contract for parameterized binary floating-point types and binary exponent scaling (operator ruling on `prior work`, amended 2026-11-28; covers `prior work`–`prior work`).

---

## 1. Surface syntax, bounds, and canonical aliases

Parameterized binary floats take either two or three static `size` extents:

- `float[E, M]` (`la`: `fractus[E, M]`): signed shorthand for `float[1, E, M]` (`1 + E + M` bits).
- `float[S, E, M]` (`la`: `fractus[S, E, M]`): explicit sign bit count `S ∈ {0, 1}` (`S + E + M` bits).
- There is no `unsigned float[E, M]` prefix.

### Static bounds

Every admitted format satisfies:

- `S ∈ {0, 1}`
- `E ∈ 1..=11`, with `E ≥ 2` whenever `M ≥ 1`
- `M ∈ 0..=52`
- `S + E + M ≤ 64` (every finite value fits losslessly in IEEE-754 `f64`)

Invalid forms fail with structured diagnostics:

| Condition | Code & issue |
| --- | --- |
| Extent count other than 2 or 3 | `PARSE040:param_float_arity` |
| Non-static extent expression | `SEM008:param_float_extent_not_static` |
| Extent out of bounds (`S ∉ {0,1}`, `E = 0`, `E > 11`, `M > 52`, `M ≥ 1 ∧ E < 2`, `S + E + M > 64`) | `SEM008:param_float_invalid_format` |
| `wrapping<float[...]>` | `SEM008:modular_word_unsigned_width_required` |
| Non-integer exponent in `x.ldexp(k)` | `SEM011:ldexp_exponent_must_be_integer` |

### Canonical aliases & generics

Built-in standard float markers unify identically with their parameterized forms:

| Standard marker | Parameterized identity | Total bits |
| --- | --- | --- |
| `f16` | `float[5, 10]` (`float[1, 5, 10]`) | 16 |
| `bf16` | `float[8, 7]` (`float[1, 8, 7]`) | 16 |
| `f32` | `float[8, 23]` (`float[1, 8, 23]`) | 32 |
| `f64` | `float[11, 52]` (`float[1, 11, 52]`) | 64 |

Extents participate in static `size` generics (`fn quantize<size E, size M>(f64 x) → float[E, M]`), producing `Type::SymbolicFloat { sign, exp, mant }` before specialization.

---

## 2. Bit-pattern encoding and rounding semantics

Let `bias = 2^(E - 1) - 1`, `max_exp = 2^E - 1`, and `emax = bias`. Every format is specified by `crates/radix-types/src/float_format.rs` (mirrored identically in `runtime/clif/src/param_float.rs` and exact rational literal folding in `crates/radix-types/src/exact_rational.rs`).

### 2.1 Uniform IEEE-754 formats (`M ≥ 1`, `E ≥ 2`)

Bit layout (MSB → LSB): `[sign: S bits][exp: E bits][mant: M bits]`.

| `exp` field | `mant` field | Value |
| --- | --- | --- |
| `0` | `0` | `(-1)^s · 0.0` (`+0.0` only when `S = 0`) |
| `0` | `≠ 0` | Subnormal `(-1)^s · mant · 2^(emin - M)` where `emin = 1 - bias` |
| `1 ..= 2^E - 2` | any | Normal `(-1)^s · (1 + mant / 2^M) · 2^(exp - bias)` |
| `2^E - 1` | `0` | `(-1)^s · ∞` (`+∞` only when `S = 0`) |
| `2^E - 1` | `≠ 0` | `NaN` (all `2^M - 1` signaling and quiet payload patterns preserved across `bN ↔ float[S, E, M]` bitcasts; narrowing a wider `f64` NaN whose high `M` payload bits are zero falls back to the canonical quiet bit `1 << (M - 1)`) |

Rounding and sign rules:
- Single-step round-to-nearest ties-to-even from exact rational literals or the `f64` carrier (no intermediate double rounding).
- Finite magnitudes that round to `exp = 2^E - 1` overflow to `±∞`.
- Unsigned formats (`S = 0`, `M ≥ 1`): strictly negative values (`x < 0.0`, `-∞`) encode to canonical `NaN`; `-0.0` normalizes to `+0.0`.
- `min_positive = 2^(1 - bias - M)` (smallest subnormal); `max_finite = (2 - 2^-M) · 2^emax`; `min_finite = -max_finite` (`S = 1`) or `0.0` (`S = 0`).

### 2.2 OCP exponent-only formats (`M = 0`, `E ≥ 1`)

Bit layout (MSB → LSB): `[sign: S bits][exp: E bits]`. No zero, no subnormals, and no infinity exist in this layout (`emin = -bias`, `emax = bias`, `min_positive = 2^(-bias)`, `max_finite = 2^emax`).

| `exp` field | Value |
| --- | --- |
| `0 ..= 2^E - 2` | `(-1)^s · 2^(exp - bias)` |
| `2^E - 1` | `NaN` |

For `S = 0, E = 8, M = 0` (`float[0, 8, 0]`), this is the exact 8-bit OCP Microscaling `UE8M0` format (`bias = 127`, `0x00 = 2^-127`, `0x7F = 1.0`, `0xFE = 2^127`, `0xFF = NaN`).

For `E = 1, M = 0` (`bias = 0`, `emax = 0`):
- `float[0, 1, 0]` (1 bit): `0` → `1.0`, `1` → `NaN`.
- `float[1, 1, 0]` (2 bits): `0b00` → `+1.0`, `0b10` → `-1.0`, `0b01` / `0b11` → `NaN`.

#### Domain limits applied before rounding (`M = 0`)

For non-NaN finite input `x`:
1. If `!signed && x < 0.0`, `x == 0.0`, or `!x.is_finite()` → `NaN`.
2. **Underflow strictly below `2^(-bias - 1)`** (`|x| < 2^(-bias - 1)`) → `NaN`.
3. **Overflow strictly past `2^emax`** (`|x| > 2^emax`) → `NaN`.
4. **Lower in-domain band `[2^(-bias - 1), 2^(-bias))`** → encodes to `exp = 0` (`(-1)^s · 2^(-bias)`).
5. **Interior `[2^(-bias), 2^emax]`**: for `2^p ≤ |x| < 2^(p + 1)`, round exponent `e_raw = p + bias` to nearest integer power of two against midpoint `1.5 · 2^p`, breaking ties to even `e_raw`.

Concrete boundary table:

| Format | Input `x` | Bare `encode`/`round` | `trapping<...>` | `saturating<...>` |
| --- | --- | --- | --- | --- |
| `float[0, 1, 0]` | `0.4999` (`< 0.5`) | `NaN` (`0b1`) | traps | `1.0` |
| `float[0, 1, 0]` | `0.5`, `0.625`, `1.0` | `1.0` (`0b0`) | `1.0` | `1.0` |
| `float[0, 1, 0]` | `1.25`, `2.0` (`> 1.0`) | `NaN` (`0b1`) | traps | `1.0` |
| `float[0, 8, 0]` (`UE8M0`) | `0.0`, `-1.0`, `0.999·2^-128` | `NaN` (`0xFF`) | traps | `2^-127` |
| `float[0, 8, 0]` (`UE8M0`) | `2^-128`, `1.25·2^-128` | `2^-127` (`0x00`) | `2^-127` | `2^-127` |
| `float[0, 8, 0]` (`UE8M0`) | `1.5` (odd `e_raw=127`) | `2.0` (`0x80`) | `2.0` | `2.0` |
| `float[0, 8, 0]` (`UE8M0`) | `3.0` (even `e_raw=128`) | `2.0` (`0x80`) | `2.0` | `2.0` |
| `float[0, 8, 0]` (`UE8M0`) | `1.25·2^127` (`> 2^127`) | `NaN` (`0xFF`) | traps | `2^127` |
| `float[4, 3]` | `240.0` (`0x77`) | `240.0` | `240.0` | `240.0` |
| `float[4, 3]` | `1000.0` | `+∞` (`0x78`) | traps | `240.0` (unranged and ranged) |
| `float[4, 3]` | `0x79` (`b8 → float[4, 3] → b8`) | `NaN` (`0x79` preserved) | traps | traps (NaN) |
| `float[2, 1]` | `0b0_00_1` .. `0b0_10_1` | `0.5, 1.0, 1.5, 2.0, 3.0` | finite | finite |

### 2.3 Distinction from finite-only FP8/FP4 encodings

`float[4, 3]` is **uniform IEEE-754** (`exp = 15` reserved for `±∞` and NaN, `max_finite = 240.0`), not OCP finite-only `E4M3FN` (`max_finite = 448.0`, single NaN `0x7F`, no infinity). Similarly, `float[2, 1]` reserves `exp = 3` for `±∞`/NaN (`max_finite = 3.0`), not finite-only `E2M1` (`max_finite = 6.0`). Radix does not invent an `e4m3fn` spelling: finite-only saturation on `float[4, 3]` is expressed by composing `saturating<float[4, 3], -240.0 … 240.0>` (or any custom interval), and exact foreign bit encodings remain explicit `b8` conversions in user libraries (`gradus`).

---

## 3. Store policies and range composition

- **Bare `float[S, E, M]`**: non-trapping IEEE/OCP rounding at every store (`M ≥ 1` keeps `±∞`/`NaN`; `S = 0` maps `< 0` to `NaN`; `M = 0` maps `0.0`/underflow/overflow to `NaN`).
- **`trapping<float[S, E, M]>`**: traps (exit 70) whenever the stored value is `NaN`, non-finite, overflows the format, is `< 0.0` on `S = 0`, or is `0.0` / underflows below `2^(-bias - 1)` on `M = 0`.
- **Unranged `saturating<float[S, E, M]>`**: identical to `saturating<float[S, E, M], min_finite … max_finite>` for every admitted `S, E, M`.
  - Finite overflow and `±∞` clamp to `max_finite`; finite underflow, `-∞`, and negatives on `S = 0` clamp to `min_finite`; signed `-0.0` stays `-0.0`.
  - `NaN` traps at the store or conversion (or fails at compile time for a constant NaN), matching ranged `saturating`.
  - Exponent-only `M = 0` clamps `0.0`, underflow, and finite/infinite overflow to `±[2^(-bias), 2^emax]`; that is its domain identity.
- **Ranged `trapping<W, lo … hi>` / `saturating<W, lo … hi>`** (and half-open `‥hi`): admitted across all `f16`, `bf16`, `f32`, `f64`, and `float[S, E, M]` widths.
  - `0` is admitted as an explicit range bound on `M = 0` formats (e.g. `trapping<float[8, 0], 0 … 128>`).
  - For half-open `‥hi`, `FloatFormat::next_below(hi)` returns the largest representable finite value strictly below `hi` (returning `decoded` directly when rounding already moved below `hi`, e.g., `float[4, 3].next_below(1.01) == 1.0`, `float[4, 3].next_below(1.0) == 0.9375`).
  - Ranged `saturating` traps on `NaN` (matching `ranged-float-saturating-nan-trap.fab`).
- **Bitcasts**: `bN ↔ float[S, E, M]` is admitted whenever `S + E + M == N ∈ {8, 16, 32, 64}` and preserves all bit patterns including signaling NaNs.

---

## 4. `.ldexp(k)` contract

`x.ldexp(k)` computes exact single-rounded `x · 2^k` in the receiver's float format:

- **Receivers**: scalar `Fractus` (any standard or parameterized float width) and elementwise lifted `Tensor`, `Vector`, and `Matrix` of floats.
- **Exponent `k`**: any fixed signed or unsigned integer width (`i8`–`i64`, `u8`–`u64`, `iK`/`uK`), either scalar or an equal-shape fixed-integer container on shaped receivers. Non-integer exponents fail with `SEM011:ldexp_exponent_must_be_integer`.
- **Semantics**: never rewritten to `x * exp2(k)` and never narrowed/wrapped from `i64`/`u64` to `i32`. Extreme positive exponents overflow (`±∞` for `M ≥ 1`, `NaN` for `M = 0`); extreme negative exponents underflow (`±0.0` for `M ≥ 1`, `NaN` for `M = 0`). Subnormal rounding performs a single round-to-nearest-even step.

---

## 5. Target and operation support matrix

Every entry below reflects the live implementation in this repository:

| Target / Backend | `f16` / `bf16` / `f32` / `f64` | Non-standard `float[S, E, M]` scalars & bitcasts | Packed `tensor<float[S, E, M]>` | Ranged `trapping`/`saturating` on `float[S, E, M]` | `.ldexp(k)` (scalar & lifted / kernel) |
| --- | --- | --- | --- | --- | --- |
| **CLIF (JIT & AOT)** (`radix-mir-clif`, `runtime/clif`, `faber`) | Native (`f32`/`f64`) + software rounding (`f16`/`bf16`) | **Software lowering** (`runtime/clif/src/param_float.rs` C-ABI helpers `__faber_clif_v1_param_float_*`) | **Software lowering** (`DenseStorage::PackedFloatWords` row-padded 32-bit words; JIT & AOT) | **Software lowering** (`ranged_float_clamp_upper` via `FloatFormat::next_below`) | **Software lowering** (host scalar/tensor/vector/matrix via `param_float::ldexp` + KIR CPU `radix-kir-clif` via clamped `libm` `ldexp`/`ldexpf`) |
| **MIR Interpreter** (`radix-mir-interpreter`, `radix-mir-values`) | Software (`f64` carrier) | **Software lowering** (`FloatFormat`) | **Software lowering** (`DenseStorage::PackedFloatWords`) | **Structured refusal** (`ranged float policy` not-yet in `capability.rs`, matching `Target::lowers_ranged_float`) | **Software lowering** (`FloatFormat::ldexp`, scalar & container) |
| **Metal (`radix-kir-msl`, Apple GPU)** | Native `half`/`bfloat`/`float` (kernels) | **Structured refusal** in kernel I/O (`nucleum_packed_tensor_write_unsupported` / scalar kernel types restricted to KIR scalars `f16`/`bf16`/`f32`) | **Structured refusal** (host packs/unpacks; non-native float kernel buffers not lowered yet) | **Structured refusal** (`SEM008:nucleum_ranged_policy_not_built`) | **Native** (`metal::ldexp(x, int(clamp(k, -4096, 4096)))` for `f32`/`f64`, verified on local Apple M5 Max) |
| **CUDA (`sm_120`, `radix-kir-ptx`)** | Native `f16`/`bf16`/`f32`/`f64` (kernels) | **Structured refusal** in kernel signatures (KIR scalar types remain `f16`/`bf16`/`f32`/`f64`; host CLIF lowers `float[S, E, M]` around kernels) | **Structured refusal** (kernel buffers use native KIR scalar layouts) | **Structured refusal** (`SEM008:nucleum_ranged_policy_not_built`) | **Software lowering (native PTX, zero libdevice)** — branchless 3-step normal power-of-two `mul.rn` (`emin + M + 1` safe negative step, single-rounded for `f32` and `f64`) |
| **LLVM / ROCm (`radix-kir-llvm`)** | Native IR floats | **Structured refusal** in kernel signatures | **Structured refusal** | **Structured refusal** (`SEM008:nucleum_ranged_policy_not_built`) | **Native intrinsic** (`__nv_ldexpf`/`__nv_ldexp` for NVPTX, `__ocml_ldexp_f32`/`__ocml_ldexp_f64` for AMDGPU, clamped `i32`) |
| **WGSL (`radix-mir-wgsl`)** | Native `f32` (+ `f16`/`bf16` I/O helpers) | **Structured refusal** (`param_float_width_target_unsupported_not_yet`) | **Structured refusal** (`param_float_width_target_unsupported_not_yet`) | **Structured refusal** (`ranged_policy_target_unsupported_not_yet`) | **Software lowering** (`kir_ldexp_f32` 3-step normal power-of-two multiply avoiding WGSL `ldexp`'s indeterminate out-of-range domain; `f32` with `i32`/`u32` exponent; non-`f32` refused `wgsl_not_yet`) |
| **Faber / FHIR / FMIR** (`radix-hir-faber`, `radix-hir-fhir`, `radix-mir-fmir`) | Preserved | **Native preservation** (locale-aware formatting, FHIR schema v95, FMIR v14) | **Native preservation** | **Native preservation** | **Native preservation** |
| **Source / other MIR emitters** (`Go`, `Rust`, `TS`, `Python`, `Swift`, `C`, `Haskell`, `Odin`, `Pascal`, `Cobol`, `Fortran`, `WASM`, `EVM`, `Sexp`, `Basic`) | Existing backend support | **Structured refusal** (`param_float_width_target_unsupported_not_yet` via `radix-codegen-shared::reject_param_float_type`) | **Structured refusal** (`param_float_width_target_unsupported_not_yet`) | **Structured refusal** (`param_float_width_target_unsupported_not_yet` / `ranged_policy_target_unsupported_not_yet`) | Existing targets lower standard float `ldexp` only where admitted; parameterized floats refused upfront |

---

## 6. Verification evidence

- Unit proofs: `crates/radix-types/src/float_format_test.rs` (exhaustive 65,536-pattern `f16` & `bf16` round trips, exhaustive 256-pattern `float[4, 3]` including signaling NaN `0x79`, `float[0, 1, 0]` / `float[1, 1, 0]` / `UE8M0` domain-before-rounding and `ExactRational` parity, `next_below`, `ldexp`), `runtime/clif/src/param_float_test.rs`, `crates/radix-mir-values/src/packed_words_test.rs`, `crates/radix-codegen-shared/src/param_float_gate_test.rs`, `crates/radix-kir-ptx/src/carrier_test.rs`, `crates/radix-kir-msl/src/kir_test.rs`, `crates/radix-mir-wgsl/src/kir_test.rs`.
- End-to-end corpus proofs: `corpus/behavior/param-float/*` (10 cases), `corpus/behavior/ldexp/*` (4 cases), `corpus/reference/type/param-float/param-float.fab` across `clif`, `clif-jit`, `roundtrip`, and `interpreter`.
- Local GPU hardware proof: `faber run --device metal corpus/behavior/ldexp/kernel-ldexp/main.fab` verified on Apple M5 Max.
