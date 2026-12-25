# LIR-to-LLVM IR lowering contract

Status: normative design contract for Phase 0 (`emitters/llvm`, #2386 / #2393).

Ground truth for the input representation is `crates/radix-lir/src/{lib,types,ir,program,semantics,validate,capability,target,sexp}.rs` and its pure-Faber mirror in `native/norma/src/lir/{types,ir,program,validate}.fab`. Wire encoding is documented in [`lir-wire-v1.md`](lir-wire-v1.md). Plugin handshake and refusal envelopes follow `native/norma/src/emitter/protocol.fab`. Runtime linkage reuses `runtime/clif/src/rt_v1.rs` and `crates/faber/src/package/clif_build.rs`.

## 1. Architecture and boundaries

### 1.1 Pipeline placement

`emitters/llvm` (`faber-emit-llvm`) is a direct sibling consumer of canonical LIR alongside `emitters/isa`:

```text
HIR → MIR → LIR (+++ sexp lir) ─┬─→ emitters/isa  (norma:lir → native machine code)
                                └─→ emitters/llvm (norma:lir → LLVM 18+ textual .ll)
```

`emitters/llvm` **never** sits beneath `emitters/isa`, never imports `emitters/isa` modules, and never depends on any Rust crate at emission time. It consumes validated schema-1 LIR directly through `norma:lir` (`decode` + `validate`).

Both wire envelopes emitted by `crates/radix-lir/src/sexp.rs` are accepted:

- Canonical versioned envelope: `(lir (format 1) (requires (...)) ...)`
- Legacy schema envelope: `(lir (schema 1) ...)`

Any other envelope version, legacy `(target ...)` field, malformed syntax, or validation error fails closed before emission begins (§6).

### 1.2 Minimum LLVM version and default artifact

- **Minimum version:** **LLVM 18+**. Emitted IR uses **opaque pointers (`ptr`) exclusively**. Legacy typed-pointer syntax (`i8*`, `i64*`, `%T*`, `getelementptr inbounds %T, %T*`, `bitcast ... to i8*`) is **forbidden**.
- **Default `emit` output:** Textual LLVM IR (`.ll`, `output_extension: "ll"` in the plugin capability descriptor). Emitting `.ll` requires **zero host LLVM toolchain**, so `faber emit -t llvm` and public emitter checks run in any environment.
- **Compiled artifacts:** Object (`.o` / `.obj`), bitcode (`.bc`), and assembly (`.s`) emission are explicit flags / Phase 3 build routes invoking external LLVM tools (`llc`, `opt`, or `clang`). They never become implicit dependencies of `emit`.
- **CLI routing & manifest contract:** Opt-in `faber emit -t llvm`, `faber emit -t llvm --asm`, `faber build -t llvm`, `[target.llvm]` schema/precedence, and fail-closed refusal handling are specified in [`llvm-cli-integration.md`](llvm-cli-integration.md).
- **Zero runtime fork:** External `faber-rt-v1` imports and entry adapters (`__faber_program_entry_v1`) link directly against the existing `libfaber_rt_clif.a` / `faber_rt_clif.lib` archive via `crates/faber/src/package/clif_build.rs` (`ISA_ENTRY_TRAMPOLINE_C` / `ISA_NO_ENTRY_TRAMPOLINE_C`).

### 1.3 Module header and target profile

Canonical LIR is target-free (`CANONICAL_PTR_BYTES = 8`, little-endian). A textual `.ll` module begins with:

```llvm
; ModuleID = "<program.name>"
source_filename = "<program.name>"
target datalayout = "<profile.datalayout>"   ; omitted only when emitting target-neutral preview
target triple = "<profile.triple>"           ; selected by target profile, never hard-coded host path
```

Target profiles in `crates/radix-lir/src/target.rs`:

| `TargetId` | `ptr_bytes` | Endian | Stack align | Supported by `emitters/llvm` |
| --- | --- | --- | --- | --- |
| `aarch64-apple-darwin` | 8 | Little | 16 | Yes (LP64 / AAPCS64) |
| `aarch64-unknown-linux-gnu` | 8 | Little | 16 | Yes (LP64 / AAPCS64) |
| `riscv64-unknown-linux-gnu` | 8 | Little | 16 | Yes (LP64 / LP64D) |
| `x86_64-unknown-linux-gnu` | 8 | Little | 16 | Yes (LP64 / SysV AMD64) |
| `x86_64-pc-windows-msvc` | 8 | Little | 16 | Yes (LLP64 / Win64 COFF) |
| `clif-host` | 8 | Little | 16 | Resolves to host 64-bit triple or refuses |
| `wasm32` | 4 | Little | 16 | **Refused** (`llvm_narrow_ptr_unsupported`) |

Because canonical LIR specifies 8-byte pointers (`PtrAdd` offsets are `i64`, `Bitcast` on `ptr` is `ptr <-> i64`), `emitters/llvm` refuses 4-byte pointer narrowing profiles rather than silently truncating addresses.

### 1.4 Required runtime & intrinsic declarations

Emit `declare` statements lazily (or deterministically in sorted order) for every referenced LLVM intrinsic and runtime helper. All LLVM IR symbols are **unprefixed** — the Mach-O leading underscore is inserted by LLVM's backend, never written into `.ll`.

## 2. Types and constants

### 2.1 All 9 `Ty` variants

Every `Ty` variant from `crates/radix-lir/src/types.rs` maps bijectively to one LLVM 18+ type:

| LIR `Ty` | Wire symbol | Canonical size | LLVM 18+ type | Feature gate (`capability.rs`) |
| --- | --- | --- | --- | --- |
| `Ty::I8` | `i8` | 1 byte | `i8` | — |
| `Ty::I16` | `i16` | 2 bytes | `i16` | — |
| `Ty::I32` | `i32` | 4 bytes | `i32` | — |
| `Ty::I64` | `i64` | 8 bytes | `i64` | `int-64` |
| `Ty::I128` | `i128` | 16 bytes | `i128` | `i128-arith` |
| `Ty::F32` | `f32` | 4 bytes | `float` | `float-32` |
| `Ty::F64` | `f64` | 8 bytes | `double` | `float-64` |
| `Ty::Ptr` | `ptr` | 8 bytes | `ptr` (addrspace 0) | — |
| `Ty::V128(LaneTy::I8)` | `v128.i8` | 16 bytes | `<16 x i8>` | `simd-128` |
| `Ty::V128(LaneTy::I16)` | `v128.i16` | 16 bytes | `<8 x i16>` | `simd-128` |
| `Ty::V128(LaneTy::I32)` | `v128.i32` | 16 bytes | `<4 x i32>` | `simd-128` |
| `Ty::V128(LaneTy::I64)` | `v128.i64` | 16 bytes | `<2 x i64>` | `simd-128` |
| `Ty::V128(LaneTy::F32)` | `v128.f32` | 16 bytes | `<4 x float>` | `simd-128` |
| `Ty::V128(LaneTy::F64)` | `v128.f64` | 16 bytes | `<2 x double>` | `simd-128` |

LIR carries no aggregate value types in SSA; structs, unions, and optionals are lowered to scalars and `StackSlot`s before entering LIR. LLVM aggregate types `{ T0, T1 }` appear **only** as internal ABI carriers for `IntBinOvf` results, `cmpxchg` results, and 2-value `CallConv::FaberFast` returns.

**`V128` schema-1 operation surface** (`crates/radix-lir/src/validate.rs`, `crates/radix-lir/src/semantics.rs`, `native/norma/src/lir/validate.fab`):

- **Admitted operations:** `Op::Load` (natural `align 16`, `Unaligned` → `1`, `Bytes(n)` → `n`, optional `volatile`), `Op::Store` (same alignment and `volatile` rules), and `Op::Select` (scalar `i8` condition lowered as `icmp ne i8 %cond, 0` + whole-vector `select i1 %c, <vec> %when_true, <vec> %when_false`, **not** a per-lane mask select). `V128` values also pass through block params / `phi`, `Call`/`CallImport`/`CallIndirect`, `Return` (including 2-value `{ <vec>, <vec> }` under `FaberFast`), and 16-byte aligned `StackSlot`s.
- **Not admitted in schema 1:** `Op::Const` (no `Constant::V128` variant), `Op::IntBin`, `Op::IntBinOvf`, `Op::IntBinSat`, `Op::Bit`, `Op::BitNot`, `Op::FloatBin`, `Op::Fma`, `Op::Cmp`, `Op::Atomic`, and `Op::Convert` (including `ConvertOp::Bitcast`: neither `v128.<lane1> <-> v128.<lane2>` nor `v128 <-> i128` is permitted; `Bitcast` admits only `f32<->i32`, `f64<->i64`, and `ptr<->i64`). `Scalar::V128` in `semantics.rs` carries raw 16-byte payloads for oracle byte conversion only.

### 2.2 All 8 `Constant` variants

| LIR `Constant` | LLVM 18+ literal / materialization | Notes |
| --- | --- | --- |
| `Constant::I8(v)` | `i8 <signed_decimal>` | Signed decimal (e.g. `i8 -128` .. `i8 127`) |
| `Constant::I16(v)` | `i16 <signed_decimal>` | Signed decimal |
| `Constant::I32(v)` | `i32 <signed_decimal>` | Signed decimal |
| `Constant::I64(v)` | `i64 <signed_decimal>` | Signed decimal |
| `Constant::I128(v)` | `i128 <signed_decimal>` | Signed decimal (full 128-bit range) |
| `Constant::F32(v)` | `float 0x<f64_hex>` or `bitcast i32 <bits> to float` | LLVM IR hex literals encode IEEE-754 **binary64** bit patterns even for `float`; use `0x<f64_bits_of_f64_from_f32>` for finite values and `±0.0`, or `bitcast i32 <bits> to float` for non-canonical NaN payloads and signaling NaNs. |
| `Constant::F64(v)` | `double 0x<16_uppercase_hex_digits>` | Exact IEEE-754 binary64 bit pattern; preserves `-0.0`, `+inf`, `-inf`, and NaN sign/payload bits without decimal rounding drift. |
| `Constant::NullPtr` | `ptr null` | Canonical zero address |

Note on `Op::Const(c)`: because LLVM SSA has no standalone move instruction for constants, the emitter either records the literal directly in its SSA value table for operand substitution or materializes it uniformly without altering semantics.

## 3. Operations (all 24 `Op` variants)

All numeric rules below are pinned directly to `crates/radix-lir/src/semantics.rs`. Optimization flags that alter observable results (`nsw`, `nuw`, `exact`, `inbounds`, `fast`, `nnan`, `ninf`, `nsz`, `contract`) are **forbidden** unless a future pass proves the precondition statically.

### 3.1 `Const(Constant)`

See §2.2. Produces 1 result of `c.ty()`.

### 3.2 `IntBin { op, lhs, rhs }`

Matches `eval_int_bin` (`semantics.rs:172-181`). All integer operations wrap modulo $2^W$ (never `nsw`/`nuw`).

| `IntBinOp` | LLVM 18+ lowering | Trap / fixup semantics |
| --- | --- | --- |
| `Add` | `%r = add T %l, %r` | Wraps (`wrapping_add`). No `nsw`/`nuw`. |
| `Sub` | `%r = sub T %l, %r` | Wraps (`wrapping_sub`). No `nsw`/`nuw`. |
| `Mul` | `%r = mul T %l, %r` | Wraps (`wrapping_mul`). No `nsw`/`nuw`. |
| `UDiv` | Guard `%rhs == 0` → cold trap `div-by-zero`; else `%r = udiv T %l, %r` | Never execute LLVM `udiv` with `rhs == 0` (UB). |
| `URem` | Guard `%rhs == 0` → cold trap `div-by-zero`; else `%r = urem T %l, %r` | Never execute LLVM `urem` with `rhs == 0` (UB). |
| `SDivFloor` | Guard 1: `%rhs == 0` → cold trap `div-by-zero`. Guard 2: `%lhs == MIN && %rhs == -1` → cold trap `store-overflow`. Else truncating `sdiv`/`srem` + flooring fixup (below). | Matches `sdiv_floor_i128` (`semantics.rs:94-108`). |
| `SRemFloor` | Guard 1: `%rhs == 0` → cold trap `div-by-zero`. Guard 2: `%lhs == MIN && %rhs == -1` → yield `0` (**no trap**). Else truncating `srem` + flooring fixup (below). | Matches `srem_floor_i128` (`semantics.rs:110-123`). |

#### Exact `SDivFloor` / `SRemFloor` sequence

LLVM `sdiv` and `srem` truncate toward zero and exhibit **immediate UB** on `rhs == 0` or `lhs == INT_MIN && rhs == -1`. After guarding both cases (note the asymmetry: `SDivFloor(MIN, -1)` traps with `TrapKind::StoreOverflow`, whereas `SRemFloor(MIN, -1)` returns `0` without trapping):

```llvm
; SDivFloor(T %l, T %r) — after %r != 0 and !(%l == MIN && %r == -1) checks:
%q    = sdiv T %l, %r
%rem  = srem T %l, %r
%rnz  = icmp ne  T %rem, 0
%rneg = icmp slt T %rem, 0
%bneg = icmp slt T %r,   0
%diff = xor  i1 %rneg, %bneg
%fix  = and  i1 %rnz, %diff
%qdec = sub  T %q, 1
%res  = select i1 %fix, T %qdec, T %q
```

```llvm
; SRemFloor(T %l, T %r) — after %r != 0 and (%l == MIN && %r == -1 -> 0) checks:
%rem  = srem T %l, %r
%rnz  = icmp ne  T %rem, 0
%rneg = icmp slt T %rem, 0
%bneg = icmp slt T %r,   0
%diff = xor  i1 %rneg, %bneg
%fix  = and  i1 %rnz, %diff
%radd = add  T %rem, %r
%res  = select i1 %fix, T %radd, T %rem
```

Sign check examples (all match `semantics.rs`):

| `lhs`, `rhs` | `sdiv` / `srem` | `fix` | `SDivFloor` | `SRemFloor` |
| --- | --- | --- | --- | --- |
| `-7, 3` | `-2, -1` | `true` | `-3` | `2` |
| `7, -3` | `-2, 1` | `true` | `-3` | `-2` |
| `-7, -3` | `2, -1` | `false` | `2` | `-1` |
| `-6, 3` | `-2, 0` | `false` | `-2` | `0` |
| `MIN, -1` | UB (guarded) | — | Trap `store-overflow` | `0` |
| `x, 0` | UB (guarded) | — | Trap `div-by-zero` | Trap `div-by-zero` |

### 3.3 `IntBinOvf { op, lhs, rhs }`

Matches `eval_int_ovf` (`semantics.rs:210-219`). Produces 2 results `(wrapped_val: T, overflowed: i8)`.

| `IntOvfOp` | LLVM 18+ intrinsic |
| --- | --- |
| `SAddOvf` | `@llvm.sadd.with.overflow.<T>(T %l, T %r)` |
| `SSubOvf` | `@llvm.ssub.with.overflow.<T>(T %l, T %r)` |
| `SMulOvf` | `@llvm.smul.with.overflow.<T>(T %l, T %r)` |
| `UAddOvf` | `@llvm.uadd.with.overflow.<T>(T %l, T %r)` |
| `USubOvf` | `@llvm.usub.with.overflow.<T>(T %l, T %r)` |
| `UMulOvf` | `@llvm.umul.with.overflow.<T>(T %l, T %r)` |

`<T>` is `i8`, `i16`, `i32`, `i64`, or `i128` (`smul.ovf`/`umul.ovf` on `i64`/`i128` report feature `mul-ovf-64`).

```llvm
%pair = call { T, i1 } @llvm.sadd.with.overflow.T(T %l, T %r)
%val  = extractvalue { T, i1 } %pair, 0
%ovf1 = extractvalue { T, i1 } %pair, 1
%ovf  = zext i1 %ovf1 to i8
```

#### `BlockHint::Cold` branch weights (`!prof`)

LLVM basic blocks do not carry a `cold` attribute. When a `Branch` terminator jumps to one `BlockHint::Cold` target and one `BlockHint::Normal` target (the canonical pattern produced by `IntBinOvf` hot/cold splits and emitted trap guards), attach `!prof` branch-weight metadata:

```llvm
br i1 %cond, label %bb_cold, label %bb_hot, !prof !0
; ...
!0 = !{!"branch_weights", i32 1, i32 2000}
```

(Swap weights to `i32 2000, i32 1` when `then` is `Normal` and `else` is `Cold`.) For `Switch`, assign weight `1` to each `Cold` arm and `2000` to each `Normal` arm when at least one arm is `Cold` and at least one is `Normal`. Omit `!prof` when all targets share the same `BlockHint`. `BlockHint` remains purely advisory; omitting or tuning weights never alters observable semantics.

### 3.4 `IntBinSat { op, lhs, rhs }`

Matches `eval_int_sat` (`semantics.rs:243-252`). Gated by `Feature::SaturatingArith`.

| `IntSatOp` | LLVM 18+ intrinsic |
| --- | --- |
| `SAddSat` | `call T @llvm.sadd.sat.<T>(T %l, T %r)` |
| `SSubSat` | `call T @llvm.ssub.sat.<T>(T %l, T %r)` |
| `UAddSat` | `call T @llvm.uadd.sat.<T>(T %l, T %r)` |
| `USubSat` | `call T @llvm.usub.sat.<T>(T %l, T %r)` |

### 3.5 `FloatBin { op, lhs, rhs }`

Matches `eval_float_bin` (`semantics.rs:258-274`). Strict IEEE-754 arithmetic with **zero fast-math flags**:

| `FloatBinOp` | LLVM 18+ instruction |
| --- | --- |
| `Add` | `fadd <F> %l, %r` |
| `Sub` | `fsub <F> %l, %r` |
| `Mul` | `fmul <F> %l, %r` |
| `Div` | `fdiv <F> %l, %r` |

`<F>` is `float` (`Ty::F32`) or `double` (`Ty::F64`).

### 3.6 `Fma { a, b, c }`

Explicit single-rounding IEEE-754 fused multiply-add $a \cdot b + c$. Gated by `Feature::Fma`.

```llvm
%res = call <F> @llvm.fma.<f32|f64>(<F> %a, <F> %b, <F> %c)
```

Never split into separate `fmul` + `fadd`.

### 3.7 `Bit { op, lhs, rhs }`

Matches `eval_bit` (`semantics.rs:296-305`).

| `BitOp` | LLVM 18+ lowering |
| --- | --- |
| `And` | `and T %l, %r` |
| `Or` | `or T %l, %r` |
| `Xor` | `xor T %l, %r` |
| `Shl` | `shl T %l, <c mod W>` (decimal constant `%r`); else `%m = and T %r, <W-1>` then `shl T %l, %m` |
| `LShr` | `lshr T %l, <c mod W>` (decimal constant `%r`); else `%m = and T %r, <W-1>` then `lshr T %l, %m` |
| `AShr` | `ashr T %l, <c mod W>` (decimal constant `%r`); else `%m = and T %r, <W-1>` then `ashr T %l, %m` |

> **Semantic law (`semantics.rs:276-290`):** `eval_bit_width!` uses Rust `wrapping_shl` / `wrapping_shr`, which masks the shift distance modulo the operand bit width $W \in \{8, 16, 32, 64, 128\}$. In LLVM IR, `shl`/`lshr`/`ashr` produce `poison` whenever `%r u>= W`. Decimal constant shift counts (including negative or $\ge W$ counts, reduced modulo $W$ into $0 \dots W-1$) are folded at emit time in `emitters/llvm/src/ops_int.fab` (`fold_shift_imm`), emitting the shift directly with no `and` instruction; runtime (and non-decimal) shift operands still emit `and T %r, <W-1>` before shifting, and target selectors eliminate that mask automatically when the instruction set already masks shifts.

### 3.8 `BitNot(val)`

```llvm
%res = xor T %val, -1
```

### 3.9 `Cmp { op, lhs, rhs }`

Matches `eval_cmp` (`semantics.rs:311-356`). Always yields `i8` (`0` or `1`) via `zext i1 %c to i8`.

| `CmpOp` | Operand types | LLVM 18+ predicate | Note |
| --- | --- | --- | --- |
| `Eq` | int, `ptr` | `icmp eq` | — |
| `Ne` | int, `ptr` | `icmp ne` | — |
| `SLt` | int | `icmp slt` | — |
| `SLe` | int | `icmp sle` | — |
| `SGt` | int | `icmp sgt` | — |
| `SGe` | int | `icmp sge` | — |
| `SLt` / `SLe` / `SGt` / `SGe` | **`ptr`** | **`icmp ult` / `ule` / `ugt` / `uge`** | `semantics.rs:344-350` widens `Scalar::Ptr(u64)` via `i128::from(u64)`, so pointer comparisons are always non-negative (unsigned 64-bit order), even under signed predicates. |
| `ULt` | int, `ptr` | `icmp ult` | — |
| `ULe` | int, `ptr` | `icmp ule` | — |
| `UGt` | int, `ptr` | `icmp ugt` | — |
| `UGe` | int, `ptr` | `icmp uge` | — |
| `FEq` | `float`, `double` | `fcmp oeq` | Ordered (`NaN == NaN` is `0`) |
| `FNe` | `float`, `double` | **`fcmp une`** | **Unordered** (`NaN != NaN` and `NaN != x` are `1`, matching Rust `a != b` in `semantics.rs:378`) |
| `FLt` | `float`, `double` | `fcmp olt` | Ordered (`NaN < x` is `0`) |
| `FLe` | `float`, `double` | `fcmp ole` | Ordered (`NaN <= x` is `0`) |
| `FGt` | `float`, `double` | `fcmp ogt` | Ordered (`NaN > x` is `0`) |
| `FGe` | `float`, `double` | `fcmp oge` | Ordered (`NaN >= x` is `0`) |

### 3.10 `Select { cond, when_true, when_false }`

```llvm
%c   = icmp ne i8 %cond, 0
%res = select i1 %c, T %when_true, T %when_false
```

### 3.11 `Convert { op, src, dst }`

Matches `eval_convert` (`semantics.rs:443-561`).

| `ConvertOp` | Legal `(src, dst)` | LLVM 18+ lowering |
| --- | --- | --- |
| `SExt` | int → wider int | `sext Tsrc %src to Tdst` |
| `ZExt` | int → wider int | `zext Tsrc %src to Tdst` |
| `Trunc` | int → narrower int | `trunc Tsrc %src to Tdst` |
| `SIntToFloat` | int → `float`/`double` | `sitofp Tsrc %src to Fdst` |
| `UIntToFloat` | int → `float`/`double` | `uitofp Tsrc %src to Fdst` |
| `FloatPromote` | `f32` → `f64` | `fpext float %src to double` |
| `FloatDemote` | `f64` → `f32` | `fptrunc double %src to float` |
| `Bitcast` | `f32 <-> i32`, `f64 <-> i64` | `bitcast Tsrc %src to Tdst` |
| `Bitcast` | `ptr` → `i64` | **`ptrtoint ptr %src to i64`** (`bitcast` between `ptr` and `i64` is illegal in LLVM IR) |
| `Bitcast` | `i64` → `ptr` | **`inttoptr i64 %src to ptr`** (`bitcast` between `i64` and `ptr` is illegal in LLVM IR) |
| `FloatToSInt(mode)` | `f32`/`f64` → int | Guarded rounding + range check + `fptosi` (below) |
| `FloatToUInt(mode)` | `f32`/`f64` → int | Guarded rounding + range check + `fptoui` (below) |

#### Guarded `FloatToSInt` / `FloatToUInt` (all 4 `RoundingMode` variants)

In LLVM IR, `fptosi` / `fptoui` yield **`poison`** on NaN, infinity, or out-of-range values. In `semantics.rs:474-539`, those inputs **must trap** with `TrapKind::ConversionFailed` (never saturate, so `@llvm.fptosi.sat` / `@llvm.fptoui.sat` must **not** be used).

1. **Promote to `double`:** if `src` is `float`, `%f = fpext float %src to double`; else `%f = %src`. Matches `semantics.rs:475-479,511-515`, which rounds in `f64` for both `F32` and `F64`.
2. **Finiteness guard:** reject NaN, `+inf`, and `-inf` before rounding:
   ```llvm
   %fin = call i1 @llvm.is.fpclass.f64(double %f, i32 504) ; bits 3..=8: ±normal, ±subnormal, ±0
   br i1 %fin, label %fp_round, label %fp_trap, !prof !{!"branch_weights", i32 2000, i32 1}
   ```
   (Equivalent portable sequence without `is.fpclass`: `%abs = call double @llvm.fabs.f64(double %f)` + `fcmp olt double %abs, 0x7FF0000000000000`.)
3. **Round in `double`** using the matching LLVM 18+ intrinsic:

| `RoundingMode` | Wire symbol | `semantics.rs` (`round_f64`) | LLVM 18+ intrinsic |
| --- | --- | --- | --- |
| `HalfEven` | `half-even` | `value.round_ties_even()` | `@llvm.roundeven.f64(double %f)` (NOT `llvm.round`, which breaks ties away from zero) |
| `Floor` | `floor` | `value.floor()` | `@llvm.floor.f64(double %f)` |
| `Ceil` | `ceil` | `value.ceil()` | `@llvm.ceil.f64(double %f)` |
| `Trunc` | `trunc` | `value.trunc()` | `@llvm.trunc.f64(double %f)` |

4. **Exact range guard** in `%fp_round` before executing `fptosi`/`fptoui`. Bounds match `semantics.rs:484-538` verbatim (note strict `<` on $2^{63}, 2^{64}, 2^{127}, 2^{128}$, which are exact powers of two in IEEE-754 `f64`, and `-0.0 >= 0.0` is `true` so `FloatToUInt(-0.4)` rounded to `-0.0` yields `0`):

| Conversion & `dst` | Lower check | Upper check |
| --- | --- | --- |
| `FloatToSInt` → `i8` | `fcmp oge double %r, -128.0` | `fcmp ole double %r, 127.0` |
| `FloatToSInt` → `i16` | `fcmp oge double %r, -32768.0` | `fcmp ole double %r, 32767.0` |
| `FloatToSInt` → `i32` | `fcmp oge double %r, -2147483648.0` | `fcmp ole double %r, 2147483647.0` |
| `FloatToSInt` → `i64` | `fcmp oge double %r, 0xC3E0000000000000` (`-2^63`) | `fcmp olt double %r, 0x43E0000000000000` (`+2^63`) |
| `FloatToSInt` → `i128` | `fcmp oge double %r, 0xC7E0000000000000` (`-2^127`) | `fcmp olt double %r, 0x47E0000000000000` (`+2^127`) |
| `FloatToUInt` → `i8` | `fcmp oge double %r, 0.0` | `fcmp ole double %r, 255.0` |
| `FloatToUInt` → `i16` | `fcmp oge double %r, 0.0` | `fcmp ole double %r, 65535.0` |
| `FloatToUInt` → `i32` | `fcmp oge double %r, 0.0` | `fcmp ole double %r, 4294967295.0` |
| `FloatToUInt` → `i64` | `fcmp oge double %r, 0.0` | `fcmp olt double %r, 0x43F0000000000000` (`+2^64`) |
| `FloatToUInt` → `i128` | `fcmp oge double %r, 0.0` | `fcmp olt double %r, 0x47F0000000000000` (`+2^128`) |

5. **Convert in `%fp_ok` only:**
   - `FloatToSInt`: `%res = fptosi double %r to Tdst`
   - `FloatToUInt`: `%res = fptoui double %r to Tdst`
   - `%fp_trap` (hinted cold) executes `Term::Trap { kind: TrapKind::ConversionFailed, site: 0 }`.

### 3.12 `StackAddr(slot)`

Every `StackSlot` in `Function.slots` is hoisted into the **function entry block** (`bb0`, or the synthetic `%__entry` block when `bb0` has predecessors; §4.2) as:

```llvm
%slot_s<id> = alloca [<size> x i8], align <align>
```

Hoisting guarantees constant-size static frame allocation and prevents dynamic stack growth if `StackAddr` appears inside a loop. `Op::StackAddr(s)` resolves to `%slot_s<id>`. Both `SlotKind::Local` and `SlotKind::OutParam` emit the same `alloca` in the owning function.

### 3.13 `DataAddr(data)`

Resolves to the module-level global symbol `@__faber_data_<id>` (keyed by `DataId` so distinct `DataObject`s sharing a `name` never collide; §5.2).

### 3.14 `FuncAddr(func)`

Resolves to the LLVM function symbol for `FuncId` (§5.3). Gated by `Feature::FuncAddr`.

### 3.15 `PtrAdd { base, offset }`

`offset` is always `i64` (`validate.rs:838`). Do **not** emit `inbounds`, because LIR `ptr.add` wraps in 64 bits without LLVM object-provenance bounds guarantees:

```llvm
%res = getelementptr i8, ptr %base, i64 %offset
```

### 3.16 `Load { addr, offset, ty, flags }`

```llvm
; if offset != 0:
%p   = getelementptr i8, ptr %addr, i32 <offset>   ; omit if offset == 0
%res = load [volatile] <T>, ptr %p, align <effective_bytes>
```

`effective_bytes` comes from `AlignFact::effective_bytes(ty, 8)`:

| `AlignFact` | LLVM `align` |
| --- | --- |
| `Unaligned` | `align 1` |
| `Natural` | `align <ty.canonical_byte_size()>` (`i8=1, i16=2, i32/f32=4, i64/f64/ptr=8, i128/v128=16`) |
| `Bytes(n)` | `align <n>` (`n` validated as a non-zero power of two) |

`flags.volatile == true` emits the `volatile` keyword; LLVM forbids reordering, coalescing, or eliding volatile accesses.

### 3.17 `Store { addr, offset, val, flags }`

```llvm
; if offset != 0:
%p = getelementptr i8, ptr %addr, i32 <offset>     ; omit if offset == 0
store [volatile] <T> %val, ptr %p, align <effective_bytes>
```

Alignment and `volatile` rules match §3.16. Produces 0 results.

### 3.18 `Fence(ordering)`

| `Ordering` | LLVM 18+ lowering | Note |
| --- | --- | --- |
| `Relaxed` | *(no-op; emit nothing)* | LLVM `fence` forbids `monotonic`/`unordered`; a relaxed standalone fence imposes no ordering edge. |
| `Acquire` | `fence acquire` | — |
| `Release` | `fence release` | — |
| `AcqRel` | `fence acq_rel` | — |
| `SeqCst` | `fence seq_cst` | — |

### 3.19 `MemCopy { dst, src, len }`

Normalizes `len` to `i64` (`zext` if `i8`..`i32`, identity if `i64`; refuse `i128` with `llvm_unsupported_mem_len_ty` because LLVM's `llvm.memcpy` length operand is `i64` on 64-bit targets):

```llvm
call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %src, i64 %len64, i1 false)
```

### 3.20 `MemZero { dst, len }`

Same `len` normalization as §3.19:

```llvm
call void @llvm.memset.p0.i64(ptr %dst, i8 0, i64 %len64, i1 false)
```

### 3.21 `Call { func, args }`

Direct call to an internal LIR function using `func.sig.cc` (`fastcc` for `CallConv::FaberFast`, `ccc` for `CallConv::PlatformC`):

- 0 returns: `call <cc> void @<fn_sym>(<args...>)`
- 1 return: `%r0 = call <cc> <T0> @<fn_sym>(<args...>)`
- 2 returns (`FaberFast` only):
  ```llvm
  %pair = call fastcc { <T0>, <T1> } @<fn_sym>(<args...>)
  %r0   = extractvalue { <T0>, <T1> } %pair, 0
  %r1   = extractvalue { <T0>, <T1> } %pair, 1
  ```

### 3.22 `CallImport { import, args }`

Direct call to an external `faber-rt-v1` (or C ABI) import using `import.sig.cc` (schema 1 caps imports at 0..=1 return; canonical lowering always uses `CallConv::PlatformC` → `ccc`):

```llvm
[%r0 = ]call ccc <ret_ty> @"<import.name>"(<args...>)
```

### 3.23 `CallIndirect { callee, sig, args }`

Indirect call through `ptr %callee` using the explicit call-site `sig` (never inferred from symbol names). Calling convention and 0..=2 result unpacking follow §3.21:

```llvm
[%pair = ]call <cc> <ret_ty> %callee(<args...>)
```

### 3.24 `Atomic { op, addr, val, expected, ordering }`

Gated by `Feature::Atomics`. Operands are validated **integer scalars only** (`i8`, `i16`, `i32`, `i64`, `i128`; `validate.rs:1017-1160`, `validate.fab`). `Ty::Ptr`, `Ty::F32`, `Ty::F64`, and `Ty::V128` are **not** admitted by LIR schema 1 validation and fail closed (`llvm_validation_failed`, exit `65`). LLVM alignment is always natural `<T.canonical_byte_size()>` (`i8=1, i16=2, i32=4, i64=8, i128=16`), as LLVM requires atomic accesses to be naturally aligned.

Wire/IR operand order note: `(atomic cmpxchg <ord> <addr> <val> <expected>)` places the desired new value (`val`) **before** the comparison value (`expected`), whereas LLVM IR `cmpxchg ptr %addr, <T> %expected, <T> %val <succ> <fail>, align <sz>` takes `expected` **before** `val`.

`Ordering` mapping for atomics:

| LIR `Ordering` | LLVM atomic ordering | `cmpxchg` `(success, failure)` pair |
| --- | --- | --- |
| `Relaxed` | `monotonic` | `monotonic monotonic` |
| `Acquire` | `acquire` | `acquire acquire` |
| `Release` | `release` | `release monotonic` |
| `AcqRel` | `acq_rel` | `acq_rel acquire` |
| `SeqCst` | `seq_cst` | `seq_cst seq_cst` |

| `AtomicOp` | LLVM 18+ lowering | Illegal ordering refusal |
| --- | --- | --- |
| `Load` | `%r = load atomic <T>, ptr %addr <ord>, align <sz>` | Refuse `release`, `acq_rel` (`llvm_unsupported_atomic_ordering`) — illegal in LLVM IR |
| `Store` | `store atomic <T> %val, ptr %addr <ord>, align <sz>` | Refuse `acquire`, `acq_rel` (`llvm_unsupported_atomic_ordering`) — illegal in LLVM IR |
| `Add` | `%r = atomicrmw add ptr %addr, <T> %val <ord>, align <sz>` | All 5 orderings legal |
| `Exchange` | `%r = atomicrmw xchg ptr %addr, <T> %val <ord>, align <sz>` | All 5 orderings legal |
| `CompareExchange` | `%p = cmpxchg ptr %addr, <T> %expected, <T> %val <succ> <fail>, align <sz>` then `%r = extractvalue { <T>, i1 } %p, 0` | All 5 orderings map cleanly via the table above; **never** expose element 1 (LIR returns previous value only) |

Note on `i128` atomics: unlike `emitters/isa` (which fails closed on `i128` atomics), `emitters/llvm` emits standard LLVM `i128` atomic instructions (`align 16`), which pass LLVM 18+/23 verification. On targets lacking lock-free 128-bit hardware atomics (e.g. baseline `x86_64` without `cmpxchg16b` or `riscv64` without `zacas`), Phase 3 linking requires target `libatomic` support or an explicit target-profile refusal.

## 4. Control flow and `phi` lowering

### 4.1 All 6 `Term` variants

| `Term` | LLVM 18+ lowering |
| --- | --- |
| `Jump { target, args }` | `br label %bb<target>` |
| `Branch { cond, then_bb, then_args, else_bb, else_args }` | `%c = icmp ne i8 %cond, 0` then `br i1 %c, label %<then_lbl>, label %<else_lbl>` (+ `!prof` when hints differ, §3.3) |
| `Switch { val, cases, default_bb, default_args }` | `switch <T> %val, label %<default_lbl> [ <T> <c.value>, label %<case_lbl_i> ... ]` (+ `!prof` when hints differ, §3.3). Duplicate `c.value` entries fail closed (`llvm_duplicate_switch_case`). |
| `Return { vals }` | 0: `ret void`. 1: `ret <T0> %v0`. 2 (`FaberFast`): pack `{ <T0>, <T1> }` via two `insertvalue`s from `poison`, then `ret { <T0>, <T1> } %r1`. |
| `Trap { kind, site }` | `call ccc void @__faber_rt_v1_trap_kind_site(ptr null, i32 <code(kind)>, i32 <site>) noreturn` followed by `unreachable`. |
| `Unreachable` | `unreachable` |

### 4.2 Entry-block predecessor & hoisted `alloca` invariant

In LLVM IR, the **entry block cannot have predecessors**, and static `alloca`s belong in the entry block.

- **Normal case (no terminator targets `bb0`):** `bb0` is the LLVM entry block. Emit all hoisted `StackSlot` `alloca`s at the top of `bb0`, followed by `bb0`'s instructions. `bb0.params` bind directly to the LLVM function parameters `%arg0, %arg1, ...`.
- **Looping-entry case (at least one terminator targets `bb0`):** synthesize a dedicated `%__entry` block placed first in the function, containing all hoisted `alloca`s and `br label %bb0`. Then `bb0` becomes an ordinary CFG block whose `params` lower to `phi` nodes receiving `%arg_i` from `%__entry` and the backedge values from each jumping predecessor.

### 4.3 Duplicate / critical-edge splitting algorithm for `phi` nodes

In LLVM IR, every `phi` node in block `B` must contain exactly one `[ %val, %pred ]` entry for each incoming CFG edge to `B`, and **if a predecessor `P` has multiple outgoing edges to `B`, LLVM requires every entry for `%P` in `B`'s `phi` nodes to carry the identical SSA value**.

Therefore, before emitting `phi` nodes for a function, execute this deterministic edge-splitting pass:

1. For each block `P` in `func.blocks`, enumerate its outgoing edges `(slot, target, args)`:
   - `Jump`: slot `0`.
   - `Branch`: slot `then` (`0`), slot `else` (`1`).
   - `Switch`: slot `case_i` (`i`) for each `cases[i]`, slot `default` (`cases.len()`).
2. Group edges of `P` by `target`.
3. For each group with `edges.len() >= 2`:
   - If `target.params` is empty: no split required.
   - If **all** edges in the group pass element-wise identical `args` (`edges[k].args == edges[0].args` for all `k`): no split required. Record all `edges.len()` incoming entries from `%P` with that shared value in `target`'s `phi` nodes (LLVM requires entry multiplicity to equal edge multiplicity).
   - Otherwise (**distinct argument tuples** on parallel edges `P → target`):
     - Allocate a fresh unique trampoline block `%__edge_bb<P>_<slot>_to_bb<target>` containing only `br label %bb<target>`.
     - Rewrite edge `(P, slot)` to target that trampoline block (note: keep the first edge or split every edge whose `args` differ from `edges[0].args`; splitting all differing edges minimizes added blocks while preserving uniqueness).
     - Record `%__edge_bb<P>_<slot>_to_bb<target>` as the predecessor supplying `edge.args` to `target`'s `phi` nodes.
4. For every non-entry block `B` with parameters:
   - If `B` has **at least one** incoming edge: emit one `phi <T_j> [ %v_{0,j}, %pred_0 ], [ %v_{1,j}, %pred_1 ], ...` per parameter `j` **before** any non-`phi` instruction in `B`.
   - If `B` is **unreachable** (zero incoming edges): either omit `B` or bind its parameters to `poison` (never emit an empty `phi`, which fails the LLVM verifier).

## 5. Calling conventions, program items, and entries

### 5.1 Calling conventions (`CallConv`)

| LIR `CallConv` | Wire | LLVM CC | Max returns | Usage |
| --- | --- | --- | --- | --- |
| `FaberFast` | `fast` | `fastcc` | 2 (`{ T0, T1 }`) | Internal LIR functions and Faber-facing entries (`Main`, `Test`, `Export`) |
| `PlatformC` | `c` | `ccc` | 1 | External `faber-rt-v1` / C ABI imports, C-ABI export shims, and `CallIndirect` targeting C |

#### Verified target-specific `PlatformC` ABI notes (Clang 23.1.5 probe)

Schema-1 LIR `types.Sig` is sign-agnostic (`i8`, `i16`, `i32`, `i64`, `i128` carry no signedness). Probing `clang -target <triple> -O2/-O3` across the five supported 64-bit targets yields the following C-ABI expectations for `ccc` declarations, definitions, and indirect calls:

| Target triple | `i8` / `i16` (`u8` / `u16`) extension | `i32` extension | `i128` across `PlatformC` | `v128` (`v4f32`) across `PlatformC` |
| --- | --- | --- | --- | --- |
| `aarch64-apple-darwin` (Apple AAPCS64) | Caller extends to 32 bits (`signext` / `zeroext`); `-O3` callee trusts upper bits (`mov w0, w0` / `sxtw x0, w0`) | None | Direct `i128` | Direct `<4 x float>` |
| `aarch64-unknown-linux-gnu` (Linux AAPCS64) | Callee extends (`and #0xff` / `sxtb` / `#0xffff` / `sxth`); raw `i8`/`i16` matches | None | Direct `i128` | Direct `<4 x float>` |
| `x86_64-unknown-linux-gnu` (SysV AMD64) | Caller extends to 32 bits (`signext` / `zeroext`); `-O3` callee trusts upper bits (`movl %edi, %eax` / `movslq %edi, %rax`) | None | Direct `i128` | Direct `<4 x float>` |
| `x86_64-pc-windows-msvc` (Win64 MSVC) | Callee extends (`movzbl` / `movsbq` / `movzwl` / `movswq`); raw `i8`/`i16` matches | None | Indirect by-ref `ptr readonly align 16` params; `<2 x i64>` return | Direct `<4 x float>` |
| `riscv64-unknown-linux-gnu` (RV64 LP64D) | Caller extends to 64 bits (`signext` / `zeroext`); `-O3` callee relies on caller | Caller sign-extends to 64 bits (`signext`) | Direct `i128` | Coerced to `i128` without RVV vector ABI |

Audit against live runtime and ABI fixtures:

- **`runtime/clif/src/rt_v1.rs`:** All `i8` parameters and returns are boolean `0`/`1` flags (e.g. `unsigned_slot`, `narrow`, `value`, `-> i8`), where zero-extended raw `i8` agrees with both `signext` and `zeroext`. No `extern "C"` entrypoint takes or returns `i16`, `u16`, `i128`, `u128` (wide trap helpers split `i128` into `(low: i64, high: i64)`), or `v128`.
- **`emitters/isa/tests/foreign/abi_*.c`:** `c_mixed_sum` / `c_mixed_checksum` pass `uint8_t`/`uint16_t` with non-negative values (`0x3C`, `0x5A`, `0x7E`, `0x1234`, `0x2B4D`, `0x3456`). Passing negative `int8_t`/`int16_t` via raw `ccc i8`/`i16` without `signext` miscompiles under optimization on caller-extended ABIs (empirically verified on `aarch64-apple-darwin` Clang 23.1.5: `call ccc i64 @c_check_i8(i8 -1)` returns `-1` at `-O0` and `255` at `-O3`).
- **Schema-1 lowering rule & follow-ups:** Because `types.Sig` carries no signedness, `emitters/llvm` emits raw LLVM types (`i8`, `i16`, `i32`, `i128`, `<N x T>`) on `ccc` imports, definitions, and indirect calls. Arbitrary C interop involving negative `int8_t`/`int16_t` (or `int32_t` on RV64), Win64 MSVC `i128` by-ref lowering, or RV64 non-RVV `v128` coercion requires sign/ABI metadata in a future schema revision or target-specific C-shim adapters in Phase 3.
- **Indirect calls:** `CallIndirect` uses its explicit call-site `sig.cc` (`fastcc` vs `ccc`). Two-value `{ T0, T1 }` returns are restricted to `FaberFast` and unpacked via `extractvalue`; attempting `> 1` return under `PlatformC` fails closed.

### 5.2 `DataObject`

| Field | LLVM 18+ lowering |
| --- | --- |
| `id` | Symbol `@__faber_data_<id>` (unique across the module even when `name` collides) |
| `readonly` | `true` → `constant`; `false` → `global` |
| `align` | `align <d.align>` (power of two) |
| `section` | `Some(s)` → `, section "<s>"` (validated printable non-whitespace ASCII `0x21..=0x7E`); `None` → omit |
| `bytes` | All zeros (or empty) → `[<len> x i8] zeroinitializer`; otherwise `[<len> x i8] c"<hex-escaped-bytes>"` |
| Linkage | `private` (single-module emit); `DataObject.align` and `readonly` are preserved verbatim |

### 5.3 `Function` and `Import`

- **`Function`:**
  - Symbol name: internal functions emit `@__faber_fn_<id>` with `internal` linkage; exported/entry functions use their entry adapter or sanitized entry symbol (§5.4).
  - `Function.section`: `Some(s)` → `section "<s>"` on the `define` header; `None` → omit. Compiler-injected layout sections (such as `.text.hot` or `.text.unlikely`) are never invented.
  - `StackSlot`: hoisted entry-block `alloca [<size> x i8], align <align>` (§3.12).
- **`Import`:**
  - Emits `declare <cc> <ret_ty> @"<imp.name>"(<param_tys...>)`.
  - Duplicate `Import` names are checked for identical signatures by `validate.rs:262-274`.

### 5.4 `Entry` (`Main`, `Test`, `Export`)

Links against `crates/faber/src/package/clif_build.rs` with zero runtime fork:

| `EntryKind` | Exported symbol & linkage | Contract |
| --- | --- | --- |
| `Main` | `define ccc i32 @__faber_program_entry_v1(ptr %arena)` | Invoked by `ISA_ENTRY_TRAMPOLINE_C` → `__faber_rt_v1_main(argc, argv, __faber_program_entry_v1)`. Calls `@__faber_rt_v1_set_display_tokens` with the entry's localized display tokens, invokes the private `Main` function (passing `%arena` iff `sig.params == [ptr]`), and maps return (`void` → `0`; `i32`/`i64` → check `0..=255` else trap `"main exit code outside 0..255"`). If `sig.params` is anything other than `[]` or `[ptr]`, or `sig.rets` is anything other than `[]`, `[i32]`, or `[i64]`, fail closed with `llvm_unsupported_entry_sig`. When a program defines no `Main` entry, Phase 3 linking uses `ISA_NO_ENTRY_TRAMPOLINE_C` (exits `70`). |
| `Export` | `define <cc> <ret_ty> @"<entry.name>"(...)` (external linkage) | Direct alias/wrapper forwarding to `entry.func` using `func.sig.cc`. Refuse names colliding with reserved runtime/entry symbols (`main`, `__faber_program_entry_v1`, `__faber_entry_body`, `__faber_rt_v1_*`, `__faber_clif_v1_*`) via `llvm_reserved_entry_symbol`. |
| `Test` | `define <cc> <ret_ty> @"<entry.name>"(...)` (external linkage) | Direct alias/wrapper forwarding to `entry.func` using `func.sig.cc`, honoring the same reserved-symbol guard as `Export`. |

### 5.5 `TrapKind` lowering

`Term::Trap { kind, site }` calls the existing `runtime/clif/src/rt_v1.rs` entrypoint:

```llvm
declare ccc void @__faber_rt_v1_trap_kind_site(ptr, i32, i32) noreturn
; ...
call ccc void @__faber_rt_v1_trap_kind_site(ptr null, i32 <code(kind)>, i32 <site>) noreturn
unreachable
```

Discriminants match `runtime/clif/src/rt_v1.rs:71-77` and `emitters/isa/src/isa_lir.fab:466-478`:

| `TrapKind` | Wire symbol | `i32` code | `rt_v1.rs` constant | Exit class in `rt_v1.rs` |
| --- | --- | --- | --- | --- |
| `ProgramLogic` | `program-logic` | `0` | `TRAP_KIND_PROGRAM_LOGIC` | `70` (via `format_trap_kind_site` fallback) |
| `ConversionFailed` | `conversion-failed` | `1` | `TRAP_KIND_CONVERSION` | `65` (via `format_trap_kind_site` fallback) |
| `StoreOverflow` | `store-overflow` | `3` | `TRAP_KIND_LIR_STORE_OVERFLOW` | `70` (`Trap::NumerusOverflow`) |
| `DivisionByZero` | `div-by-zero` | `4` | `TRAP_KIND_LIR_DIV_BY_ZERO` | `70` (`Trap::NumerusDivisionByZero`) |
| `IndexOutOfBounds` | `index-oob` | `5` | `TRAP_KIND_LIR_INDEX_OOB` | `70` (`Trap::ListIndexOutOfBounds`) |
| `UnhandledError` | `unhandled-error` | `6` | `TRAP_KIND_LIR_UNHANDLED_ERROR` | `70` (`"unhandled error"`) |

(Code `2` is `TRAP_KIND_ABORT` in `radix-abi` and does not correspond to a `Term::Trap` variant.)

## 6. Fail-closed refusal taxonomy

`emitters/llvm` reports all errors as structured JSON lines on `stderr` via `norma:emitter/protocol` (`Refusal` serialized by `write_refusal` / `refusal_json`):

```json
{"kind":"target_refusal","category":"capability","issue":"llvm_narrow_ptr_unsupported","target":"llvm","shape":"wasm32","message":"LLVM lowering requires 8-byte pointers; target profile wasm32 uses 4-byte pointers"}
```

No partial `.ll` (or `.o`/`.bc`/`.s`) output is published on any refusal. Exit statuses match `native/norma/src/emitter/protocol.fab`:

| Category | `issue` code | Exit code | Trigger |
| --- | --- | --- | --- |
| `schema` | `llvm_invalid_envelope` | `65` (`EXIT_DATA_ERROR`) | Missing/malformed `(lir ...)` envelope |
| `schema` | `llvm_unsupported_schema` | `65` (`EXIT_DATA_ERROR`) | Legacy `(schema N)` with `N != 1` |
| `schema` | `llvm_unsupported_format` | `65` (`EXIT_DATA_ERROR`) | Canonical `(format N)` with `N != 1` |
| `schema` | `llvm_legacy_target_field` | `65` (`EXIT_DATA_ERROR`) | Legacy `(target ...)` field in target-free schema 1 |
| `schema` | `llvm_malformed_lir` | `65` (`EXIT_DATA_ERROR`) | Syntax, unknown atom/op, or malformed section |
| `schema` | `llvm_limit_exceeded` | `65` (`EXIT_DATA_ERROR`) | `norma:lir` resource limits exceeded |
| `validation` | `llvm_validation_failed` | `65` (`EXIT_DATA_ERROR`) | Any of the 22 `ValidationError`s in `norma:lir/validate` (`shape` carries the error name) |
| `capability` | `llvm_unknown_target` | `2` (`EXIT_UNSUPPORTED`) | Unknown target profile requested |
| `capability` | `llvm_narrow_ptr_unsupported` | `2` (`EXIT_UNSUPPORTED`) | 4-byte pointer target profile (`wasm32`) |
| `capability` | `llvm_missing_feature` | `2` (`EXIT_UNSUPPORTED`) | Program requires a `Feature` absent from the selected target profile |
| `capability` | `llvm_unsupported_section` | `2` (`EXIT_UNSUPPORTED`) | Authored `section` placement incompatible with target object format |
| `capability` | `llvm_unsupported_emit_mode` | `2` (`EXIT_UNSUPPORTED`) | Unrecognized `--emit` mode outside `ll`, `bc`, `o`, or `asm` in `compile.fab` |
| `lowering` | `llvm_unsupported_atomic_ordering` | `65` (`EXIT_DATA_ERROR`) | Illegal LLVM ordering (`release`/`acq_rel` on `AtomicOp::Load`, `acquire`/`acq_rel` on `AtomicOp::Store`) |
| `lowering` | `llvm_duplicate_switch_case` | `65` (`EXIT_DATA_ERROR`) | Duplicate `SwitchCase.value` inside one `Term::Switch` |
| `lowering` | `llvm_unsupported_mem_len_ty` | `65` (`EXIT_DATA_ERROR`) | `MemCopy`/`MemZero` length wider than `i64` (`i128`) |
| `lowering` | `llvm_unsupported_entry_sig` | `65` (`EXIT_DATA_ERROR`) | `EntryKind::Main` signature outside `([] \| [ptr]) -> ([] \| [i32] \| [i64])` |
| `lowering` | `llvm_reserved_entry_symbol` | `65` (`EXIT_DATA_ERROR`) | `Export`/`Test` name collides with reserved runtime/entry symbol |
| `toolchain` | `llvm_toolchain_missing` | `69` (`EXIT_UNAVAILABLE`) | Required LLVM tool (`clang`, `llvm-as`, `opt`, or `lld`) not found at explicit override, `LLVM_HOME`, or `PATH` |
| `toolchain` | `llvm_toolchain_version_unsupported` | `69` (`EXIT_UNAVAILABLE`) | Discovered `clang` major version below 18 or Apple Xcode Clang/LLVM banner |
| `toolchain` | `llvm_toolchain_version_mismatch` | `69` (`EXIT_UNAVAILABLE`) | Companion tool (`llvm-as`, `opt`, or `lld`) major version does not match `clang` |
| `toolchain` | `llvm_toolchain_probe_failed` | `70` (`EXIT_SOFTWARE`) | Executing `--version` failed, exited nonzero, or produced an unparseable banner |
| `toolchain` | `llvm_toolchain_failed` | `70` (`EXIT_SOFTWARE`) | Nonzero `clang` exit, spawn/execution failure, unreadable/empty compiled output, or invalid CGU bitcode magic |
| `usage` | `llvm_invalid_option` | `64` (`EXIT_USAGE`) | Unknown CLI flag or missing argument |

## 7. Complete cross-check summary table

### 7.1 Types (9 `Ty`, 6 `LaneTy`)

| LIR construct | LLVM 18+ IR form | Reference |
| --- | --- | --- |
| `Ty::I8` / `I16` / `I32` / `I64` / `I128` | `i8` / `i16` / `i32` / `i64` / `i128` | `types.rs`, `semantics.rs` (`Scalar`) |
| `Ty::F32` / `F64` | `float` / `double` | `types.rs`, `semantics.rs` (`Scalar`) |
| `Ty::Ptr` | `ptr` (opaque, addrspace 0, 8-byte canonical) | `types.rs` (`CANONICAL_PTR_BYTES`) |
| `Ty::V128(I8\|I16\|I32\|I64\|F32\|F64)` | `<16 x i8>` / `<8 x i16>` / `<4 x i32>` / `<2 x i64>` / `<4 x float>` / `<2 x double>` | `types.rs` (`LaneTy::lanes_in_128`) |

### 7.2 Constants (8 `Constant`)

| LIR construct | LLVM 18+ IR form | Reference |
| --- | --- | --- |
| `Constant::I8..I128` | `<T> <signed_decimal>` | `semantics.rs` (`Scalar::I8..I128`) |
| `Constant::F32` | `float 0x<f64_hex>` or `bitcast i32 <bits> to float` | `semantics.rs` (`Scalar::F32`) |
| `Constant::F64` | `double 0x<16_hex_digits>` | `semantics.rs` (`Scalar::F64`) |
| `Constant::NullPtr` | `ptr null` | `types.rs` (`Ty::Ptr`) |

### 7.3 Operations (24 `Op`)

| # | LIR `Op` | LLVM 18+ IR form | `semantics.rs` / contract ref |
| --- | --- | --- | --- |
| 1 | `Const` | §2.2 literal / `bitcast` | `Scalar` |
| 2 | `IntBin` (`Add`, `Sub`, `Mul`) | `add` / `sub` / `mul` (no `nsw`/`nuw`) | `eval_int_bin` (`wrapping_*`) |
| 2 | `IntBin` (`UDiv`, `URem`) | `rhs==0` trap + `udiv` / `urem` | `eval_int_bin` (`DivisionByZero`) |
| 2 | `IntBin` (`SDivFloor`) | `rhs==0` trap, `MIN/-1` trap (`StoreOverflow`), `sdiv`/`srem` + floor fixup | `sdiv_floor_i128` |
| 2 | `IntBin` (`SRemFloor`) | `rhs==0` trap, `MIN/-1 → 0`, `srem` + floor fixup | `srem_floor_i128` |
| 3 | `IntBinOvf` (`SAddOvf`..`UMulOvf`) | `@llvm.{s,u}{add,sub,mul}.with.overflow.<T>`, `extractvalue`, `zext i1 to i8` | `eval_int_ovf` |
| 4 | `IntBinSat` (`SAddSat`..`USubSat`) | `@llvm.{s,u}{add,sub}.sat.<T>` | `eval_int_sat` |
| 5 | `FloatBin` (`Add`..`Div`) | `fadd` / `fsub` / `fmul` / `fdiv` (strict, no fast-math) | `eval_float_bin` |
| 6 | `Fma` | `@llvm.fma.<f32\|f64>` | Single-rounding IEEE-754 FMA |
| 7 | `Bit` (`And`, `Or`, `Xor`) | `and` / `or` / `xor` | `eval_bit` |
| 7 | `Bit` (`Shl`, `LShr`, `AShr`) | Folded `c mod W` on decimal constants, else `and %r, (W-1)` then `shl` / `lshr` / `ashr` | `eval_bit` (`wrapping_shl`/`wrapping_shr`) |
| 8 | `BitNot` | `xor T %v, -1` | Two's-complement bitwise NOT |
| 9 | `Cmp` (int: `Eq`..`UGe`) | `icmp {eq,ne,slt,sle,sgt,sge,ult,ule,ugt,uge}` + `zext i1 to i8` | `eval_cmp` / `cmp_int` |
| 9 | `Cmp` (`ptr`: `Eq`,`Ne`,`SLt`..`UGe`) | `icmp {eq,ne,ult,ule,ugt,uge}` + `zext i1 to i8` | `eval_cmp` (`i128::from(u64)`) |
| 9 | `Cmp` (float: `FEq`,`FLt`..`FGe`) | `fcmp {oeq,olt,ole,ogt,oge}` + `zext i1 to i8` | `cmp_float` |
| 9 | `Cmp` (float: `FNe`) | `fcmp une` + `zext i1 to i8` | `cmp_float` (`a != b`, unordered) |
| 10 | `Select` | `icmp ne i8 %cond, 0` + `select i1` | Boolean nonzero test |
| 11 | `Convert` (`SExt`/`ZExt`/`Trunc`) | `sext` / `zext` / `trunc` | `eval_convert` (`from_i128_trunc`) |
| 11 | `Convert` (`SIntToFloat`/`UIntToFloat`) | `sitofp` / `uitofp` | `eval_convert` |
| 11 | `Convert` (`FloatPromote`/`FloatDemote`) | `fpext float to double` / `fptrunc double to float` | `eval_convert` |
| 11 | `Convert` (`Bitcast` float↔int) | `bitcast` | `eval_convert` (`to_bits`/`from_bits`) |
| 11 | `Convert` (`Bitcast` `ptr`↔`i64`) | `ptrtoint` / `inttoptr` | `eval_convert` (`CANONICAL_PTR_BYTES`) |
| 11 | `Convert` (`FloatToSInt`/`FloatToUInt` × 4 `RoundingMode`) | `fpext` to `double`, `is.fpclass 504`, `@llvm.{roundeven,floor,ceil,trunc}.f64`, exact range guard → cold trap `ConversionFailed`, then `fptosi`/`fptoui` | `eval_convert`, `round_f64` |
| 12 | `StackAddr` | Hoisted entry-block `alloca [<sz> x i8], align <al>` | `validate.rs` (`StackSlot`) |
| 13 | `DataAddr` | `@__faber_data_<id>` | `program.rs` (`DataObject`) |
| 14 | `FuncAddr` | `@__faber_fn_<id>` (or entry symbol) | `capability.rs` (`FuncAddr`) |
| 15 | `PtrAdd` | `getelementptr i8, ptr %base, i64 %offset` (no `inbounds`) | `types.rs` (`CANONICAL_PTR_BYTES`) |
| 16 | `Load` | Optional `gep i8` + `load [volatile] <T>, ptr, align <eff>` | `types.rs` (`AlignFact`, `MemFlags`) |
| 17 | `Store` | Optional `gep i8` + `store [volatile] <T>, ptr, align <eff>` | `types.rs` (`AlignFact`, `MemFlags`) |
| 18 | `Fence` (5 `Ordering`) | `Relaxed`: no-op; others: `fence {acquire,release,acq_rel,seq_cst}` | `ir.rs` (`Ordering`) |
| 19 | `MemCopy` | `call void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 false)` | §3.19 (`i128` len refused) |
| 20 | `MemZero` | `call void @llvm.memset.p0.i64(ptr, i8 0, i64, i1 false)` | §3.20 (`i128` len refused) |
| 21 | `Call` | `call <cc> <ret> @<fn_sym>(...)` (+ `extractvalue` if 2 rets) | `types.rs` (`CallConv`) |
| 22 | `CallImport` | `call ccc <ret> @"<imp.name>"(...)` | `program.rs` (`Import`) |
| 23 | `CallIndirect` | `call <cc> <ret> %callee(...)` (+ `extractvalue` if 2 rets) | `ir.rs` (`CallIndirect`) |
| 24 | `Atomic` (`Load`/`Store`/`Add`/`Exchange`/`CompareExchange` × 5 `Ordering`) | `load atomic` / `store atomic` / `atomicrmw {add,xchg}` / `cmpxchg` + `extractvalue 0`, natural `align` | §3.24 (`validate.rs`, illegal orderings refused) |

### 7.4 Terminators (6 `Term`)

| LIR `Term` | LLVM 18+ IR form | Reference |
| --- | --- | --- |
| `Jump` | `br label %target` | §4.1, §4.3 |
| `Branch` | `icmp ne i8 %cond, 0` + `br i1` (+ `!prof` if hints differ) | §3.3, §4.1, §4.3 |
| `Switch` | `switch <T> %val, label %default [ ... ]` (+ `!prof` if hints differ) | §3.3, §4.1, §4.3 |
| `Return` | `ret void` / `ret <T0>` / `insertvalue`×2 + `ret { <T0>, <T1> }` | §4.1, §5.1 |
| `Trap` | `call ccc void @__faber_rt_v1_trap_kind_site(ptr null, i32 <0\|1\|3\|4\|5\|6>, i32 <site>) noreturn` + `unreachable` | `rt_v1.rs:71-77, 342-360` |
| `Unreachable` | `unreachable` | §4.1 |

### 7.5 Program items and attributes

| LIR construct | LLVM 18+ IR form | Reference |
| --- | --- | --- |
| `CallConv::FaberFast` | `fastcc`, 0..=2 returns (`{ T0, T1 }`) | `types.rs` (`MAX_FAST_RETURNS`) |
| `CallConv::PlatformC` | `ccc`, 0..=1 return | `types.rs` |
| `AlignFact::Unaligned` / `Natural` / `Bytes(n)` | `align 1` / `align <canonical_byte_size>` / `align <n>` | `types.rs` (`AlignFact::effective_bytes`) |
| `MemFlags::volatile` | `volatile` keyword on `load` / `store` | `types.rs` (`MemFlags`) |
| `BlockHint::Normal` / `Cold` | `!prof` branch weights (`2000` / `1`) on mixed edges | §3.3 |
| `DataObject` (`readonly`, `align`, `section`, `bytes`) | `private constant\|global [<N> x i8] ..., align <al> [, section "..."]` | `program.rs`, `validate.rs` |
| `Function.section` | `section "..."` attribute on `define` | `program.rs`, `validate.rs` |
| `StackSlot` (`Local` / `OutParam`) | Hoisted entry-block `alloca [<sz> x i8], align <al>` | `program.rs`, §3.12 |
| `Import` | `declare ccc <ret> @"<name>"(...)` | `program.rs`, `validate.rs` |
| `Entry` (`Main` / `Export` / `Test`) | `@__faber_program_entry_v1` (`ccc`) / external `"<name>"` | `clif_build.rs`, `rt_v1.rs`, §5.4 |

## 8. Long-tail target verification (`riscv64` & `x86_64-pc-windows-msvc`)

Cross-target emission, `llvm-as` + `opt -passes=verify`, `-O0`/`-O3` object compilation, ELF64/COFF header/section/symbol/relocation inspection (`llvm-readobj -h -S -s -r`), and disassembly (`llvm-objdump -d -r`) were verified empirically with upstream **LLVM/Clang 23.1.5**. Re-run with:

```sh
fsh --library-home native emitters/llvm/tests/verify_longtail.fab [--llvm-dir <llvm-bin-dir>]
```

Both target profiles in `emitters/llvm/src/target.fab` match Clang 23.1.5 `target datalayout` strings byte-for-byte. No host-execution runner (`qemu-riscv64`, RISC-V cross-sysroot, or Windows MSVC host) was present on the verification host (Apple Silicon macOS), so execution remains gated on target runtime archives and linkers as documented below.

### 8.1 `riscv64-unknown-linux-gnu` (LP64D ELF64)

- **Object & ABI identity:** `elf64-littleriscv`, `EM_RISCV (0xF3)`, `EF_RISCV_FLOAT_ABI_DOUBLE (0x4)`, `EF_RISCV_RVC (0x1)`, `SHT_RISCV_ATTRIBUTES (0x70000003)` baseline ISA `rv64gc` (`zaamo`/`zalrsc`, no `v`, no `zacas`).
- **Visibility, sections, & relocations:** `__faber_program_entry_v1` emits `STV_HIDDEN (0x2)`; exported wrappers emit `STB_GLOBAL` with default visibility; custom `.rodata.faber` emits as its own `SHT_PROGBITS` + `SHF_ALLOC` section. Code relocations use `R_RISCV_PCREL_HI20`, `R_RISCV_PCREL_LO12_I`, `R_RISCV_CALL_PLT`, `R_RISCV_RELAX`, `R_RISCV_RVC_BRANCH`, and `R_RISCV_BRANCH`.
- **Atomics & `i128`:** `i32`/`i64` atomics and fences lower natively to RV64A (`amoadd.{w,d}.aqrl`, `amoswap.{w,d}.aqrl`, `lr.{w,d}.aq[rl]`/`sc.{w,d}.rl`, `fence.tso`, `fence r, rw`, `fence rw, w`, `fence rw, rw`). **All five `i128` atomic ops** emit libatomic libcalls (`__atomic_load_16`, `__atomic_store_16`, `__atomic_fetch_add_16`, `__atomic_exchange_16`, `__atomic_compare_exchange_16`) on LLVM 23.1.5 — both on baseline `rv64gc` and with `-march=rv64gc_zacas` / `llc -mattr=+a,+zacas`. `sdiv i128` emits `__divti3` (`libgcc` / `compiler-rt`).
- **Float & `V128` codegen:** `llvm.fma.f64` lowers natively to `fmadd.d`; `llvm.roundeven.f64` lowers inline via `fclass.d` + `fabs.d` + `flt.d` + `fcvt.l.d ..., rne` + `fcvt.d.l ..., rne` + `fsgnj.d` (no `libm` call). Without RVV, `V128` (`<4 x float>`, `<4 x i32>`) scalarizes to 4× `flw`/`fsw` and byte-wise `sb` for unaligned integer vector stores.
- **`PlatformC` `v128` ABI gap:** Clang's C frontend coerces `v4f32` to `i128` in integer registers `a0:a1`/`a2:a3` (even under `-march=rv64gcv` with LP64D), whereas raw `emitters/llvm` `ccc <4 x float>` passes in float registers `fa0..fa3` with an indirect `sret` pointer in `a0`. C interop taking/returning `v128` on RV64 requires a C shim or ABI metadata in a future schema revision.
- **Link & run prerequisites:** `riscv64-unknown-linux-gnu` is **not** currently in the Faber release/CI matrix (`build-faber-edge.yml`, `release-faber.yml`). End-to-end execution requires a cross-built `libfaber_rt_clif-riscv64-unknown-linux-gnu-<digest>.a`, a RISC-V glibc sysroot + cross-linker, `-latomic` (when `i128` atomics are used), `libgcc`/`compiler-rt` (`__divti3`), and native hardware or `qemu-riscv64`.

### 8.2 `x86_64-pc-windows-msvc` (LLP64 Win64 COFF)

- **Object & ABI identity:** `COFF-x86-64`, `IMAGE_FILE_MACHINE_AMD64 (0x8664)`, automatic `.pdata` and `.xdata` Win64 SEH unwind sections (`IMAGE_REL_AMD64_ADDR32NB`), `IMAGE_REL_AMD64_REL32` code relocations, and `_fltused` undefined external for floating-point code (supplied by `msvcrt.lib` / `ucrt.lib`). Clang 23.1.5 defaults the triple to `x86_64-pc-windows-msvc19.33.0`; `compile.fab` already passes `-Wno-override-module`.
- **Visibility & sections:** `emitters/llvm` omits ELF/Mach-O `hidden` visibility completely (`define ccc i32 @__faber_program_entry_v1(ptr %arena)`), emitting `StorageClass: External (0x2)` on entry and export symbols. Custom sections longer than 8 bytes (`.rdata$faber`, `.rodata.faber`, `.long_custom_name`) are valid COFF read-only sections encoded via string-table `/<offset>` headers (`IMAGE_SCN_MEM_READ`); `$`-suffixed names (`.rdata$*`) follow MSVC linker merge conventions into `.rdata`.
- **Atomics, `i128` division, & baseline CPU feature gaps:**
  - `i32`/`i64` atomics lower natively to `lock xadd{l,q}`, `xchg{l,q}`, and `lock cmpxchg{l,q}`.
  - On **baseline** `x86_64-pc-windows-msvc` (no `+cx16`, no `+sse4.1`), **all five `i128` atomic ops** emit libatomic libcalls (`__atomic_*_16`), `sdiv i128` emits `__divti3`, `llvm.fma.f64` calls `fma` (UCRT), and `llvm.roundeven.f64` calls C23 `roundeven`.
  - Enabling **`-mcx16`** lowers all five `i128` atomics inline to **`cmpxchg16b`** with zero `__atomic_*_16` libcalls.
  - Enabling **`-msse4.1`** lowers `llvm.roundeven.f64` inline to **`roundsd $0x8, %xmm0, %xmm0`** with zero `roundeven` libm call.
  - `__divti3` (and baseline `__atomic_*_16` without `-mcx16`) are **not** supplied by standard MSVC system libraries (`WINDOWS_MSVC_LINK_LIBS` in `crates/faber/src/package/clif_build.rs`).
- **`PlatformC` `i128` & `v128` ABI details:**
  - For `i128`, Clang's C frontend lowers `ccc` `__int128` **parameters** to indirect `ptr readonly align 16` and **return** to `<2 x i64>`, whereas raw `emitters/llvm` `ccc i128(i128, i128)` lowers to register pairs `%rcx:%rdx`, `%r8:%r9` and returns `%rax:%rdx` (**ABI-incompatible** with C `__int128`).
  - For `v128` (`<4 x float>`), raw `ccc <4 x float>` matches Clang's C IR signature and lowers parameters to indirect 16-byte-aligned pointers (`movaps (%rcx), %xmm0`) and returns in `%xmm0`.
- **Link & run prerequisites:** `x86_64-pc-windows-msvc` **is** in the Faber release/CI matrix. `crates/faber/src/package/clif_build.rs` defines the cross-archive naming `faber_rt_clif-x86_64-pc-windows-msvc-<digest>.lib`, `link.exe`/`lld-link.exe` flags (`/NOLOGO /OPT:REF /SUBSYSTEM:CONSOLE /STACK:16777216`), and the 15 `WINDOWS_MSVC_LINK_LIBS` (`msvcrt.lib` .. `ws2_32.lib`). Linking full LLVM output on Windows additionally requires a compiled `ISA_ENTRY_TRAMPOLINE_C` `.obj`, `-mcx16`/`-msse4.1` (or `x86-64-v2`) to avoid `__atomic_*_16`/`roundeven`, and compiler-rt builtins (or a shim) for `__divti3`.
