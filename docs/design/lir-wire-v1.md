# LIR wire schema 1

Ground truth is the live codec in `crates/radix-lir/src/sexp.rs` (`SCHEMA_VERSION = 1`) and the types it encodes: `ir.rs`, `types.rs`, `program.rs`, `target.rs`, `capability.rs`. [`validate`](../../crates/radix-lir/src/validate.rs) is a separate gate. A document the codec accepts is not yet a program a backend may emit.

Envelope success does not imply validation success. Consumers call `validate` and either receive `ValidatedLir` or a list of named `ValidationError`s.

## 1. Envelope

```lisp
(lir
  (schema 1)
  (name "…")
  (target "…")
  …sections…)
```

| Rule | Detail |
| --- | --- |
| Head | First element is the symbol `lir`. |
| Schema | Second element is exactly `(schema 1)`. Any other integer is `UnsupportedSchema`. A missing or non-list header is `InvalidEnvelope`. There is no fallback. |
| Name | `(name "…")` is required. UTF-8 string. |
| Target | `(target "…")` is required. The string is `TargetId` and is part of the document, not inferred by the consumer. Built-in rows are listed in §5. An unknown id still decodes; `validate` then reports `target-mismatch` unless the caller passes a `Target` with that same id. |
| Sections | Encoders emit optional `data`, `imports`, `entries`, then `functions`. Decoders accept `name`, `target`, `data`, `imports`, `entries`, and `functions` after `(schema 1)` in any order; unknown heads are rejected. Duplicate `name`/`target` heads overwrite (last wins), duplicate section heads append. `functions` may be omitted (decoding to an empty list). |
| Emit order | Encoders write `name`, `target`, `data` (if any), `imports` (if any), `entries` (if any), `functions`. |

## 2. Identity atoms

Zero-based decimal ids. Decoders reject a prefix with no integer.

| Atom | Live type | Scope |
| --- | --- | --- |
| `fnN` | `FuncId` | Program |
| `impN` | `ImportId` | Program |
| `dataN` | `DataId` | Program |
| `bbN` | `BlockId` | Function. `bb0` is the entry. |
| `vN` | `ValId` | Function. Block params and instruction results share one namespace. |
| `sN` | `SlotId` | Function |

## 3. Types

Wire symbol is `Ty::name`.

| Symbol | Variant |
| --- | --- |
| `i8` `i16` `i32` `i64` `i128` | `Ty::I8` … `Ty::I128` |
| `f32` `f64` | `Ty::F32`, `Ty::F64` |
| `ptr` | `Ty::Ptr` (4 bytes on `wasm32`, 8 bytes on the 64-bit rows) |
| `v128.i8` `v128.i16` `v128.i32` `v128.i64` `v128.f32` `v128.f64` | `Ty::V128(LaneTy::…)` |

`i64` requires feature `int-64`. `i128` requires `i128-arith`. `f32` / `f64` require `float-32` / `float-64`. Any `v128.*` requires `simd-128`.

### 3.1 Signature

```lisp
(sig (cc fast) (params i64 ptr) (rets i64 i32))
```

`cc` is `fast` (`CallConv::FaberFast`, at most two results, feature `multi-return` when two) or `c` (`CallConv::PlatformC`, at most one result).

### 3.2 Constants

`(const (i8 N))`, `(i16 N)`, `(i32 N)`, `(i64 N)`, `(i128 N)` use a signed integer. `(const (f32 X))` and `(f64 X)` use a float token (`+inf.0`, `-inf.0`, `+nan.0x…` for non-finite values). `(const (null-ptr))` is `Constant::NullPtr` (`Ty::Ptr`).

### 3.3 Conversions

Head `convert`, then the op, the source value, the destination type symbol.

| Wire | Variant |
| --- | --- |
| `sext` `zext` `trunc` | `SExt`, `ZExt`, `Trunc` (integer widths must widen or narrow) |
| `sitofp` `uitofp` | `SIntToFloat`, `UIntToFloat` |
| `(fptosi MODE)` `(fptoui MODE)` | `FloatToSInt(RoundingMode)`, `FloatToUInt(RoundingMode)` |
| `fpromote` `fdemote` | `FloatPromote` (`f32`→`f64`), `FloatDemote` (`f64`→`f32`) |
| `bitcast` | `Bitcast` (`f32`/`i32`, `f64`/`i64`, or `ptr` and the pointer-width integer) |

`MODE` is `half-even`, `floor`, `ceil`, or `trunc`.

### 3.4 Memory flags

A load or store ends with an alignment fact, or `(volatile FACT)` when the access is volatile.

| Fact | Meaning |
| --- | --- |
| `unaligned` | `AlignFact::Unaligned` (byte alignment only) |
| `natural` | `AlignFact::Natural` |
| `(bytes N)` | `AlignFact::Bytes(N)` |

## 4. Operations

An instruction is `(inst (res (vN TY) …) OP)`. `res` has zero, one, or two results. Each `Op` variant has one wire head.

| Head | `Op` | Shape |
| --- | --- | --- |
| `const` | `Const` | `(const CONST)` |
| `int` | `IntBin` | `(int OP vL vR)` |
| `int.ovf` | `IntBinOvf` | `(int.ovf OP vL vR)` — results `(T, i8)` |
| `int.sat` | `IntBinSat` | `(int.sat OP vL vR)` |
| `float` | `FloatBin` | `(float OP vL vR)` |
| `fma` | `Fma` | `(fma vA vB vC)` |
| `bit` | `Bit` | `(bit OP vL vR)` |
| `bitnot` | `BitNot` | `(bitnot v)` |
| `cmp` | `Cmp` | `(cmp OP vL vR)` — result `i8` |
| `select` | `Select` | `(select vCond vT vF)` |
| `convert` | `Convert` | see §3.3 |
| `stack.addr` | `StackAddr` | `(stack.addr sN)` → `ptr` |
| `data.addr` | `DataAddr` | `(data.addr dataN)` → `ptr` |
| `ptr.add` | `PtrAdd` | `(ptr.add vBase vOff)` — offset is the pointer-width integer |
| `load` | `Load` | `(load TY vAddr OFFSET FLAGS)` |
| `store` | `Store` | `(store vAddr OFFSET vVal FLAGS)` — no result |
| `fence` | `Fence` | `(fence ORDER)` — no result |
| `memcpy` | `MemCopy` | `(memcpy vDst vSrc vLen)` |
| `memzero` | `MemZero` | `(memzero vDst vLen)` |
| `call` | `Call` | `(call fnN v…)` — 0..=2 results |
| `call.import` | `CallImport` | `(call.import impN v…)` — 0..=1 results |
| `call.indirect` | `CallIndirect` | `(call.indirect SIG vCallee v…)` — 0..=2 results |
| `atomic` | `Atomic` | `(atomic OP ORDER vAddr vVal vExpected)` — absent operands are `()` |

Integer `OP` (`IntBinOp`): `add` `sub` `mul` `sdiv.floor` `srem.floor` `udiv` `urem`. The last four require `int-div`.

Overflow `OP` (`IntOvfOp`): `sadd.ovf` `ssub.ovf` `smul.ovf` `uadd.ovf` `usub.ovf` `umul.ovf`. `smul.ovf` / `umul.ovf` on `i64` or `i128` require `mul-ovf-64`.

Saturating `OP` (`IntSatOp`): `sadd.sat` `ssub.sat` `uadd.sat` `usub.sat`. Requires `saturating-arith`.

Float `OP` (`FloatBinOp`): `fadd` `fsub` `fmul` `fdiv`.

Bit `OP` (`BitOp`): `and` `or` `xor` `shl` `lshr` `ashr`.

Compare `OP` (`CmpOp`): `eq` `ne` `slt` `sle` `sgt` `sge` `ult` `ule` `ugt` `uge` on integers or `ptr`; `feq` `fne` `flt` `fle` `fgt` `fge` on floats.

`ORDER` (`Ordering`): `relaxed` `acquire` `release` `acq-rel` `seq-cst`.

Atomic `OP` (`AtomicOp`): `load` (no val/expected, one integer result), `store` (val, no result), `add` and `xchg` (val, one result), `cmpxchg` (val and expected, one result = previous value). Requires `atomics`. `fma` requires `fma`.

## 5. Terminators

| Head | `Term` |
| --- | --- |
| `(jmp (bbN v…))` | `Jump` |
| `(br vCond (bbT v…) (bbE v…))` | `Branch` |
| `(switch v (cases (N (bb v…)) …) (bbDefault v…))` | `Switch` |
| `(ret v…)` | `Return` |
| `(trap KIND SITE)` | `Trap` — `SITE` is a `u32` |
| `(unreachable)` | `Unreachable` |

Trap `KIND` (`TrapKind`):

| Symbol | Variant |
| --- | --- |
| `program-logic` | `ProgramLogic` |
| `store-overflow` | `StoreOverflow` |
| `div-by-zero` | `DivisionByZero` |
| `index-oob` | `IndexOutOfBounds` |
| `conversion-failed` | `ConversionFailed` |
| `unhandled-error` | `UnhandledError` |

## 6. Functions, data, imports, entries

```lisp
(fn fn0 "name" SIG
  (section ".text.hot")          ; optional
  (slots (slot s0 local (size N) (align N)))
  (block bb0 (hint cold) (params (v0 i64) …) …insts… TERM))
```

`hint` is omitted for `BlockHint::Normal` and `(hint cold)` for `BlockHint::Cold`. Slot kind is `local` or `out-param`. `align` must be a power of two.

`data` objects: `(obj dataN "name" (align N) (readonly #t|#f) (section "…")? (bytes N …))`.

Imports: `(import impN "faber_rt_v1_…" SIG)`.

Entries: `(entry main|test|export "name" fnN)`.

Block parameters on `bb0` must match the function parameter list in order. Edge argument counts and types must match the target block's parameters.

## 7. Targets and capability features

`Target::by_id` recognizes these rows. All are little-endian. Stack alignment is 16. `max_fast_returns` is 2.

| `TargetId` | ptr | simd | red zone | Features omitted |
| --- | --- | --- | --- | --- |
| `aarch64-apple-darwin` | 8 | 16 | 128 | none |
| `aarch64-unknown-linux-gnu` | 8 | 16 | 0 | none |
| `x86_64-unknown-linux-gnu` | 8 | 16 | 128 | none |
| `x86_64-pc-windows-msvc` | 8 | 16 | 0 | none |
| `clif-host` | 8 | 16 | 0 | none |
| `wasm32` | 4 | 16 | 0 | `i128-arith`, `fma`, `atomics`, `saturating-arith`, `mul-ovf-64` |

Feature symbols (`Feature::name`): `int-64`, `int-div`, `float-32`, `float-64`, `i128-arith`, `fma`, `simd-128`, `multi-return`, `atomics`, `saturating-arith`, `mul-ovf-64`.

There is no `Intrinsic` or `TargetOp` escape. An operation the target's feature set does not include fails validation as `unsupported-feature` before emission.

## 8. Named validation errors

`ValidationError`'s display text is the diagnostic. The stable names the codec/validator agreement test locks are:

`target-mismatch`, `duplicate-function`, `duplicate-import`, `duplicate-data`, `unknown-entry-function`, `unsupported-feature`, `too-many-returns`, `empty-function`, `entry-block-not-zero`, `entry-params-mismatch`, `duplicate-block`, `duplicate-slot`, `invalid-slot-align`, `duplicate-value-def`, `undefined-value`, `unknown-block`, `block-arg-mismatch`, `unknown-slot`, `unknown-data`, `unknown-callee`, `unknown-import`, `type-mismatch`.

A new error variant does not decode until that match is updated. Codec failures (`InvalidEnvelope`, `UnsupportedSchema`, `Malformed`, `Syntax`) are not validation errors and never reach `validate`.
