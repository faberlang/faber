# LIR wire schema 1

Ground truth is the live codec in `crates/radix-lir/src/sexp.rs` (`SCHEMA_VERSION = 1`) and the types it encodes: `ir.rs`, `types.rs`, `program.rs`, `target.rs`, `capability.rs`. [`validate`](../../crates/radix-lir/src/validate.rs) is a separate gate. A document the codec accepts is not yet a program a backend may emit.

Envelope success does not imply validation success. Consumers call `validate(program: &Program)` and either receive `ValidatedLir` or a list of named `ValidationError`s. Target capability checks are separate: consumers call `capability::report(&program, &target)` with their own `Target`.

## 1. Envelope

```lisp
(lir
  (schema 1)
  (name "…")
  …sections…)
```

| Rule | Detail |
| --- | --- |
| Head | First element is the symbol `lir`. |
| Schema | Second element is exactly `(schema 1)`. Any other unsigned integer is `UnsupportedSchema(u64)`. A missing header, non-list header, wrong head symbol, wrong arity, or non-uint version is `InvalidEnvelope`. There is no fallback. |
| Name | `(name "…")` is required. UTF-8 string. Missing `name` is `Malformed`. |
| Target | Schema 1 is target-free: there is no `(target "…")` field on the envelope or on `Program`. Legacy `(target …)` envelopes are explicitly refused with `LegacyTargetField`. Consumer target profiles live in `target.rs` and are listed in §7. |
| Sections | Encoders emit optional `data`, `imports`, `entries`, then `functions`. Decoders accept `name`, `data`, `imports`, `entries`, and `functions` after `(schema 1)` in any order. Duplicate envelope fields (`name`, `data`, `imports`, `entries`, `functions`) are rejected as `Malformed`. Legacy `(target …)` is rejected as `LegacyTargetField`; any other unknown head is rejected as `Malformed`. `functions` may be omitted (decoding to an empty list). |
| Emit order | Encoders write `name`, `data` (if any), `imports` (if any), `entries` (if any), `functions`. |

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
| `ptr` | `Ty::Ptr` (canonical `CANONICAL_PTR_BYTES = 8` bytes) |
| `v128.i8` `v128.i16` `v128.i32` `v128.i64` `v128.f32` `v128.f64` | `Ty::V128(LaneTy::…)` |

`i64` requires feature `int-64`. `i128` requires `i128-arith`. `f32` / `f64` require `float-32` / `float-64`. Any `v128.*` requires `simd-128`. These requirements are reported by consumer-side `capability::report`, not by `validate`.

WASM is not a LIR target; there is no 4-byte pointer form in this IR. Consumer-side sizing helpers (`Ty::byte_size(ptr_bytes)`, `Ty::ptr_int_ty(ptr_bytes)`, `Scalar::to_le_bytes(ptr_bytes)`) exist for narrowing consumers such as `wasm32`, while lowering and validation always use `Ty::canonical_byte_size` (`CANONICAL_PTR_BYTES = 8`).

### 3.1 Signature

```lisp
(sig (cc fast) (params i64 ptr) (rets i64 i32))
```

`cc` is `fast` (`CallConv::FaberFast`, at most two results, feature `multi-return` reported by `capability::report` when two) or `c` (`CallConv::PlatformC`, at most one result). Imports are limited to at most one result regardless of `cc`.

### 3.2 Constants

`(const (i8 N))`, `(i16 N)`, `(i32 N)`, `(i64 N)`, `(i128 N)` use an integer (emitted as signed). `(const (f32 X))` and `(f64 X)` use a float token (`+inf.0`, `-inf.0`, `+nan.0x…` for non-finite values). `(const (null-ptr))` is `Constant::NullPtr` (`Ty::Ptr`).

### 3.3 Conversions

Head `convert`, then the op, the source value, the destination type symbol.

| Wire | Variant |
| --- | --- |
| `sext` `zext` `trunc` | `SExt`, `ZExt`, `Trunc` (integer widths must widen or narrow) |
| `sitofp` `uitofp` | `SIntToFloat`, `UIntToFloat` |
| `(fptosi MODE)` `(fptoui MODE)` | `FloatToSInt(RoundingMode)`, `FloatToUInt(RoundingMode)` |
| `fpromote` `fdemote` | `FloatPromote` (`f32`→`f64`), `FloatDemote` (`f64`→`f32`) |
| `bitcast` | `Bitcast` (`f32`↔`i32`, `f64`↔`i64`, or `ptr`↔`i64`; `CANONICAL_PTR_BYTES = 8`) |

`MODE` is `half-even`, `floor`, `ceil`, or `trunc`.

### 3.4 Memory flags

A load or store ends with an alignment fact, or `(volatile FACT)` when the access is volatile.

| Fact | Meaning |
| --- | --- |
| `unaligned` | `AlignFact::Unaligned` (byte alignment only) |
| `natural` | `AlignFact::Natural` |
| `(bytes N)` | `AlignFact::Bytes(N)` (`N` must be a non-zero power of two; otherwise `validate` reports `invalid-mem-align`) |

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
| `ptr.add` | `PtrAdd` | `(ptr.add vBase vOff)` — offset is `i64` (`CANONICAL_PTR_BYTES = 8`) |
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

`ORDER` (`Ordering`): `relaxed` `acquire` `release` `acq-rel` `seq-cst`. `seq-cst` provides full C11 sequential consistency on both ISA targets: AArch64 uses acquire loads and barriers after stores and RMWs; x86-64 uses fenced stores and locked RMWs.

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
  (section ".ramfunc")           ; optional authored linker placement
  (slots (slot s0 local (size N) (align N)))
  (block bb0 (hint cold) (params (v0 i64) …) …insts… TERM))
```

`hint` is omitted for `BlockHint::Normal` and `(hint cold)` for `BlockHint::Cold`. Slot kind is `local` or `out-param`. `align` must be a power of two.

`data` objects: `(obj dataN "name" (align N) (readonly #true|#false) (section "…")? (bytes N …))`.

Imports: `(import impN "faber_rt_v1_…" SIG)`.

Entries: `(entry main|test|export "name" fnN)`.

Block parameters on `bb0` must match the function parameter list in order. Edge argument counts and types must match the target block's parameters.

### 6.1 Canonical boundary classification (ABI and linker hints)

Canonical LIR separates **authored semantic obligations** (which consumers must honor or explicitly refuse) from **advisory / internal implementation choices** (which consumers may implement freely or ignore without altering observable semantics):

| Surface | Class | Contract |
| --- | --- | --- |
| `CallConv::PlatformC` | Authored / semantic ABI obligation | External C/FFI boundary (`faber-rt-v1` runtime imports and `call.indirect` targeting platform C code). At most 1 return value. Consumers must honor the target platform C ABI (e.g., SysV64, AAPCS64, Win64) or explicitly refuse. |
| `CallConv::FaberFast` | Internal convention (consumer implementation choice) | Internal LIR functions and Faber-facing entry points (`main`, `test`, `export`). Allows up to `MAX_FAST_RETURNS` (2) scalar returns for `(payload, err_tag)`. Each consumer selects its physical register/stack layout. |
| `AlignFact` (`unaligned`, `natural`, `(bytes N)`), `StackSlot::align` | Semantic guarantee | Proven minimum byte alignment. Consumers must never assume stronger alignment than stated. `Bytes(N)` and `StackSlot::align` must be non-zero powers of two (`invalid-mem-align`, `invalid-slot-align`). |
| `MemFlags::volatile` | Semantic obligation | MMIO or externally observed access. Consumers must not reorder, coalesce, or elide the access. |
| `DataObject::section`, `Function::section` | Optional authored linker placement | Reserved for explicit source-authored placement (e.g., bare-metal/embedded `.isr_vector` or `.ramfunc`). Canonical lowering leaves both `None`. Compiler-injected optimization/layout sections (such as ELF `.text.hot` or `.text.unlikely`) do **not** belong in canonical LIR. When present, consumers must honor the placement or explicitly refuse if unsupported by the output format; they must not silently drop it. |
| `BlockHint::Normal`, `BlockHint::Cold` | Advisory (consumer implementation choice) | Code-layout hint (e.g., overflow-replay or trap blocks). Consumers may ignore `cold` or reorder blocks freely without altering observable semantics. |

Canonical boundary rules enforced by `validate`:

- `(section "…")` on either a `DataObject` or a `Function` must be non-empty printable non-whitespace ASCII (`0x21..=0x7E`, rejecting empty strings, whitespace, NUL, control characters, and non-ASCII bytes); otherwise `validate` reports `invalid-section`. The S-expression codec accepts any UTF-8 string so validation remains the single boundary gate.
- `CallConv::PlatformC` permits at most 1 return value on functions and `call.indirect`; `CallConv::FaberFast` permits at most 2 (`too-many-returns`).
- `Import` permits at most 1 return value regardless of `cc` in schema 1 (`too-many-returns`). Canonical lowering always emits `CallConv::PlatformC` for `faber-rt-v1` / C-ABI imports; `EntryKind::Main`, `Test`, and `Export` may carry `CallConv::FaberFast` for Faber-facing callers (e.g., 2-value `⇥` returns).
- `BlockHint` imposes no semantic or validation constraint on any block, including `bb0`.

## 7. Targets and capability features

`Target::by_id` recognizes these consumer-side rows. They are not stored on `Program` or encoded in the wire envelope, and neither lowering nor `validate` reads them. All are little-endian. Stack alignment is 16. `max_fast_returns` is 2.

| `TargetId` | ptr | simd | red zone | Features omitted |
| --- | --- | --- | --- | --- |
| `aarch64-apple-darwin` | 8 | 16 | 128 | none |
| `aarch64-unknown-linux-gnu` | 8 | 16 | 0 | none |
| `x86_64-unknown-linux-gnu` | 8 | 16 | 128 | none |
| `x86_64-pc-windows-msvc` | 8 | 16 | 0 | none |
| `clif-host` | 8 | 16 | 0 | none |
| `wasm32` | 4 (consumer narrowing profile) | 16 | 0 | `i128-arith`, `fma`, `simd-128`, `atomics`, `saturating-arith`, `mul-ovf-64` |

Feature symbols (`Feature::name`): `int-64`, `int-div`, `float-32`, `float-64`, `i128-arith`, `fma`, `simd-128`, `multi-return`, `atomics`, `saturating-arith`, `mul-ovf-64`.

There is no `Intrinsic` or `TargetOp` escape. Feature gaps are not validation errors; consumers call `capability::report(&program, &target)` to inspect required and missing features before emission.

## 8. Named validation errors

`ValidationError`'s display text is the diagnostic. The stable names locked by `error_name` in `crates/radix-lir/src/sexp_coverage_test.rs` are:

`duplicate-function`, `duplicate-import`, `duplicate-data`, `unknown-entry-function`, `too-many-returns`, `empty-function`, `entry-block-not-zero`, `entry-params-mismatch`, `duplicate-block`, `duplicate-slot`, `invalid-slot-align`, `invalid-mem-align`, `invalid-section`, `duplicate-value-def`, `undefined-value`, `unknown-block`, `block-arg-mismatch`, `unknown-slot`, `unknown-data`, `unknown-callee`, `unknown-import`, `type-mismatch`.

Adding a new `ValidationError` variant fails to compile `error_name` in `crates/radix-lir/src/sexp_coverage_test.rs` until that exhaustive match is updated. Codec failures (`InvalidEnvelope`, `UnsupportedSchema`, `LegacyTargetField`, `Malformed`, `Syntax`) are not validation errors and never reach `validate`.
