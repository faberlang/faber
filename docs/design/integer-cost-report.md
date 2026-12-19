# Integer arithmetic in `faber cost`

The text report lists integer operations in the arithmetic section. With
`--json`, the optional `arithmetic` array contains the same operations in MIR
traversal order. Each entry includes the operation, operand and result widths,
precision, source span, function and block IDs, loop membership, and a possible
native CLIF route. An absent second operand denotes a unary operation.

Conversion sites, their classes, function and package summaries, and
`--min-class` retain their existing meaning. The threshold applies to
conversions. Arithmetic entries are reported separately, even when the
conversion summary is C0. Cost classes are relative estimates, not elapsed
time. The route labels do not assign a time or a numeric class.

## Reading the route

Widths describe semantic MIR types, including the result before any later
store conversion. They do not establish the minimum width needed by a value.
Unknown operands include literals without a directly recoverable type and
projected places. The report leaves such routes unknown when no unbounded
type is known.

CLIF may use scalar carriers, a fixed multiword carrier, or runtime helpers.
An `inf` operation uses the unbounded runtime route. Fixed widths above 64 bits
can select wide-limb helpers. For 64-bit types, intermediate arithmetic may
use a two-word carrier. The labels are candidates because carrier proofs,
operation-specific lowering, store fusion and optimization can change the
emitted instructions. Loop membership is static and does not measure
execution frequency. Other backends can use different representations.

## Native cross-check

Save this English-locale program as `narrow.fab` and copy it as
`wide.fab`, changing both parameter types to `u64`.

```fab
fn compute(u32 a, u32 b) → u64 ∴ a + b
main {
    mut u32 i ← 0
    mut u64 answer ← 0
    for ∞ while i ≺ 1000000 {
        answer ← compute(i, 7)
        i ← i + 1
    }
    assert answer ≡ 1000006
}
```

Compare `faber cost narrow.fab` with `faber cost wide.fab`. The former
reports 32-bit operands and a 64-bit result; the latter reports 64-bit
operands and a 128-bit result. Both can have a C0 conversion summary.

Build each source with `faber build -t clif <file> -o <directory>` and
inspect the generated object with the platform's object tools. On an
AArch64 macOS CLIF build of the assertion repro, the wide object's undefined
symbols included `__faber_clif_v1_wide_limbs_binop`, while the narrow
object did not. Both executables completed the assertion successfully.
Symbol presence alone does not establish which branch runs or how long it
takes. Inspect the generated code and measure execution separately when
investigating performance.
