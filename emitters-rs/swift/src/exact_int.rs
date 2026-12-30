//! Swift runtime helpers for exact integer semantics (d11-6 rulings 9, 10, 14,
//! 17, 19b, 22, 23; unit U6s).
//!
//! An exact intermediate is an `Int128` whose value always lies in
//! `[-2^63, 2^64 - 1]`; every operator checks that range and traps past it.
//! Swift's own `/`, `%` and `<<` truncate, mask or trap differently from the
//! ruled semantics, so none of them is used on the exact path.

use radix_codegen_shared::CodeWriter;

const HELPER: &str = r#"func faberXChk(_ v: Int128) -> Int128 {
    if v < -9223372036854775808 || v > 18446744073709551615 { faberFail("integer overflow", 70) }
    return v
}

func faberXAdd(_ a: Int128, _ b: Int128) -> Int128 { return faberXChk(a + b) }

func faberXAddInt(_ a: Int, _ b: Int) -> Int128 {
    let (v, overflow) = a.addingReportingOverflow(b)
    if !overflow { return Int128(v) }
    return faberXChk(Int128(a) + Int128(b))
}

func faberXAddIntStore(_ a: Int, _ b: Int, _ pos: String, _ extra: String) -> Int {
    let (v, overflow) = a.addingReportingOverflow(b)
    if !overflow { return v }
    return faberXStore(faberXAddInt(a, b), Int.self, "i64", pos, extra)
}

func faberXSub(_ a: Int128, _ b: Int128) -> Int128 { return faberXChk(a - b) }

func faberXMul(_ a: Int128, _ b: Int128) -> Int128 {
    let (v, o) = a.multipliedReportingOverflow(by: b)
    if o { faberFail("integer overflow", 70) }
    return faberXChk(v)
}

func faberXMulInt(_ a: Int, _ b: Int) -> Int128 {
    let (v, overflow) = a.multipliedReportingOverflow(by: b)
    if !overflow { return Int128(v) }
    let (wide, wideOverflow) = Int128(a).multipliedReportingOverflow(by: Int128(b))
    if wideOverflow { faberFail("integer overflow", 70) }
    return faberXChk(wide)
}

func faberXMulIntStore(_ a: Int, _ b: Int, _ pos: String, _ extra: String) -> Int {
    let (v, overflow) = a.multipliedReportingOverflow(by: b)
    if !overflow { return v }
    return faberXStore(faberXMulInt(a, b), Int.self, "i64", pos, extra)
}

func faberXSum<T: BinaryInteger>(_ values: [T]) -> Int128 {
    var total: Int128 = 0
    for value in values { total = faberXAdd(total, Int128(value)) }
    return total
}

func faberXAbs(_ a: Int128) -> Int128 { return faberXChk(a < 0 ? -a : a) }

func faberXPow(_ base: Int128, _ exponent: Int128) -> Int128 {
    if exponent < 0 { faberFail("integer power failed: negative exponent", 70) }
    var accumulator: Int128 = 1
    var b = base
    var e = exponent
    while e > 0 {
        if e % 2 != 0 { accumulator = faberXMul(accumulator, b) }
        e /= 2
        if e > 0 { b = faberXMul(b, b) }
    }
    return accumulator
}

func faberXDiv(_ a: Int128, _ b: Int128) -> Int128 {
    if b == 0 { faberFail("integer division failed", 70) }
    var q = a / b
    if a % b != 0 && ((a < 0) != (b < 0)) { q -= 1 }
    return faberXChk(q)
}

func faberXMod(_ a: Int128, _ b: Int128) -> Int128 {
    if b == 0 { faberFail("integer division failed", 70) }
    var r = a % b
    if r != 0 && ((r < 0) != (b < 0)) { r += b }
    return faberXChk(r)
}

func faberXShl(_ a: Int128, _ n: Int128) -> Int128 {
    if n < 0 { faberFail("negative shift count", 70) }
    if a == 0 { return 0 }
    if n > 64 { faberFail("integer overflow", 70) }
    let (v, o) = a.multipliedReportingOverflow(by: Int128(1) << n)
    if o { faberFail("integer overflow", 70) }
    return faberXChk(v)
}

func faberXShr(_ a: Int128, _ n: Int128) -> Int128 {
    if n < 0 { faberFail("negative shift count", 70) }
    if n >= 127 { return a < 0 ? -1 : 0 }
    return a >> n
}

func faberXAnd(_ a: Int128, _ b: Int128) -> Int128 { return faberXChk(a & b) }

func faberXOr(_ a: Int128, _ b: Int128) -> Int128 { return faberXChk(a | b) }

func faberXXor(_ a: Int128, _ b: Int128) -> Int128 { return faberXChk(a ^ b) }

func faberXNeg(_ a: Int128) -> Int128 { return faberXChk(-a) }

func faberXNot(_ a: Int128) -> Int128 { return faberXChk(-a - 1) }

func faberXAddWide(_ a: Int128, _ b: Int128) -> Int128 {
    let (v, o) = a.addingReportingOverflow(b)
    if o { faberFail("integer overflow", 70) }
    return v
}

func faberXSubWide(_ a: Int128, _ b: Int128) -> Int128 {
    let (v, o) = a.subtractingReportingOverflow(b)
    if o { faberFail("integer overflow", 70) }
    return v
}

func faberXMulWide(_ a: Int128, _ b: Int128) -> Int128 {
    let (v, o) = a.multipliedReportingOverflow(by: b)
    if o { faberFail("integer overflow", 70) }
    return v
}

func faberXDivWide(_ a: Int128, _ b: Int128) -> Int128 {
    if b == 0 { faberFail("integer division failed", 70) }
    if a == Int128.min && b == -1 { faberFail("integer overflow", 70) }
    var q = a / b
    if a % b != 0 && ((a < 0) != (b < 0)) { q -= 1 }
    return q
}

func faberXModWide(_ a: Int128, _ b: Int128) -> Int128 {
    if b == 0 { faberFail("integer division failed", 70) }
    if a == Int128.min && b == -1 { return 0 }
    var r = a % b
    if r != 0 && ((r < 0) != (b < 0)) { r += b }
    return r
}

func faberXShlWide(_ a: Int128, _ n: Int128) -> Int128 {
    if n < 0 { faberFail("negative shift count", 70) }
    if a == 0 { return 0 }
    if n > 126 { faberFail("integer overflow", 70) }
    let (v, o) = a.multipliedReportingOverflow(by: Int128(1) << n)
    if o { faberFail("integer overflow", 70) }
    return v
}

func faberXAndWide(_ a: Int128, _ b: Int128) -> Int128 { return a & b }

func faberXOrWide(_ a: Int128, _ b: Int128) -> Int128 { return a | b }

func faberXXorWide(_ a: Int128, _ b: Int128) -> Int128 { return a ^ b }

func faberXNegWide(_ a: Int128) -> Int128 {
    if a == Int128.min { faberFail("integer overflow", 70) }
    return -a
}

func faberXNotWide(_ a: Int128) -> Int128 { return ~a }

func faberXAbsWide(_ a: Int128) -> Int128 {
    if a == Int128.min { faberFail("integer overflow", 70) }
    return a < 0 ? -a : a
}

func faberXDivF<F: BinaryFloatingPoint>(_ a: Int128, _ b: Int128, _ ty: F.Type) -> F {
    if b == 0 { faberFail("integer division failed", 70) }
    return F(a) / F(b)
}

func faberXCmpF(_ a: Int128, _ f: Double) -> Int? {
    if f.isNaN { return nil }
    if f >= 170141183460469231731687303715884105728.0 { return -1 }
    if f < -170141183460469231731687303715884105728.0 { return 1 }
    let w = f.rounded(.towardZero)
    let wx = Int128(w)
    if a < wx { return -1 }
    if a > wx { return 1 }
    let fr = f - w
    if fr > 0 { return -1 }
    if fr < 0 { return 1 }
    return 0
}

func faberXLtF(_ a: Int128, _ f: Double) -> Bool { if let c = faberXCmpF(a, f) { return c < 0 }; return false }

func faberXLeF(_ a: Int128, _ f: Double) -> Bool { if let c = faberXCmpF(a, f) { return c <= 0 }; return false }

func faberXGtF(_ a: Int128, _ f: Double) -> Bool { if let c = faberXCmpF(a, f) { return c > 0 }; return false }

func faberXGeF(_ a: Int128, _ f: Double) -> Bool { if let c = faberXCmpF(a, f) { return c >= 0 }; return false }

func faberXEqF(_ a: Int128, _ f: Double) -> Bool { if let c = faberXCmpF(a, f) { return c == 0 }; return false }

// `≈` on integers: 10^9 * |a - b| <= max(|a|, |b|), exactly.
func faberXApprox(_ a: Int128, _ b: Int128) -> Bool {
    let distance = a > b ? UInt128(bitPattern: a &- b) : UInt128(bitPattern: b &- a)
    let am = a < 0 ? UInt128(bitPattern: 0 &- a) : UInt128(bitPattern: a)
    let bm = b < 0 ? UInt128(bitPattern: 0 &- b) : UInt128(bitPattern: b)
    let (scaled, overflow) = distance.multipliedReportingOverflow(by: 1000000000)
    if overflow { return false }
    return scaled <= (am > bm ? am : bm)
}

func faberXStore<T: FixedWidthInteger>(_ a: Int128, _ ty: T.Type, _ name: String, _ pos: String, _ extra: String) -> T {
    if let v = T(exactly: a) { return v }
    var msg = "\(a) does not fit in `\(name)` (\(pos))\(extra)"
    if a < 0 && !T.isSigned { msg += " (a negative value cannot be stored in an unsigned slot)" }
    msg += " (integer overflow)"
    faberFail(msg, 70)
}

func faberInfNarrowed<T: FixedWidthInteger>(_ value: Magnus, _ ty: T.Type) -> T? {
    if T.isSigned {
        if T.bitWidth <= 64 { return value.toInt64().flatMap { T(exactly: $0) } }
        return value.toInt128Words().flatMap {
            T(exactly: Int128(bitPattern: (UInt128(UInt64(bitPattern: $0.high)) << 64) | UInt128($0.low)))
        }
    }
    if T.bitWidth <= 64 { return value.toUInt64().flatMap { T(exactly: $0) } }
    return value.toUInt128Words().flatMap {
        T(exactly: (UInt128($0.high) << 64) | UInt128($0.low))
    }
}

func faberInfNarrow<T: FixedWidthInteger>(_ value: Magnus, _ ty: T.Type, _ name: String) -> T {
    if let narrowed = faberInfNarrowed(value, ty) { return narrowed }
    faberFail("integer conversion out of range", 65)
}

func faberInfStore<T: FixedWidthInteger>(_ value: Magnus, _ ty: T.Type, _ name: String, _ pos: String, _ extra: String) -> T {
    if let narrowed = faberInfNarrowed(value, ty) { return narrowed }
    var msg = "\(value) does not fit in `\(name)` (\(pos))\(extra)"
    if value.isNegative && !T.isSigned { msg += " (a negative value cannot be stored in an unsigned slot)" }
    faberFail(msg, 70)
}
"#;

/// Emit the exact-integer helper block.
pub(crate) fn generate_exact_int_helper(writer: &mut CodeWriter) {
    for line in HELPER.lines() {
        writer.writeln(line);
    }
}
