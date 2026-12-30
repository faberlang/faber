//! Swift runtime helpers for the unbounded integer `inf`.
//!
//! `inf` is carried by `FaberRuntime.Magnus`, whose checked operations throw
//! `MagnusError` instead of trapping. These thin wrappers turn the throwing
//! operations (and the size ceilings the runner applies) into the same trap
//! text as the runner: `/` and `%` name the division fault, a negative shift
//! or exponent names its own fault, and a ceiling failure names the operation
//! that would have grown past the runner's 2^31-bit limit.

const HELPER: &str = r#"let faberMCeilingBits: UInt64 = 2147483648

func faberMCeiling(_ operation: String) -> Never {
    faberFail(
        "inf size exhausted in \(operation): the value would exceed the runner ceiling of 2147483648 bits",
        70)
}

func faberMBig(_ text: String) -> Magnus {
    (try? Magnus.parse(text)) ?? Magnus.zero()
}

func faberMMul(_ a: Magnus, _ b: Magnus) -> Magnus {
    do { return try a.multipliedWithin(b, ceilingBits: faberMCeilingBits) }
    catch { faberMCeiling("multiplication") }
}

func faberMDiv(_ a: Magnus, _ b: Magnus) -> Magnus {
    do { return try a.dividedFloor(by: b) }
    catch { faberFail("integer division failed", 70) }
}

func faberMRem(_ a: Magnus, _ b: Magnus) -> Magnus {
    do { return try a.remainderFloor(dividingBy: b) }
    catch { faberFail("integer division failed", 70) }
}

// `÷` on `inf` operands is true division in `Double`; a zero divisor is the
// same division trap the quotient and remainder paths raise.
func faberMTrueDiv(_ a: Magnus, _ b: Magnus) -> Double {
    if b.isZero { faberFail("integer division failed", 70) }
    return a.toDouble() / b.toDouble()
}

func faberMPow(_ a: Magnus, _ b: Magnus) -> Magnus {
    do { return try a.power(b, ceilingBits: faberMCeilingBits) }
    catch MagnusError.negativeExponent { faberFail("integer power failed: negative exponent", 70) }
    catch { faberMCeiling("multiplication") }
}

func faberMShl(_ a: Magnus, _ n: Magnus) -> Magnus {
    if n.isNegative { faberFail("negative shift count", 70) }
    guard let count = n.toUInt64() else {
        if a.isZero { return Magnus.zero() }
        faberMCeiling("shift")
    }
    do { return try a.shiftLeft(count, ceilingBits: faberMCeilingBits) }
    catch { faberMCeiling("shift") }
}

func faberMShr(_ a: Magnus, _ n: Magnus) -> Magnus {
    if n.isNegative { faberFail("negative shift count", 70) }
    return a.shiftRight(n.toUInt64() ?? UInt64.max)
}

// `≈` between `inf` operands is the exact integer tolerance rule:
// 10^9 * |a - b| <= max(|a|, |b|).
func faberMApprox(_ a: Magnus, _ b: Magnus) -> Bool {
    let distance = a > b ? a - b : b - a
    let (am, bm) = (a < 0 ? -a : a, b < 0 ? -b : b)
    return 1000000000 * distance <= (am > bm ? am : bm)
}

// Compare `inf` against a float exactly: past the float's integer part the
// fraction decides, never a rounding of the integer to `Double`.
func faberMCmpF(_ a: Magnus, _ f: Double) -> Int? {
    if f.isNaN { return nil }
    if f == .infinity { return -1 }
    if f == -.infinity { return 1 }
    let whole = (try? Magnus.fromDouble(f)) ?? Magnus.zero()
    if a < whole { return -1 }
    if a > whole { return 1 }
    let fraction = f - f.rounded(.towardZero)
    if fraction > 0 { return -1 }
    if fraction < 0 { return 1 }
    return 0
}

func faberMLtF(_ a: Magnus, _ f: Double) -> Bool { if let c = faberMCmpF(a, f) { return c < 0 }; return false }

func faberMLeF(_ a: Magnus, _ f: Double) -> Bool { if let c = faberMCmpF(a, f) { return c <= 0 }; return false }

func faberMGtF(_ a: Magnus, _ f: Double) -> Bool { if let c = faberMCmpF(a, f) { return c > 0 }; return false }

func faberMGeF(_ a: Magnus, _ f: Double) -> Bool { if let c = faberMCmpF(a, f) { return c >= 0 }; return false }

func faberMEqF(_ a: Magnus, _ f: Double) -> Bool { if let c = faberMCmpF(a, f) { return c == 0 }; return false }

// Compare an `inf` against a decimal's exact scaled carrier: `a * 10^scale`
// against `scaled`, never a rounding of either side to `Double`.
func faberMCmpDec(_ a: Magnus, _ scaled: Int128, _ scale: Int) -> Int {
    var factor = Magnus.one()
    let ten = Magnus(10 as Int64)
    for _ in 0..<max(0, scale) { factor = factor * ten }
    let left = a * factor
    let right = Magnus(
        signedHigh: Int64(truncatingIfNeeded: scaled >> 64),
        low: UInt64(truncatingIfNeeded: scaled))
    if left < right { return -1 }
    if left > right { return 1 }
    return 0
}

// Text of any length at an optional radix. The sign is not a digit, and the
// runner's parse ceiling refuses an oversized token before parsing.
func faberMParse(_ text: String, _ base: Int) -> Magnus? {
    let bytes = text.utf8
    let hasSign = bytes.first == 45 || bytes.first == 43
    if bytes.count - (hasSign ? 1 : 0) > 131072 {
        faberFail(
            "inf size exhausted in text to inf: the digit token exceeds the runner ceiling of 131072 digits",
            70)
    }
    return try? Magnus.parse(text, base: base)
}

// Minimal two's-complement bytes of any length, in either order.
func faberMFromBytes(_ bytes: [UInt8], _ bigEndian: Bool) -> Magnus {
    return bigEndian ? Magnus.fromBytesBigEndian(bytes) : Magnus.fromBytesLittleEndian(bytes)
}

func faberMToBytes(_ value: Magnus, _ bigEndian: Bool) -> [UInt8] {
    return bigEndian ? value.toBytesBigEndian() : value.toBytesLittleEndian()
}

// A finite float enters `inf` under a rounding rule; NaN and ±∞ fail.
func faberMFromDouble(_ value: Double, _ rule: String) -> Magnus? {
    guard value.isFinite else { return nil }
    let rounded: Double
    switch rule {
    case "half_even": rounded = value.rounded(.toNearestOrEven)
    case "floor": rounded = value.rounded(.down)
    case "ceil": rounded = value.rounded(.up)
    default: rounded = value.rounded(.towardZero)
    }
    return try? Magnus.fromDouble(rounded)
}

// `inf ↦ d64`: scale-eight carrier, range-checked against Int64.
func faberMToDec(_ value: Magnus) -> Int64? {
    guard let whole = value.toInt64() else { return nil }
    let (scaled, overflow) = whole.multipliedReportingOverflow(by: 100000000)
    return overflow ? nil : scaled
}

// `inf ↦ wrapping<W>`: the low W bits, signed or unsigned.
func faberMWrap<T: FixedWidthInteger>(_ value: Magnus, _ ty: T.Type) -> T {
    let words = value.lowUInt128WordsWrapping()
    if T.bitWidth <= 64 { return T(truncatingIfNeeded: words.low) }
    return T(truncatingIfNeeded: (UInt128(words.high) << 64) | UInt128(words.low))
}

// `inf ↦ saturating<W>`: clamp the whole value without narrowing first.
func faberMClamp<T: FixedWidthInteger>(_ value: Magnus, _ ty: T.Type) -> T {
    if T.bitWidth > 64 {
        if T.isSigned {
            if let words = value.toInt128Words() {
                let wide = Int128(bitPattern: (UInt128(UInt64(bitPattern: words.high)) << 64) | UInt128(words.low))
                if let exact = T(exactly: wide) { return exact }
            }
            return value.isNegative ? T.min : T.max
        }
        if value.isNegative { return 0 }
        if let words = value.toUInt128Words() {
            let wide = (UInt128(words.high) << 64) | UInt128(words.low)
            if let exact = T(exactly: wide) { return exact }
        }
        return T.max
    }
    if value.isNegative {
        if let whole = value.toInt64() { return T(clamping: whole) }
        return T.min
    }
    if let whole = value.toUInt64() { return T(clamping: whole) }
    return T.max
}

// `x ↦ ascii<N> via hex|bin|oct`: zero-padded digits, or nil past N.
func faberMPack(_ value: Magnus, _ base: Int, _ width: Int) -> String? {
    let digits = value.toString(base: base)
    if digits.count > width { return nil }
    return String(repeating: "0", count: width - digits.count) + digits
}

"#;

/// `valor ↦ inf` accepts an integer carrier of any length. Emitted only when
/// both the `Magnus` and `FaberValor` helper blocks are present.
const VALOR_MAGNUS_HELPER: &str = r#"func faberValorMagnus(_ value: FaberValor) -> Magnus? {
    switch value {
    case .magnus(let big): return big
    case .numerus(let whole): return Magnus(
        signedHigh: Int64(truncatingIfNeeded: whole >> 64),
        low: UInt64(truncatingIfNeeded: whole))
    default: return nil
    }
}
"#;

/// Emit the unbounded-integer helper block.
pub(crate) fn generate_magnus_helper(writer: &mut radix_codegen_shared::CodeWriter) {
    for line in HELPER.lines() {
        writer.writeln(line);
    }
}

/// Emit the `valor → inf` unwrap beside the `Magnus` block.
pub(crate) fn generate_valor_magnus_helper(writer: &mut radix_codegen_shared::CodeWriter) {
    for line in VALOR_MAGNUS_HELPER.lines() {
        writer.writeln(line);
    }
}
