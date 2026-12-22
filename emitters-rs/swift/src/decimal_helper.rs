//! Exact decimal helpers for the Swift tier (D11.7, delivery rulings 19-20).
//!
//! An unstored decimal is an `Int128` carrier at its own scale
//! (`FaberDec`); `+ -` align scales, `*` adds scales, `/` rounds half-even at
//! the larger operand scale, every intermediate is bounded by the 128-bit
//! carrier, and only the store rounds half-even to scale 8 and traps outside
//! `Int64`. Mirrors `radix-mir-interpreter`'s `decimal` module, the golden
//! authority.

pub(crate) const DECIMAL_EXACT_HELPER: &str = r#"struct FaberDec {
    var c: Int128
    var s: Int
}

func faberDecMulChecked(_ a: Int128, _ b: Int128, _ message: String) -> Int128 {
    let (result, overflow) = a.multipliedReportingOverflow(by: b)
    if overflow { faberFail(message, 70) }
    return result
}

func faberDecPow10(_ digits: Int, _ message: String) -> Int128 {
    var result: Int128 = 1
    for _ in 0..<digits { result = faberDecMulChecked(result, 10, message) }
    return result
}

func faberDecOf(_ value: Int64) -> FaberDec {
    return FaberDec(c: Int128(value), s: 8)
}

func faberDecInt(_ value: Int128) -> FaberDec {
    return FaberDec(c: value, s: 0)
}

func faberDecNorm(_ carrier: Int128, _ scale: Int) -> FaberDec {
    var c = carrier
    var s = scale
    while s > 8 && c % 10 == 0 {
        c /= 10
        s -= 1
    }
    return FaberDec(c: c, s: s)
}

func faberDecAlign(_ a: FaberDec, _ b: FaberDec) -> (Int128, Int128, Int) {
    let s = max(a.s, b.s)
    let x = faberDecMulChecked(a.c, faberDecPow10(s - a.s, "integer overflow"), "integer overflow")
    let y = faberDecMulChecked(b.c, faberDecPow10(s - b.s, "integer overflow"), "integer overflow")
    return (x, y, s)
}

func faberDecAdd(_ a: FaberDec, _ b: FaberDec) -> FaberDec {
    let (x, y, s) = faberDecAlign(a, b)
    let (sum, overflow) = x.addingReportingOverflow(y)
    if overflow { faberFail("integer overflow", 70) }
    return faberDecNorm(sum, s)
}

func faberDecSub(_ a: FaberDec, _ b: FaberDec) -> FaberDec {
    let (x, y, s) = faberDecAlign(a, b)
    let (difference, overflow) = x.subtractingReportingOverflow(y)
    if overflow { faberFail("integer overflow", 70) }
    return faberDecNorm(difference, s)
}

func faberDecMul(_ a: FaberDec, _ b: FaberDec) -> FaberDec {
    return faberDecNorm(faberDecMulChecked(a.c, b.c, "integer overflow"), a.s + b.s)
}

func faberDecDiv(_ a: FaberDec, _ b: FaberDec) -> FaberDec {
    if b.c == 0 { faberFail("integer division failed", 70) }
    let s = max(a.s, b.s)
    let numerator = faberDecMulChecked(a.c, faberDecPow10(s + b.s - a.s, "integer division failed"), "integer division failed")
    return faberDecNorm(faberDecimalRhe(numerator, b.c), s)
}

func faberDecRem(_ a: FaberDec, _ b: FaberDec) -> FaberDec {
    let (x, y, s) = faberDecAlign(a, b)
    if y == 0 { faberFail("integer division failed", 70) }
    // Floor remainder (F9 ruling 29): the sign of the divisor, exact on the carriers.
    var r = x % y
    if r != 0 && ((r < 0) != (y < 0)) { r += y }
    return faberDecNorm(r, s)
}

func faberDecNeg(_ a: FaberDec) -> FaberDec {
    let (negated, overflow) = Int128(0).subtractingReportingOverflow(a.c)
    if overflow { faberFail("integer overflow", 70) }
    return faberDecNorm(negated, a.s)
}

func faberDecShift(_ a: FaberDec, _ b: FaberDec, _ right: Bool) -> FaberDec {
    guard a.s == 8, b.s == 8, let lhs = Int64(exactly: a.c), let rhs = Int64(exactly: b.c) else {
        faberFail("bitwise operand requires numer\u{75}s", 70)
    }
    if rhs < 0 { faberFail("negative shift count", 70) }
    if right {
        let result: Int128 = rhs >= 127 ? (lhs < 0 ? -1 : 0) : Int128(lhs) >> Int(rhs)
        return FaberDec(c: result, s: 8)
    }
    if lhs == 0 { return faberDecOf(0) }
    if rhs > 64 { faberFail("integer overflow", 70) }
    let (result, overflow) = Int128(lhs).multipliedReportingOverflow(by: Int128(1) << Int(rhs))
    if overflow || result < Int128(Int64.min) || result > Int128(UInt64.max) {
        faberFail("integer overflow", 70)
    }
    return FaberDec(c: result, s: 8)
}

func faberDecAbs(_ a: FaberDec) -> FaberDec {
    return a.c < 0 ? faberDecNeg(a) : a
}

func faberU128ISqrt(_ n: UInt128) -> UInt128 {
    if n < 2 { return n }
    var x = UInt128(1) << ((128 - n.leadingZeroBitCount + 1) / 2)
    while true {
        let y = (x + n / x) >> 1
        if y >= x { return x }
        x = y
    }
}

func faberDecSqrt(_ a: FaberDec) -> FaberDec {
    if a.c < 0 { faberFail("sqrt of negative float", 70) }
    if a.c == 0 { return faberDecNorm(0, a.s) }
    var factor: UInt128 = 1
    var fits = true
    for _ in 0..<a.s {
        let (next, overflow) = factor.multipliedReportingOverflow(by: 10)
        if overflow { fits = false; break }
        factor = next
    }
    if fits {
        let (scaled, overflow) = a.c.magnitude.multipliedReportingOverflow(by: factor)
        if !overflow {
            let root = faberU128ISqrt(scaled)
            let rem = scaled - root * root
            let rounded = root + (rem > root ? 1 : 0)
            if let carrier = Int128(exactly: rounded) {
                return faberDecNorm(carrier, a.s)
            }
        }
    }
    func bigTrim(_ x: inout [UInt64]) {
        while x.last == 0 { x.removeLast() }
    }
    func bigShl(_ x: inout [UInt64], _ shift: Int) {
        if x.isEmpty || shift == 0 { return }
        var carry: UInt64 = 0
        for i in 0..<x.count {
            let nextCarry = x[i] >> (64 - shift)
            x[i] = (x[i] << shift) | carry
            carry = nextCarry
        }
        if carry != 0 { x.append(carry) }
    }
    func bigCmp(_ x: [UInt64], _ y: [UInt64]) -> Int {
        if x.count != y.count { return x.count < y.count ? -1 : 1 }
        for i in stride(from: x.count - 1, through: 0, by: -1) {
            if x[i] != y[i] { return x[i] < y[i] ? -1 : 1 }
        }
        return 0
    }
    func bigSub(_ x: inout [UInt64], _ y: [UInt64]) {
        var borrow: UInt64 = 0
        for i in 0..<x.count {
            let yi = i < y.count ? y[i] : 0
            let (d1, b1) = x[i].subtractingReportingOverflow(yi)
            let (d2, b2) = d1.subtractingReportingOverflow(borrow)
            x[i] = d2
            borrow = (b1 || b2) ? 1 : 0
        }
        bigTrim(&x)
    }
    func bigAddOne(_ x: inout [UInt64]) {
        var carry: UInt64 = 1
        for i in 0..<x.count {
            let (sum, overflow) = x[i].addingReportingOverflow(carry)
            x[i] = sum
            carry = overflow ? 1 : 0
            if carry == 0 { return }
        }
        if carry != 0 { x.append(carry) }
    }
    let lo = UInt64(truncatingIfNeeded: a.c.magnitude)
    let hi = UInt64(truncatingIfNeeded: a.c.magnitude >> 64)
    var n: [UInt64] = hi == 0 ? [lo] : [lo, hi]
    for _ in 0..<a.s {
        var carry: UInt64 = 0
        for i in 0..<n.count {
            let p = n[i].multipliedFullWidth(by: 10)
            let (s, c1) = p.low.addingReportingOverflow(carry)
            n[i] = s
            carry = p.high &+ (c1 ? 1 : 0)
        }
        if carry != 0 { n.append(carry) }
    }
    bigTrim(&n)
    let top = n.count - 1
    let bits = top * 64 + (64 - n[top].leadingZeroBitCount)
    var root: [UInt64] = []
    var rem: [UInt64] = []
    var bit = (bits - 1) & ~1
    while bit >= 0 {
        let twoBits = (n[bit / 64] >> (bit % 64)) & 3
        bigShl(&rem, 2)
        if twoBits != 0 {
            if rem.isEmpty { rem = [twoBits] } else { rem[0] |= twoBits }
        }
        var trial = root
        bigShl(&trial, 2)
        if trial.isEmpty { trial = [1] } else { trial[0] |= 1 }
        bigShl(&root, 1)
        if bigCmp(rem, trial) >= 0 {
            bigSub(&rem, trial)
            if root.isEmpty { root = [1] } else { root[0] |= 1 }
        }
        bit -= 2
    }
    if bigCmp(rem, root) > 0 { bigAddOne(&root) }
    var scale = a.s
    while scale > 8 && !root.isEmpty {
        var q = [UInt64](repeating: 0, count: root.count)
        var r: UInt64 = 0
        for i in stride(from: root.count - 1, through: 0, by: -1) {
            let qr = UInt64(10).dividingFullWidth((r, root[i]))
            q[i] = qr.quotient
            r = qr.remainder
        }
        if r != 0 { break }
        bigTrim(&q)
        root = q
        scale -= 1
    }
    bigTrim(&root)
    if root.isEmpty { return faberDecNorm(0, scale) }
    if root.count > 2 { faberFail("integer overflow", 70) }
    let mag = UInt128(root[0]) | (root.count == 2 ? (UInt128(root[1]) << 64) : 0)
    guard let carrier = Int128(exactly: mag) else { faberFail("integer overflow", 70) }
    return faberDecNorm(carrier, scale)
}

func faberDecScaleUp(_ carrier: Int128, _ digits: Int) -> Int128? {
    var result = carrier
    for _ in 0..<digits {
        let (next, overflow) = result.multipliedReportingOverflow(by: 10)
        if overflow { return nil }
        result = next
    }
    return result
}

func faberDecCmp(_ a: FaberDec, _ b: FaberDec) -> Int {
    let s = max(a.s, b.s)
    guard let x = faberDecScaleUp(a.c, s - a.s) else { return a.c < 0 ? -1 : 1 }
    guard let y = faberDecScaleUp(b.c, s - b.s) else { return b.c < 0 ? 1 : -1 }
    return x < y ? -1 : (x > y ? 1 : 0)
}

func faberDecFmt(_ a: FaberDec) -> String {
    let digits = a.s
    var text = String(a.c.magnitude)
    if text.count < digits + 1 { text = String(repeating: "0", count: digits + 1 - text.count) + text }
    let integer = String(text.dropLast(digits))
    var fraction = String(text.suffix(digits))
    while fraction.hasSuffix("0") { fraction.removeLast() }
    let sign = a.c < 0 ? "-" : ""
    return fraction.isEmpty ? sign + integer : sign + integer + "." + fraction
}

func faberDecTryStore(_ a: FaberDec) -> Int64? {
    var rounded: Int128
    if a.s > 8 {
        var divisor: Int128 = 1
        for _ in 0..<(a.s - 8) {
            let (next, overflow) = divisor.multipliedReportingOverflow(by: 10)
            if overflow { return nil }
            divisor = next
        }
        rounded = faberDecimalRhe(a.c, divisor)
    } else {
        var factor: Int128 = 1
        for _ in 0..<(8 - a.s) { factor *= 10 }
        let (scaled, overflow) = a.c.multipliedReportingOverflow(by: factor)
        if overflow { return nil }
        rounded = scaled
    }
    return Int64(exactly: rounded)
}

func faberDecStore(_ a: FaberDec, _ at: String, _ inferred: String) -> Int64 {
    guard let value = faberDecTryStore(a) else {
        faberFail("\(faberDecFmt(a)) does not fit in `d64` (\(at))\(inferred)", 70)
    }
    return value
}

func faberDecRound(_ a: FaberDec) -> Int128 {
    return faberDecimalRhe(a.c, faberDecPow10(a.s, "integer overflow"))
}

func faberDecRoundFloor(_ a: FaberDec) -> Int128 {
    let d = faberDecPow10(a.s, "integer overflow")
    let q = a.c / d
    return a.c % d < 0 ? q - 1 : q
}

func faberDecRoundCeil(_ a: FaberDec) -> Int128 {
    let d = faberDecPow10(a.s, "integer overflow")
    let q = a.c / d
    return a.c % d > 0 ? q + 1 : q
}

func faberDecRoundTrunc(_ a: FaberDec) -> Int128 {
    return a.c / faberDecPow10(a.s, "integer overflow")
}

func faberDecToIntFloor(_ a: FaberDec) -> Int64 {
    guard let value = Int64(exactly: faberDecRoundFloor(a)) else {
        faberFail("decimal to integer conversion out of range", 65)
    }
    return value
}

func faberDecToIntCeil(_ a: FaberDec) -> Int64 {
    guard let value = Int64(exactly: faberDecRoundCeil(a)) else {
        faberFail("decimal to integer conversion out of range", 65)
    }
    return value
}

func faberDecToIntTrunc(_ a: FaberDec) -> Int64 {
    guard let value = Int64(exactly: faberDecRoundTrunc(a)) else {
        faberFail("decimal to integer conversion out of range", 65)
    }
    return value
}

func faberDecToInt(_ a: FaberDec) -> Int64 {
    guard let value = Int64(exactly: faberDecRound(a)) else {
        faberFail("decimal to integer conversion out of range", 65)
    }
    return value
}

func faberDecF64(_ a: FaberDec) -> Double {
    return Double(a.c) / Double(faberDecPow10(a.s, "integer overflow"))
}

func faberShl256(_ v: UInt128, _ shift: Int) -> (UInt128, UInt128) {
    if shift == 0 { return (0, v) }
    if shift < 128 { return (v >> UInt128(128 - shift), v << UInt128(shift)) }
    if shift == 128 { return (v, 0) }
    return (v << UInt128(shift - 128), 0)
}

func faberScaledFloatCmp(_ scaled: Int128, _ scale: Int128, _ float: Double) -> Int {
    if float >= 1.7014118346046923e38 { return -1 }
    if float <= -1.7014118346046923e38 { return 1 }
    if float < 0 && scaled != Int128.min { return -faberScaledFloatCmp(-scaled, scale, -float) }
    let floor = float.rounded(.down)
    let fraction = float - floor
    let whole = Int128(floor)
    var quotient = scaled / scale
    var remainder = scaled % scale
    if remainder != 0 && (remainder < 0) != (scale < 0) {
        quotient -= 1
        remainder += scale
    }
    if quotient != whole { return quotient < whole ? -1 : 1 }
    if fraction == 0 { return remainder == 0 ? 0 : 1 }
    if remainder == 0 { return -1 }
    let bits = fraction.bitPattern
    let exponent = Int((bits >> 52) & 0x7ff)
    let mantissa: UInt128
    let shift: Int
    if exponent == 0 {
        mantissa = UInt128(bits & ((UInt64(1) << 52) - 1))
        shift = 1074
    } else {
        mantissa = UInt128((bits & ((UInt64(1) << 52) - 1)) | (UInt64(1) << 52))
        shift = 1075 - exponent
    }
    let rem = UInt128(remainder)
    let sc = UInt128(scale)
    let leftBits = (128 - rem.leadingZeroBitCount) + shift
    let rightBits = (128 - mantissa.leadingZeroBitCount) + (128 - sc.leadingZeroBitCount)
    if leftBits > rightBits { return 1 }
    if leftBits + 1 < rightBits { return -1 }
    let left = faberShl256(rem, shift)
    let product = mantissa.multipliedFullWidth(by: sc)
    let right = (product.high, product.low)
    if left.0 != right.0 { return left.0 < right.0 ? -1 : 1 }
    if left.1 != right.1 { return left.1 < right.1 ? -1 : 1 }
    return 0
}

func faberDecFloatCmp(_ a: FaberDec, _ f: Double) -> Int {
    if f.isNaN { return 2 }
    if f == .infinity { return -1 }
    if f == -.infinity { return 1 }
    return faberScaledFloatCmp(a.c, faberDecPow10(a.s, "integer overflow"), f)
}

func faberDecFmtList(_ values: [Int64]) -> String {
    return "[" + values.map { faberDecFmt(faberDecOf($0)) }.joined(separator: ", ") + "]"
}
"#;

#[cfg(test)]
#[path = "decimal_helper_test.rs"]
mod tests;
