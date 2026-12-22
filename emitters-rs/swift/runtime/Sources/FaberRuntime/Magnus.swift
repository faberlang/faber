import Foundation

public enum MagnusError: Swift.Error, Equatable, CustomStringConvertible {
  case divisionByZero
  case negativeExponent
  case negativeShift
  case notFinite
  case malformed
  case ceilingExceeded
  case unrepresentable

  public var description: String {
    switch self {
    case .divisionByZero: return "division by zero"
    case .negativeExponent: return "negative exponent"
    case .negativeShift: return "negative shift count"
    case .notFinite: return "NaN or infinity has no integer value"
    case .malformed: return "malformed integer text"
    case .ceilingExceeded: return "integer size ceiling exceeded"
    case .unrepresentable: return "integer size is not representable"
    }
  }
}

public enum Radix: Int, CaseIterable {
  case bin = 2
  case oct = 8
  case dec = 10
  case hex = 16
}

/// Exact signed arbitrary-precision integer for generated Swift programs.
///
/// Magnus stores a sign and little-endian base-2^32 magnitude limbs. Its public
/// operations mirror `handroll::Magnus`: zero has one canonical representation,
/// division and right shifts floor, and bitwise operations use infinite two's
/// complement. Unbounded operations may allocate in proportion to their result.
public struct Magnus: Hashable, Comparable, CustomStringConvertible, ExpressibleByIntegerLiteral {
  private var negative: Bool
  /// Base-2^32 limbs, least significant first. Empty magnitude is zero.
  private var magnitude: [UInt32]

  public init(integerLiteral value: Int64) {
    self.init(value)
  }

  public init() {
    negative = false
    magnitude = []
  }

  public init(_ value: Int64) {
    negative = value < 0
    let mag = value.magnitude
    magnitude = Self.normalized([
      UInt32(truncatingIfNeeded: mag), UInt32(truncatingIfNeeded: mag >> 32),
    ])
    if magnitude.isEmpty { negative = false }
  }

  public init(_ value: UInt64) {
    negative = false
    magnitude = Self.normalized([
      UInt32(truncatingIfNeeded: value), UInt32(truncatingIfNeeded: value >> 32),
    ])
  }

  /// Construct from the exact two-word representation of a `u128`.
  public init(unsignedHigh high: UInt64, low: UInt64) {
    negative = false
    magnitude = Self.normalized([
      UInt32(truncatingIfNeeded: low), UInt32(truncatingIfNeeded: low >> 32),
      UInt32(truncatingIfNeeded: high), UInt32(truncatingIfNeeded: high >> 32),
    ])
  }

  /// Construct from the exact two's-complement two-word representation of an `i128`.
  public init(signedHigh high: Int64, low: UInt64) {
    let isNegative = high < 0
    let hi = UInt64(bitPattern: high)
    if isNegative {
      let lowMagnitude = ~low &+ 1
      let highMagnitude = ~hi &+ (low == 0 ? 1 : 0)
      self.init(
        negative: true,
        magnitude: [
          UInt32(truncatingIfNeeded: lowMagnitude), UInt32(truncatingIfNeeded: lowMagnitude >> 32),
          UInt32(truncatingIfNeeded: highMagnitude),
          UInt32(truncatingIfNeeded: highMagnitude >> 32),
        ])
    } else {
      self.init(unsignedHigh: hi, low: low)
    }
  }

  public static func zero() -> Magnus { Magnus() }
  public static func one() -> Magnus { Magnus(1 as Int64) }
  public var isZero: Bool { magnitude.isEmpty }
  public var isNegative: Bool { negative }
  public var isOdd: Bool { (magnitude.first ?? 0) & 1 == 1 }
  public var signum: Int8 { isZero ? 0 : (negative ? -1 : 1) }
  public var bitLength: UInt64 { Self.bitLength(magnitude) }
  public var description: String { toString(radix: .dec) }

  public func exceedsCeiling(_ ceilingBits: UInt64) -> Bool { bitLength > ceilingBits }
  public func absoluteValue() -> Magnus { Magnus(negative: false, magnitude: magnitude) }

  public func toUInt128Words() -> (high: UInt64, low: UInt64)? {
    guard !negative, magnitude.count <= 4 else { return nil }
    return (word(at: 2) | (word(at: 3) << 32), word(at: 0) | (word(at: 1) << 32))
  }

  public func toInt128Words() -> (high: Int64, low: UInt64)? {
    guard magnitude.count <= 4 else { return nil }
    let low = word(at: 0) | (word(at: 1) << 32)
    let high = word(at: 2) | (word(at: 3) << 32)
    if negative {
      let limitHigh: UInt64 = 1 << 63
      guard high < limitHigh || (high == limitHigh && low == 0) else { return nil }
      let lowBits = ~low &+ 1
      let highBits = ~high &+ (low == 0 ? 1 : 0)
      return (Int64(bitPattern: highBits), lowBits)
    }
    guard high >> 63 == 0 else { return nil }
    return (Int64(bitPattern: high), low)
  }

  public func toUInt64() -> UInt64? {
    guard !negative, magnitude.count <= 2 else { return nil }
    return word(at: 0) | (word(at: 1) << 32)
  }

  public func toInt64() -> Int64? {
    guard magnitude.count <= 2 else { return nil }
    let mag = word(at: 0) | (word(at: 1) << 32)
    if negative {
      guard mag <= UInt64(Int64.max) + 1 else { return nil }
      return Int64(bitPattern: 0 &- mag)
    }
    guard mag <= UInt64(Int64.max) else { return nil }
    return Int64(mag)
  }

  /// Low 128 bits of the infinite two's-complement representation.
  public func lowUInt128WordsWrapping() -> (high: UInt64, low: UInt64) {
    let low = word(at: 0) | (word(at: 1) << 32)
    let high = word(at: 2) | (word(at: 3) << 32)
    guard negative else { return (high, low) }
    let lo = 0 &- low
    return (0 &- high &- (low == 0 ? 0 : 1), lo)
  }

  public static func fromDouble(_ value: Double) throws -> Magnus {
    guard value.isFinite else { throw MagnusError.notFinite }
    let bits = value.bitPattern
    let isNegative = bits >> 63 != 0
    let exponent = Int((bits >> 52) & 0x7ff)
    if exponent == 0 { return .zero() }
    let mantissa = (bits & ((1 << 52) - 1)) | (1 << 52)
    let shift = exponent - 1023 - 52
    var result = Magnus(mantissa)
    result = shift >= 0 ? try result.shiftLeft(UInt64(shift)) : result.shiftRight(UInt64(-shift))
    return isNegative ? -result : result
  }

  public func toDouble() -> Double {
    let bits = bitLength
    if bits == 0 { return 0 }
    var value: Double
    if bits <= 64 {
      value = Double(word(at: 0) | (word(at: 1) << 32))
    } else if bits > 1024 {
      value = .infinity
    } else {
      let drop = Int(bits - 64)
      let topLimbs = Self.shiftRight(magnitude, by: drop)
      var top = UInt64(topLimbs.first ?? 0) | (UInt64(topLimbs.dropFirst().first ?? 0) << 32)
      if Self.trailingZeroCount(magnitude) < bits - 64 { top |= 1 }
      value = Double(top) * pow(2.0, Double(bits - 64))
    }
    return negative ? -value : value
  }

  public static func parse(_ text: String, radix: Radix = .dec) throws -> Magnus {
    try parse(text, base: radix.rawValue)
  }

  /// Parse an optional sign and ASCII digits in base 2...36.
  public static func parse(_ text: String, base: Int) throws -> Magnus {
    guard (2...36).contains(base) else { throw MagnusError.malformed }
    let bytes = Array(text.utf8)
    guard !bytes.isEmpty else { throw MagnusError.malformed }
    var start = 0
    var isNegative = false
    if bytes[0] == 45 || bytes[0] == 43 {
      isNegative = bytes[0] == 45
      start = 1
    }
    guard start < bytes.count else { throw MagnusError.malformed }
    var value = Magnus.zero()
    for byte in bytes[start...] {
      let digit: Int
      switch byte {
      case 48...57: digit = Int(byte - 48)
      case 65...90: digit = Int(byte - 65) + 10
      case 97...122: digit = Int(byte - 97) + 10
      default: throw MagnusError.malformed
      }
      guard digit < base else { throw MagnusError.malformed }
      value = Magnus(
        negative: false,
        magnitude: Self.addMagnitude(
          Self.multiplyMagnitude(value.magnitude, by: UInt32(base)), [UInt32(digit)]))
    }
    return Magnus(negative: isNegative, magnitude: value.magnitude)
  }

  public func toString(radix: Radix = .dec) -> String { toString(base: radix.rawValue) }

  public func toString(base: Int) -> String {
    precondition((2...36).contains(base), "invalid Magnus radix")
    guard !magnitude.isEmpty else { return "0" }
    if base == 2 || base == 8 || base == 16 {
      let perDigit = base == 2 ? 1 : (base == 8 ? 3 : 4)
      let count = (Int(bitLength) + perDigit - 1) / perDigit
      let digits = Array("0123456789abcdefghijklmnopqrstuvwxyz")
      var text = String()
      text.reserveCapacity(count + (negative ? 1 : 0))
      for index in stride(from: count - 1, through: 0, by: -1) {
        var digit = 0
        for bit in stride(from: perDigit - 1, through: 0, by: -1) {
          digit = (digit << 1) | (Self.getBit(magnitude, index * perDigit + bit) ? 1 : 0)
        }
        text.append(digits[digit])
      }
      return negative ? "-" + text : text
    }
    let digits = Array("0123456789abcdefghijklmnopqrstuvwxyz")
    var rest = magnitude
    var text = String()
    text.reserveCapacity(Int(bitLength) + (negative ? 1 : 0))
    while !rest.isEmpty {
      let digit = Self.divideSmall(&rest, UInt32(base))
      text.append(digits[Int(digit)])
    }
    text = String(text.reversed())
    if negative { text.insert("-", at: text.startIndex) }
    return text
  }

  public func multipliedWithin(_ other: Magnus, ceilingBits: UInt64) throws -> Magnus {
    if !isZero && !other.isZero {
      let least =
        bitLength.addingReportingOverflow(other.bitLength).overflow
        ? UInt64.max : bitLength + other.bitLength
      if least.saturatingSubtract(1) > ceilingBits { throw MagnusError.ceilingExceeded }
    }
    let result = self * other
    guard !result.exceedsCeiling(ceilingBits) else { throw MagnusError.ceilingExceeded }
    return result
  }

  public func quotientAndRemainderFloor(dividingBy divisor: Magnus) throws -> (
    quotient: Magnus, remainder: Magnus
  ) {
    guard !divisor.isZero else { throw MagnusError.divisionByZero }
    let (q, r) = Self.divideMagnitude(magnitude, divisor.magnitude)
    let sameSign = negative == divisor.negative
    if r.isEmpty { return (Magnus(negative: !sameSign, magnitude: q), .zero()) }
    if sameSign {
      return (
        Magnus(negative: false, magnitude: q), Magnus(negative: divisor.negative, magnitude: r)
      )
    }
    return (
      Magnus(negative: true, magnitude: Self.addMagnitude(q, [1])),
      Magnus(negative: divisor.negative, magnitude: Self.subtractMagnitude(divisor.magnitude, r))
    )
  }

  public func dividedFloor(by divisor: Magnus) throws -> Magnus {
    try quotientAndRemainderFloor(dividingBy: divisor).quotient
  }
  public func remainderFloor(dividingBy divisor: Magnus) throws -> Magnus {
    try quotientAndRemainderFloor(dividingBy: divisor).remainder
  }

  public func power(_ exponent: Magnus) throws -> Magnus {
    try power(exponent, ceilingBits: UInt64.max)
  }

  public func power(_ exponent: Magnus, ceilingBits: UInt64) throws -> Magnus {
    guard !exponent.negative else { throw MagnusError.negativeExponent }
    if exponent.isZero { return .one() }
    let small = isZero || magnitude == [1]
    guard let count = exponent.toUInt64() else {
      guard small else { throw MagnusError.unrepresentable }
      return negative && exponent.isOdd ? self : absoluteValue()
    }
    if small { return negative && count & 1 == 1 ? self : absoluteValue() }
    let (lower, overflow) = (bitLength - 1).multipliedReportingOverflow(by: count)
    let least = overflow ? UInt64.max : (lower == UInt64.max ? UInt64.max : lower + 1)
    guard least <= ceilingBits else { throw MagnusError.ceilingExceeded }
    var result = Magnus.one()
    var base = self
    var power = count
    while power > 0 {
      if power & 1 == 1 { result = result * base }
      power >>= 1
      if power > 0 { base = base * base }
    }
    guard !result.exceedsCeiling(ceilingBits) else { throw MagnusError.ceilingExceeded }
    return result
  }

  public func shiftLeft(_ count: UInt64) throws -> Magnus {
    if isZero { return .zero() }
    guard count <= UInt64(Int.max) else { throw MagnusError.unrepresentable }
    let (newBits, overflow) = bitLength.addingReportingOverflow(count)
    guard !overflow, newBits <= UInt64(Int.max) else { throw MagnusError.unrepresentable }
    return Magnus(negative: negative, magnitude: Self.shiftLeft(magnitude, by: Int(count)))
  }

  public func shiftLeft(_ count: UInt64, ceilingBits: UInt64) throws -> Magnus {
    if !isZero {
      let (estimated, overflow) = bitLength.addingReportingOverflow(count)
      if overflow || estimated > ceilingBits { throw MagnusError.ceilingExceeded }
    }
    return try shiftLeft(count)
  }

  public func shiftRight(_ count: UInt64) -> Magnus {
    let n = count > UInt64(Int.max) ? Int.max : Int(count)
    if !negative { return Magnus(negative: false, magnitude: Self.shiftRight(magnitude, by: n)) }
    let reduced = Self.subtractMagnitude(magnitude, [1])
    return Magnus(
      negative: true, magnitude: Self.addMagnitude(Self.shiftRight(reduced, by: n), [1]))
  }

  public func shiftLeft(by count: Magnus) throws -> Magnus {
    guard !count.negative else { throw MagnusError.negativeShift }
    if isZero { return .zero() }
    guard let n = count.toUInt64() else { throw MagnusError.unrepresentable }
    return try shiftLeft(n)
  }

  public func shiftRight(by count: Magnus) throws -> Magnus {
    guard !count.negative else { throw MagnusError.negativeShift }
    return shiftRight(count.toUInt64() ?? UInt64.max)
  }

  public func bitwiseAnd(_ other: Magnus) -> Magnus { bitwise(other, &) }
  public func bitwiseOr(_ other: Magnus) -> Magnus { bitwise(other, |) }
  public func bitwiseXor(_ other: Magnus) -> Magnus { bitwise(other, ^) }
  public func bitwiseNot() -> Magnus { -self - Magnus(1 as Int64) }

  public func toBytesBigEndian() -> [UInt8] { Array(toBytesLittleEndian().reversed()) }

  public func toBytesLittleEndian() -> [UInt8] {
    var limbs = magnitude + [UInt32](repeating: 0, count: 1)
    if negative { Self.negateTwos(&limbs) }
    var bytes = limbs.flatMap { value in
      [
        UInt8(truncatingIfNeeded: value), UInt8(truncatingIfNeeded: value >> 8),
        UInt8(truncatingIfNeeded: value >> 16), UInt8(truncatingIfNeeded: value >> 24),
      ]
    }
    while bytes.count > 1 {
      let top = bytes[bytes.count - 1]
      let nextNegative = bytes[bytes.count - 2] & 0x80 != 0
      if (top == 0 && !nextNegative) || (top == 0xff && nextNegative) {
        bytes.removeLast()
      } else {
        break
      }
    }
    return bytes
  }

  public static func fromBytesBigEndian(_ bytes: [UInt8]) -> Magnus {
    fromBytesLittleEndian(Array(bytes.reversed()))
  }

  public static func fromBytesLittleEndian(_ bytes: [UInt8]) -> Magnus {
    guard let top = bytes.last else { return .zero() }
    let fill: UInt8 = top & 0x80 == 0 ? 0 : 0xff
    var padded = bytes
    while padded.count % 4 != 0 { padded.append(fill) }
    var limbs: [UInt32] = []
    for start in stride(from: 0, to: padded.count, by: 4) {
      limbs.append(
        UInt32(padded[start]) | (UInt32(padded[start + 1]) << 8) | (UInt32(padded[start + 2]) << 16)
          | (UInt32(padded[start + 3]) << 24))
    }
    let isNegative = limbs.last.map { $0 >> 31 != 0 } ?? false
    if isNegative { Self.negateTwos(&limbs) }
    return Magnus(negative: isNegative, magnitude: limbs)
  }

  public static func < (lhs: Magnus, rhs: Magnus) -> Bool {
    if lhs.negative != rhs.negative { return lhs.negative }
    let comparison = compareMagnitude(lhs.magnitude, rhs.magnitude)
    return lhs.negative ? comparison > 0 : comparison < 0
  }

  public static func + (lhs: Magnus, rhs: Magnus) -> Magnus {
    if lhs.negative == rhs.negative {
      return Magnus(negative: lhs.negative, magnitude: addMagnitude(lhs.magnitude, rhs.magnitude))
    }
    let order = compareMagnitude(lhs.magnitude, rhs.magnitude)
    if order == 0 { return .zero() }
    return order > 0
      ? Magnus(negative: lhs.negative, magnitude: subtractMagnitude(lhs.magnitude, rhs.magnitude))
      : Magnus(negative: rhs.negative, magnitude: subtractMagnitude(rhs.magnitude, lhs.magnitude))
  }

  public static func - (lhs: Magnus, rhs: Magnus) -> Magnus { lhs + (-rhs) }

  public static func * (lhs: Magnus, rhs: Magnus) -> Magnus {
    Magnus(
      negative: lhs.negative != rhs.negative,
      magnitude: multiplyMagnitude(lhs.magnitude, rhs.magnitude))
  }

  public static prefix func - (value: Magnus) -> Magnus {
    Magnus(negative: !value.negative, magnitude: value.magnitude)
  }

  private init(negative: Bool, magnitude: [UInt32]) {
    self.magnitude = Self.normalized(magnitude)
    self.negative = negative && !self.magnitude.isEmpty
  }

  private func word(at index: Int) -> UInt64 {
    index < magnitude.count ? UInt64(magnitude[index]) : 0
  }

  private func bitwise(_ other: Magnus, _ operation: (UInt32, UInt32) -> UInt32) -> Magnus {
    let width = max(magnitude.count, other.magnitude.count) + 1
    var left = twosComplement(width: width)
    let right = other.twosComplement(width: width)
    for index in left.indices { left[index] = operation(left[index], right[index]) }
    let isNegative = left.last.map { $0 >> 31 != 0 } ?? false
    if isNegative { Self.negateTwos(&left) }
    return Magnus(negative: isNegative, magnitude: left)
  }

  private func twosComplement(width: Int) -> [UInt32] {
    var value = magnitude
    value += [UInt32](repeating: 0, count: max(0, width - value.count))
    if negative { Self.negateTwos(&value) }
    return value
  }

  private static func normalized(_ source: [UInt32]) -> [UInt32] {
    var result = source
    while result.last == 0 { result.removeLast() }
    return result
  }

  private static func compareMagnitude(_ lhs: [UInt32], _ rhs: [UInt32]) -> Int {
    if lhs.count != rhs.count { return lhs.count < rhs.count ? -1 : 1 }
    for index in lhs.indices.reversed() where lhs[index] != rhs[index] {
      return lhs[index] < rhs[index] ? -1 : 1
    }
    return 0
  }

  private static func addMagnitude(_ lhs: [UInt32], _ rhs: [UInt32]) -> [UInt32] {
    let n = max(lhs.count, rhs.count)
    var out = [UInt32]()
    out.reserveCapacity(n + 1)
    var carry: UInt64 = 0
    for i in 0..<n {
      let sum = UInt64(i < lhs.count ? lhs[i] : 0) + UInt64(i < rhs.count ? rhs[i] : 0) + carry
      out.append(UInt32(truncatingIfNeeded: sum))
      carry = sum >> 32
    }
    if carry != 0 { out.append(UInt32(carry)) }
    return out
  }

  /// Preconditions: lhs >= rhs.
  private static func subtractMagnitude(_ lhs: [UInt32], _ rhs: [UInt32]) -> [UInt32] {
    var out = lhs
    var borrow: UInt64 = 0
    for i in lhs.indices {
      let a = UInt64(lhs[i])
      let b = UInt64(i < rhs.count ? rhs[i] : 0) + borrow
      out[i] = UInt32(truncatingIfNeeded: a &- b)
      borrow = a < b ? 1 : 0
    }
    return normalized(out)
  }

  private static func multiplyMagnitude(_ lhs: [UInt32], _ rhs: [UInt32]) -> [UInt32] {
    guard !lhs.isEmpty && !rhs.isEmpty else { return [] }
    var out = [UInt32](repeating: 0, count: lhs.count + rhs.count)
    for i in lhs.indices {
      var carry: UInt64 = 0
      for j in rhs.indices {
        let index = i + j
        let product = UInt64(lhs[i]) * UInt64(rhs[j]) + UInt64(out[index]) + carry
        out[index] = UInt32(truncatingIfNeeded: product)
        carry = product >> 32
      }
      var index = i + rhs.count
      while carry != 0 && index < out.count {
        let sum = UInt64(out[index]) + carry
        out[index] = UInt32(truncatingIfNeeded: sum)
        carry = sum >> 32
        index += 1
      }
    }
    return normalized(out)
  }

  private static func multiplyMagnitude(_ value: [UInt32], by multiplier: UInt32) -> [UInt32] {
    guard multiplier != 0 && !value.isEmpty else { return [] }
    var out = [UInt32]()
    out.reserveCapacity(value.count + 1)
    var carry: UInt64 = 0
    for limb in value {
      let product = UInt64(limb) * UInt64(multiplier) + carry
      out.append(UInt32(truncatingIfNeeded: product))
      carry = product >> 32
    }
    if carry != 0 { out.append(UInt32(carry)) }
    return out
  }

  private static func divideSmall(_ value: inout [UInt32], _ divisor: UInt32) -> UInt32 {
    var remainder: UInt64 = 0
    for index in value.indices.reversed() {
      let dividend = (remainder << 32) | UInt64(value[index])
      value[index] = UInt32(dividend / UInt64(divisor))
      remainder = dividend % UInt64(divisor)
    }
    value = normalized(value)
    return UInt32(remainder)
  }

  private static func divideMagnitude(_ dividend: [UInt32], _ divisor: [UInt32]) -> (
    [UInt32], [UInt32]
  ) {
    guard !divisor.isEmpty else { return ([], []) }
    guard compareMagnitude(dividend, divisor) >= 0 else { return ([], dividend) }
    var quotient = [UInt32](repeating: 0, count: dividend.count)
    var remainder: [UInt32] = []
    let bits = Int(bitLength(dividend))
    for bit in stride(from: bits - 1, through: 0, by: -1) {
      remainder = shiftLeft(remainder, by: 1)
      if getBit(dividend, bit) {
        if remainder.isEmpty { remainder = [1] } else { remainder[0] |= 1 }
      }
      if compareMagnitude(remainder, divisor) >= 0 {
        remainder = subtractMagnitude(remainder, divisor)
        quotient[bit / 32] |= UInt32(1) << UInt32(bit % 32)
      }
    }
    return (normalized(quotient), normalized(remainder))
  }

  private static func shiftLeft(_ value: [UInt32], by count: Int) -> [UInt32] {
    guard !value.isEmpty && count > 0 else { return value }
    let words = count / 32
    let bits = count % 32
    var out = [UInt32](repeating: 0, count: words)
    var carry: UInt64 = 0
    for limb in value {
      let shifted = (UInt64(limb) << UInt64(bits)) | carry
      out.append(UInt32(truncatingIfNeeded: shifted))
      carry = shifted >> 32
    }
    if carry != 0 { out.append(UInt32(carry)) }
    return out
  }

  private static func shiftRight(_ value: [UInt32], by count: Int) -> [UInt32] {
    guard !value.isEmpty && count > 0 else { return value }
    let words = count / 32
    guard words < value.count else { return [] }
    let bits = count % 32
    var out = [UInt32](repeating: 0, count: value.count - words)
    if bits == 0 {
      for i in words..<value.count { out[i - words] = value[i] }
    } else {
      var carry: UInt32 = 0
      for i in stride(from: value.count - 1, through: words, by: -1) {
        out[i - words] = (value[i] >> UInt32(bits)) | carry
        carry = value[i] << UInt32(32 - bits)
      }
    }
    return normalized(out)
  }

  private static func bitLength(_ value: [UInt32]) -> UInt64 {
    guard let top = value.last else { return 0 }
    return UInt64(value.count - 1) * 32 + UInt64(32 - top.leadingZeroBitCount)
  }

  private static func getBit(_ value: [UInt32], _ index: Int) -> Bool {
    let limb = index / 32
    return limb < value.count && value[limb] & (UInt32(1) << UInt32(index % 32)) != 0
  }

  private static func trailingZeroCount(_ value: [UInt32]) -> UInt64 {
    for (index, limb) in value.enumerated() where limb != 0 {
      return UInt64(index) * 32 + UInt64(limb.trailingZeroBitCount)
    }
    return 0
  }

  private static func negateTwos(_ value: inout [UInt32]) {
    var carry: UInt64 = 1
    for index in value.indices {
      let result = UInt64(~value[index]) + carry
      value[index] = UInt32(truncatingIfNeeded: result)
      carry = result >> 32
    }
  }
}

extension UInt64 {
  fileprivate func saturatingSubtract(_ value: UInt64) -> UInt64 {
    self >= value ? self - value : 0
  }
}
