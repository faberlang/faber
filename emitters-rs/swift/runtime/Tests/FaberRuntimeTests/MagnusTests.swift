import FaberRuntime
import XCTest

final class MagnusTests: XCTestCase {
  func testCanonicalParsingRadicesAndFormatting() throws {
    XCTAssertEqual(try Magnus.parse("-000000"), .zero())
    XCTAssertEqual(try Magnus.parse("+ff", radix: .hex), Magnus(255 as Int64))
    XCTAssertEqual(try Magnus.parse("0777", radix: .oct).description, "511")
    XCTAssertEqual(try Magnus.parse("101", radix: .bin).toString(radix: .bin), "101")
    XCTAssertEqual(
      try Magnus.parse("-123456789012345678901234567890").description,
      "-123456789012345678901234567890")
    XCTAssertEqual(try Magnus.parse("123456789", base: 36).toString(base: 36), "123456789")
    for invalid in ["", "+", "-", "12x", " 1", "0x10"] {
      XCTAssertThrowsError(try Magnus.parse(invalid))
    }
  }

  func testSignedArithmeticOrderingAndFloorDivision() throws {
    let a = try Magnus.parse("123456789012345678901234567890")
    let b = try Magnus.parse("98765432109876543210")
    XCTAssertEqual((a + b).description, "123456789111111111011111111100")
    XCTAssertEqual((a - b).description, "123456788913580246791358024680")
    XCTAssertEqual((b * Magnus(-3 as Int64)).description, "-296296296329629629630")
    XCTAssertTrue(Magnus(-1 as Int64) < .zero())
    XCTAssertTrue(
      try Magnus.parse("-7").quotientAndRemainderFloor(dividingBy: Magnus(3 as Int64)).quotient
        == Magnus(-3 as Int64))
    XCTAssertEqual(
      try Magnus.parse("-7").remainderFloor(dividingBy: Magnus(3 as Int64)), Magnus(2 as Int64))
    XCTAssertEqual(
      try Magnus.parse("7").quotientAndRemainderFloor(dividingBy: Magnus(-3 as Int64)).quotient,
      Magnus(-3 as Int64))
    XCTAssertEqual(
      try Magnus.parse("7").remainderFloor(dividingBy: Magnus(-3 as Int64)), Magnus(-2 as Int64))
    XCTAssertThrowsError(try Magnus(3 as Int64).dividedFloor(by: .zero())) { error in
      XCTAssertEqual(error as? MagnusError, .divisionByZero)
    }
  }

  func testShiftsPowersBitwiseAndBoundedOperations() throws {
    let wide = try Magnus.one().shiftLeft(200)
    XCTAssertEqual(
      wide.description, "1606938044258990275541962092341162602522202993782792835301376")
    XCTAssertEqual(Magnus(-3 as Int64).shiftRight(1), Magnus(-2 as Int64))
    XCTAssertEqual(Magnus(-1 as Int64).shiftRight(UInt64.max), Magnus(-1 as Int64))
    XCTAssertEqual(try Magnus(0 as Int64).shiftLeft(by: Magnus.one().shiftLeft(100)), .zero())
    XCTAssertEqual(try Magnus(3 as Int64).power(Magnus(20 as Int64)).description, "3486784401")
    XCTAssertEqual(try Magnus(-1 as Int64).power(Magnus.one().shiftLeft(70)), Magnus(1 as Int64))
    XCTAssertThrowsError(try Magnus(3 as Int64).power(Magnus(2 as Int64), ceilingBits: 3))
    XCTAssertEqual(
      try Magnus(3 as Int64).multipliedWithin(Magnus(5 as Int64), ceilingBits: 4),
      Magnus(15 as Int64))
    XCTAssertThrowsError(
      try Magnus(3 as Int64).multipliedWithin(Magnus(5 as Int64), ceilingBits: 3))
    XCTAssertEqual(Magnus(-42 as Int64).bitwiseAnd(Magnus(15 as Int64)), Magnus(6 as Int64))
    XCTAssertEqual(Magnus(-42 as Int64).bitwiseOr(Magnus(15 as Int64)), Magnus(-33 as Int64))
    XCTAssertEqual(Magnus(-1 as Int64).bitwiseXor(Magnus(-1 as Int64)), .zero())
    XCTAssertEqual(Magnus(0 as Int64).bitwiseNot(), Magnus(-1 as Int64))
    XCTAssertThrowsError(try Magnus.one().shiftLeft(by: Magnus(-1 as Int64))) { error in
      XCTAssertEqual(error as? MagnusError, .negativeShift)
    }
  }

  func testWordConversionsAndTwoComplementBytes() throws {
    let huge = try Magnus.parse("340282366920938463463374607431768211455")
    XCTAssertEqual(huge.toUInt128Words()?.high, UInt64.max)
    XCTAssertEqual(huge.toUInt128Words()?.low, UInt64.max)
    XCTAssertNil((huge + .one()).toUInt128Words())
    XCTAssertEqual(Magnus(signedHigh: -1, low: UInt64.max), Magnus(-1 as Int64))
    XCTAssertEqual(Magnus(signedHigh: Int64.min, low: 0).toInt128Words()?.high, Int64.min)
    for value in [
      Magnus.zero(), Magnus(127 as Int64), Magnus(128 as Int64), Magnus(-1 as Int64),
      Magnus(-128 as Int64), Magnus(-129 as Int64),
    ] {
      XCTAssertEqual(Magnus.fromBytesBigEndian(value.toBytesBigEndian()), value)
      XCTAssertEqual(Magnus.fromBytesLittleEndian(value.toBytesLittleEndian()), value)
    }
    XCTAssertEqual(Magnus.fromBytesBigEndian([0xff, 0xff, 0xff]), Magnus(-1 as Int64))
    XCTAssertEqual(Magnus.zero().toBytesBigEndian(), [0])
  }

  func testFloatingConversionsAndNormalization() throws {
    XCTAssertEqual(try Magnus.fromDouble(-0.5), .zero())
    XCTAssertEqual(try Magnus.fromDouble(12.9), Magnus(12 as Int64))
    XCTAssertEqual(try Magnus.fromDouble(-12.9), Magnus(-12 as Int64))
    XCTAssertEqual(try Magnus.fromDouble(9_007_199_254_740_992).toDouble(), 9_007_199_254_740_992)
    XCTAssertEqual(
      try Magnus.fromDouble(Double.greatestFiniteMagnitude).toDouble(),
      Double.greatestFiniteMagnitude)
    XCTAssertEqual(
      (try Magnus.one().shiftLeft(53) + Magnus(1 as Int64)).toDouble(), 9_007_199_254_740_992)
    let base = try Magnus.one().shiftLeft(100)
    let halfULP = try Magnus.one().shiftLeft(47)
    XCTAssertEqual((base + halfULP).toDouble(), pow(2.0, 100))
    XCTAssertEqual((base + halfULP + Magnus.one()).toDouble(), pow(2.0, 100) + pow(2.0, 48))
    let maxFiniteInteger = try Magnus.one().shiftLeft(1024) - Magnus.one().shiftLeft(971)
    XCTAssertEqual(maxFiniteInteger.toDouble(), Double.greatestFiniteMagnitude)
    let overflowTie = try Magnus.one().shiftLeft(1024) - Magnus.one().shiftLeft(970)
    XCTAssertEqual(overflowTie.toDouble(), .infinity)
    XCTAssertThrowsError(try Magnus.fromDouble(.infinity)) { error in
      XCTAssertEqual(error as? MagnusError, .notFinite)
    }
    XCTAssertEqual(try Magnus.parse("-0"), .zero())
  }
}
