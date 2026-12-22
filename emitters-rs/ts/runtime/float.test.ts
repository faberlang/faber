import assert from "node:assert/strict";
import test from "node:test";
import { float } from "./index.ts";

const view = new DataView(new ArrayBuffer(4));

function f32Bits(value: number): number {
  view.setFloat32(0, value);
  return view.getUint32(0);
}

function f32FromBits(bits: number): number {
  view.setUint32(0, bits);
  return view.getFloat32(0);
}

/** Whether a 16-bit pattern is a NaN pattern at its own width. */
function isNaNPattern(bits: number, exponentMask: number, mantissaMask: number): boolean {
  return (bits & exponentMask) === exponentMask && (bits & mantissaMask) !== 0;
}

// Documented decode patterns: `(bits, decoded f32 bits, label)`. `1.5` is the
// mantissa row: `1.0` and the subnormal/Inf rows alone leave a wrong mantissa
// divisor (`1024.0`) decoding identically.
const documented: [number, number, string][] = [
  [0x3c00, 0x3f800000, "1.0"],
  [0x3e00, 0x3fc00000, "1.5"],
  [0x0001, 0x33800000, "subnormal 2^-24"],
  [0x7c00, 0x7f800000, "+Inf"],
  [0xfc00, 0xff800000, "-Inf"],
];

test("f16 decode matches documented patterns bit for bit", () => {
  for (const [bits, expected, label] of documented) {
    assert.equal(f32Bits(float.f16BitsToF32(bits)), expected, `${label} (0x${bits.toString(16)})`);
  }
});

test("f16 decode keeps signed zero and Inf", () => {
  assert.equal(f32Bits(float.f16BitsToF32(0x0000)), f32Bits(0));
  assert.equal(f32Bits(float.f16BitsToF32(0x8000)), f32Bits(-0));
  assert.ok(Number.isNaN(float.f16BitsToF32(0x7e00)));
  assert.ok(Number.isNaN(float.f16BitsToF32(0xfe00)));
});

test("f16 decode negates through the sign bit", () => {
  assert.equal(f32Bits(float.f16BitsToF32(0xbc00)), f32Bits(-1));
  assert.equal(f32Bits(float.f16BitsToF32(0x8001)), f32Bits(-(2 ** -24)));
});

// JS carries every NaN as one value, so a NaN payload does not survive the
// decode/encode pair. Every finite pattern round-trips bit-identically; a NaN
// pattern re-encodes to a NaN pattern (the quiet NaN is exact).
test("f16 round trips every non-NaN pattern and keeps NaN a NaN", () => {
  for (let bits = 0; bits <= 0xffff; bits += 1) {
    const back = float.f32ToF16Bits(float.f16BitsToF32(bits));
    if (isNaNPattern(bits, 0x7c00, 0x03ff)) {
      assert.ok(isNaNPattern(back, 0x7c00, 0x03ff), `NaN pattern 0x${bits.toString(16)} -> 0x${back.toString(16)}`);
    } else {
      assert.equal(back, bits, `pattern 0x${bits.toString(16)}`);
    }
  }
  assert.equal(float.f32ToF16Bits(float.f16BitsToF32(0x7e00)), 0x7e00);
  assert.equal(float.f32ToF16Bits(float.f16BitsToF32(0xfe00)), 0xfe00);
});

test("f16 encode rounds to nearest even", () => {
  assert.equal(float.f32ToF16Bits(1.0), 0x3c00);
  assert.equal(float.f32ToF16Bits(-1.5), 0xbe00);
  assert.equal(float.f32ToF16Bits(0.0), 0x0000);
  assert.equal(float.f32ToF16Bits(-0.0), 0x8000);
  assert.equal(float.f32ToF16Bits(1.0 + 2 ** -11), 0x3c00);
  assert.equal(float.f32ToF16Bits(1.0 + 3 * 2 ** -11), 0x3c02);
  assert.equal(float.f32ToF16Bits(65504.0), 0x7bff);
  assert.equal(float.f32ToF16Bits(65519.0), 0x7bff);
  assert.equal(float.f32ToF16Bits(65520.0), 0x7c00);
  assert.equal(float.f32ToF16Bits(-Infinity), 0xfc00);
  assert.equal(float.f32ToF16Bits(2 ** -24), 0x0001);
  assert.equal(float.f32ToF16Bits(2 ** -25), 0x0000);
  assert.equal(float.f32ToF16Bits(1.5 * 2 ** -25), 0x0001);
  assert.equal(float.f32ToF16Bits(-(2 ** -26)), 0x8000);
  assert.equal(float.f32ToF16Bits(2 ** -14), 0x0400);
});

test("f16 encode canonicalises a NaN to the quiet NaN", () => {
  assert.equal(float.f32ToF16Bits(NaN), 0x7e00);
  assert.equal(float.f32ToF16Bits(f32FromBits(0x7f800001)), 0x7e00);
});

test("bf16 decode is the top half of an f32", () => {
  assert.equal(f32Bits(float.bf16BitsToF32(0x3f80)), f32Bits(1.0));
  assert.equal(f32Bits(float.bf16BitsToF32(0xc000)), f32Bits(-2.0));
  assert.equal(f32Bits(float.bf16BitsToF32(0x7f80)), f32Bits(Infinity));
});

test("bf16 round trips every non-NaN pattern and keeps NaN a NaN", () => {
  for (let bits = 0; bits <= 0xffff; bits += 1) {
    const back = float.f32ToBf16Bits(float.bf16BitsToF32(bits));
    if (isNaNPattern(bits, 0x7f80, 0x007f)) {
      assert.ok(isNaNPattern(back, 0x7f80, 0x007f), `NaN pattern 0x${bits.toString(16)} -> 0x${back.toString(16)}`);
    } else {
      assert.equal(back, bits, `pattern 0x${bits.toString(16)}`);
    }
  }
});

test("bf16 encode rounds to nearest even", () => {
  assert.equal(float.f32ToBf16Bits(1.0), 0x3f80);
  assert.equal(float.f32ToBf16Bits(1.0 + 2 ** -8), 0x3f80);
  assert.equal(float.f32ToBf16Bits(1.0 + 3 * 2 ** -8), 0x3f82);
  assert.equal(float.f32ToBf16Bits(Infinity), 0x7f80);
  assert.equal(float.f32ToBf16Bits(-Infinity), 0xff80);
  assert.equal(float.f32ToBf16Bits(NaN), 0x7fc0);
  assert.equal(float.f32ToBf16Bits(f32FromBits(0x7f800001)), 0x7fc0);
});

test("f64ToF16Bits rounds directly without intermediate f32 double-rounding", () => {
  // Exact midpoint (1 + 2^-11) ties to even -> 1.0 (0x3c00).
  assert.equal(float.f16BitsToF32(float.f64ToF16Bits(1.00048828125)), 1.0);
  // Just below midpoint -> 1.0.
  assert.equal(float.f16BitsToF32(float.f64ToF16Bits(1.00048828125 - 2 ** -30)), 1.0);
  // Just above midpoint -> 1.0009765625 (f32ToF16Bits would double-round to 1.0).
  assert.equal(float.f16BitsToF32(float.f64ToF16Bits(1.00048828125 + 2 ** -30)), 1.0009765625);
  // Subnormal midpoint (2^-25) ties to even -> 0.0; just above -> 2^-24.
  assert.equal(float.f64ToF16Bits(2 ** -25), 0x0000);
  assert.equal(float.f64ToF16Bits(2 ** -25 + 2 ** -55), 0x0001);
  // Signed zero, overflow, infinity, and NaN.
  assert.equal(float.f64ToF16Bits(-0), 0x8000);
  assert.equal(float.f64ToF16Bits(65536.0), 0x7c00);
  assert.equal(float.f64ToF16Bits(-Infinity), 0xfc00);
  assert.equal(float.f64ToF16Bits(NaN), 0x7e00);
});

test("f64ToBf16Bits rounds directly without intermediate f32 double-rounding", () => {
  // Exact midpoint (1 + 2^-8) ties to even -> 1.0 (0x3f80).
  assert.equal(float.bf16BitsToF32(float.f64ToBf16Bits(1.00390625)), 1.0);
  // Just below midpoint -> 1.0.
  assert.equal(float.bf16BitsToF32(float.f64ToBf16Bits(1.00390625 - 2 ** -30)), 1.0);
  // Just above midpoint -> 1.0078125 (f32ToBf16Bits would double-round to 1.0).
  assert.equal(float.bf16BitsToF32(float.f64ToBf16Bits(1.00390625 + 2 ** -30)), 1.0078125);
  // Integer midpoint 33685504 (2^25 + 2^17) ties to even 33554432; 33685505 rounds up to 33816576.
  assert.equal(float.bf16BitsToF32(float.f64ToBf16Bits(33685504)), 33554432);
  assert.equal(float.bf16BitsToF32(float.f64ToBf16Bits(33685505)), 33816576);
  // Subnormal midpoint (2^-134) ties to even -> 0.0; just above -> 2^-133.
  assert.equal(float.f64ToBf16Bits(2 ** -134), 0x0000);
  assert.equal(float.f64ToBf16Bits(2 ** -134 + 2 ** -164), 0x0001);
  // Signed zero, overflow, infinity, and NaN.
  assert.equal(float.f64ToBf16Bits(-0), 0x8000);
  assert.equal(float.f64ToBf16Bits(1e39), 0x7f80);
  assert.equal(float.f64ToBf16Bits(-Infinity), 0xff80);
  assert.equal(float.f64ToBf16Bits(NaN), 0x7fc0);
});

test("intToBf16Bits rounds bigint inputs directly without intermediate f64 double-rounding", () => {
  assert.equal(float.intToBf16Bits(2n ** 62n + 2n ** 54n + 1n), 0x5e81);
  assert.equal(float.intToBf16Bits(2n ** 62n + 2n ** 54n), 0x5e80);
  assert.equal(float.intToBf16Bits(2n ** 62n + 2n ** 55n + 2n ** 54n), 0x5e82);
  assert.equal(float.intToBf16Bits(-(2n ** 62n + 2n ** 54n + 1n)), 0xde81);
  assert.equal(float.intToBf16Bits((1n << 63n) - 1n), 0x5f00);
  assert.equal(float.intToBf16Bits(1n << 128n), 0x7f80);
  assert.equal(float.intToBf16Bits((1n << 128n) - (1n << 119n)), 0x7f80);
  assert.equal(float.intToBf16Bits(0n), 0);
  assert.equal(float.intToBf16Bits(33685505), float.f64ToBf16Bits(33685505));
  assert.equal(float.intToBf16Bits(33685504), float.f64ToBf16Bits(33685504));
});

test("intToF16Bits rounds bigint and number inputs directly", () => {
  assert.equal(float.intToF16Bits(65504n), 0x7bff);
  assert.equal(float.intToF16Bits(65519n), 0x7bff);
  assert.equal(float.intToF16Bits(65520n), 0x7c00);
  assert.equal(float.intToF16Bits(-65520n), 0xfc00);
  assert.equal(float.intToF16Bits(0n), 0);
  assert.equal(float.intToF16Bits(65519), 0x7bff);
  assert.equal(float.intToF16Bits(65520), 0x7c00);
});

// Correctly rounded expectations captured from the host libm (the same values
// the MIR runner and the Rust target produce). V8's fdlibm `Math.atan2`/
// `Math.hypot` disagree with several of these by one ulp, which is the gap the
// fixed-point members close; both must match every row bit for bit.
const LIBM_TABLE: [number, number, number, number][] = [
  [5.0, 12.0, 0.3947911196997615, 13.0],
  [3.0, 4.0, 0.6435011087932844, 5.0],
  [4.0, 3.0, 0.9272952180016122, 5.0],
  [-76386844.34900758, -67007.57927128536, -1.5716735401770545, 76386873.73898208],
  [8.194081262862046, -92500868.31160302, 3.1415925650059626, 92500868.31160338],
  [1e200, 1e200, 0.7853981633974483, 1.414213562373095e200],
  [9e-200, 1e200, 0.0, 1e200],
  [1e-300, 1e300, 0.0, 1e300],
  [-1.0, 2.0, -0.4636476090008061, 2.23606797749979],
  [2.0, -1.0, 2.0344439357957027, 2.23606797749979],
  [-3.0, -4.0, -2.498091544796509, 5.0],
  [1.7976931348623157e308, 1.7976931348623157e308, 0.7853981633974483, Infinity],
  [5e-324, 1e308, 0.0, 1e308],
  [2.2250738585072014e-308, 1.0, 2.2250738585072014e-308, 1.0],
  [-95240.89298036275, 119544.7721609918, -0.6727233204612902, 152845.60918364764],
  [848421.1680474586, -68699.8598004533, 1.6515938139705568, 851198.0669195718],
  [15682.546124542248, 174769.6576997938, 0.08949297508044932, 175471.8652817354],
  [-630679.3122902468, 23817.278083611047, -1.5330497812648118, 631128.8756555278],
  [259765.44043360394, 585953.7450399052, 0.41728557663527005, 640952.3191080241],
  [-811753.0875415631, -393197.47475094907, -2.0218705456810246, 901968.5855304407],
  [-818658.9250163212, 619289.068734355, -0.9231686972652308, 1026509.3210306194],
  [386876.96508247824, -916239.327260308, 2.7420583003117467, 994569.3997554171],
  [964386.8415975566, 929515.5622511336, 0.8038084782230601, 1339418.2172546228],
  [307845.0670676809, 231125.40915714158, 0.9267931101524143, 384951.34767391195],
  [-685011.8097196751, -969998.5261007901, -2.5267185148076408, 1187492.4505415307],
  [56762.53234095755, -880897.78966229, 3.077244478279451, 882724.7027865859],
  [-6.195834744041418e-44, 1.9923616990570105e184, -3.109794143791221e-228, 1.9923616990570105e184],
  [-3.474132949034705e-91, 3824822952.8153434, -9.083120949369682e-101, 3824822952.8153434],
  [-4.5369558641672474e-207, -8.534023680088465e-8, -3.141592653589793, 8.534023680088465e-8],
  [-1.864425242296428e273, 9.913832833123983e-206, -1.5707963267948966, 1.864425242296428e273],
  [4.156192429958989e31, 5.159800980935379e234, 8.054947168147455e-204, 5.159800980935379e234],
  [-4.219201053715958e-220, 1.2628452131581125e-181, -3.341027870838276e-39, 1.2628452131581125e-181],
];

test("atan2 matches a correctly rounded libm bit for bit", () => {
  for (const [y, x, atan2Expected] of LIBM_TABLE) {
    const actual = float.atan2(y, x);
    assert.ok(
      Object.is(actual, atan2Expected),
      `atan2(${y}, ${x}) = ${actual}, expected ${atan2Expected}`,
    );
  }
});

test("hypot matches a correctly rounded libm bit for bit", () => {
  for (const [y, x, , hypotExpected] of LIBM_TABLE) {
    const actual = float.hypot(y, x);
    assert.ok(
      Object.is(actual, hypotExpected),
      `hypot(${y}, ${x}) = ${actual}, expected ${hypotExpected}`,
    );
  }
});

test("the fixed-point members disagree with V8 somewhere, so the table is not vacuous", () => {
  // V8's fdlibm results for these rows sit one ulp away from the libm
  // expectations above; the accurate members must not simply delegate.
  assert.notEqual(Math.atan2(5, 12), 0.3947911196997615);
  assert.notEqual(Math.hypot(8.194081262862046, -92500868.31160302), 92500868.31160338);
});

// The subnormal window, where every operand is k*2^-1074 for an integer k:
// the expected values are the exactly rounded integer hypotenuses on that
// grid — j = isqrt(a^2 + b^2), rounding up exactly when a^2 + b^2 > j^2 + j
// (the true irrational root is never itself a midpoint, since j^2 + j + 1/4
// is not an integer) — verified by exact rational arithmetic over the exact
// k each literal parses to. macOS libm agrees with every row below, but the
// pinned values are the correctly rounded ones — the table convention this
// file already documents, libm not being correctly rounded everywhere.
//   (5e-324, 5e-324): k 1,1 -> 1 -> 5e-324
//   (1e-323, 5e-324): k 2,1 -> 2 -> 1e-323
//   (1.5e-323, 2e-323): k 3,4 -> 5 -> 2.5e-323 (the 3-4-5 triangle, exact)
//   (1e-310, 2e-310): k 20240225330731,40480450661462 -> 45258519719428
//   (2.2250738585072014e-308 pair): the largest subnormal twice; the root
//     k 6369051672525773 crosses the range boundary into a normal result.
// The double-rounding rows are counterexamples a 320k-pair randomized sweep
// (uniform, boundary-hugging, near-midpoint and exact-triple families)
// found in the earlier two-step scaling: rounding the working precision to
// a 53-bit mantissa and multiplying again rounds twice, and with a bias of
// -1075 the 53-bit grid coincides with the subnormal half-unit grid, so the
// multiply's ties-to-even picked the wrong side of a true value that is not
// a midpoint. The near-midpoint rows are (t^2, t) pairs, whose exact root
// is t^2 + 1/2 - 1/(8t^2): integer slack zero, the closest approach to a
// midpoint the grid allows.
const SUBNORMAL_TABLE: [number, number, number][] = [
  [5e-324, 5e-324, 5e-324],
  [1e-323, 5e-324, 1e-323],
  [1.5e-323, 2e-323, 2.5e-323],
  [1e-310, 2e-310, 2.2360679774998e-310],
  [2.2250738585072014e-308, 2.2250738585072014e-308, 3.1467296279827175e-308],
  [5e-324, 1.0, 1.0],
  [5e-324, 0.0, 5e-324],
  // double-rounding counterexamples (units a, b -> expected units)
  [1.075396585462073e-308, 1.5563453110323286e-308, 1.891742197868357e-308], // 2176626920965114, 3150077978772105 -> 3828928835250797
  [1.04520901592924e-309, 4.168095976645818e-309, 4.29714858452798e-309], // 211552660001195, 843632017674249 -> 869752556304783
  [5.336107809712387e-309, 1.089805560135641e-308, 1.2134317551767353e-308], // 1080040244576525, 2205791010382895 -> 2456013214824161
  [1.195204052495349e-308, 1.6380883912503926e-308, 2.027768799604778e-308], // 2419119933870878, 3315527815056269 -> 4104249742262675
  // near-midpoint slack-zero pairs (t^2, t)
  [3.31561837e-316, 2.2250737921948334e-308, 2.2250737921948334e-308], // 67108863, 4503599493152769 -> 4503599493152769
  [8.289046e-317, 1.390671161567e-309, 1.390671161567e-309], // 16777216, 281474976710656 -> 281474976710656
];

test("hypot stays correctly rounded through the subnormal window", () => {
  for (const [y, x, expected] of SUBNORMAL_TABLE) {
    const actual = float.hypot(y, x);
    assert.ok(
      Object.is(actual, expected),
      `hypot(${y}, ${x}) = ${actual}, expected ${expected}`,
    );
  }
});

test("IEEE special operands defer to the exact built-in constants", () => {
  assert.ok(Object.is(float.atan2(0, -1), Math.PI));
  assert.ok(Object.is(float.atan2(-0, -1), -Math.PI));
  assert.ok(Object.is(float.atan2(1, 0), Math.PI / 2));
  assert.ok(Object.is(float.atan2(-1, Infinity), -0));
  assert.ok(Number.isNaN(float.atan2(NaN, 1)));
  assert.ok(Number.isNaN(float.atan2(1, NaN)));
  assert.equal(float.hypot(Infinity, NaN), Infinity);
  assert.ok(Number.isNaN(float.hypot(NaN, 3)));
  assert.ok(Object.is(float.hypot(-0, 0), 0));
  assert.equal(float.hypot(0, -5), 5);
});
