/**
 * Faber TypeScript runtime — the `float` namespace.
 *
 * Generated TypeScript files `import { float } from "@faber/runtime"` and call
 * `float.f16BitsToF32(bits)` for the raw-bits conversions between `b16` and
 * the half-width floats (`f16`, `bf16`). The binary carriers `b32`/`b64` go
 * through `DataView` in the emitted expression itself; the half widths have no
 * JS carrier, so the decode and encode live here, mirroring the Rust runtime
 * helpers byte for byte (`faber::float::f16_bits_to_f32` and friends).
 *
 * The namespace also carries the float-parity members: `power` restores two
 * IEEE `pow` results V8 historically misses, and `atan2`/`hypot` recompute the
 * two-operand elementary functions in BigInt fixed point so printed output
 * matches a correctly rounded libm (and therefore the MIR runner) bit for bit.
 *
 * `f16` and `bf16` are carried as a JS `number` holding the half value exactly
 * (the width-agnostic float-carrier model). Every one of the 65536 bit
 * patterns round-trips bit-identically through the decode/encode pair; a NaN
 * payload that vanishes in the narrow becomes the quiet NaN `0x7e00`.
 */

const scratch = new ArrayBuffer(4);
const scratchView = new DataView(scratch);
const scratch64 = new ArrayBuffer(8);
const scratch64View = new DataView(scratch64);

/** The `f32` whose bit pattern is `bits` (unsigned). */
function f32FromBits(bits: number): number {
  scratchView.setUint32(0, bits >>> 0);
  return scratchView.getFloat32(0);
}

/** The unsigned `f32` bit pattern of `value` (rounded to nearest). */
function f32Bits(value: number): number {
  scratchView.setFloat32(0, value);
  return scratchView.getUint32(0);
}

/** The `f32` an IEEE half-float bit pattern denotes. */
export function f16BitsToF32(bits: number): number {
  const sign = (bits >>> 15) & 1;
  const exponent = (bits >>> 10) & 0x1f;
  const mantissa = bits & 0x3ff;
  if (exponent === 0) {
    if (mantissa === 0) {
      return sign === 1 ? -0 : 0;
    }
    const value = mantissa * 2 ** -24;
    return sign === 1 ? -value : value;
  }
  if (exponent === 0x1f) {
    return f32FromBits((sign << 31) | 0x7f800000 | (mantissa << 13));
  }
  const value = (1 + mantissa / 1024) * 2 ** (exponent - 15);
  return sign === 1 ? -value : value;
}

/** The IEEE half-float bit pattern of an `f32`, rounded to nearest even. */
export function f32ToF16Bits(value: number): number {
  const bits = f32Bits(value);
  const sign = (bits >>> 16) & 0x8000;
  const exponent = (bits >>> 23) & 0xff;
  const mantissa = bits & 0x7fffff;
  if (exponent === 0xff) {
    if (mantissa === 0) {
      return (sign | 0x7c00) >>> 0;
    }
    const payload = mantissa >>> 13;
    return (sign | 0x7c00 | (payload === 0 ? 0x0200 : payload)) >>> 0;
  }
  const halfExponent = exponent - 112;
  if (halfExponent >= 0x1f) {
    return (sign | 0x7c00) >>> 0;
  }
  if (halfExponent <= 0) {
    if (halfExponent < -10) {
      return sign;
    }
    // Subnormal half: shift the 24-bit significand down and round.
    const significand = mantissa | 0x800000;
    const shift = 14 - halfExponent;
    let out = significand >>> shift;
    const remainder = significand & ((1 << shift) - 1);
    const halfway = 1 << (shift - 1);
    if (remainder > halfway || (remainder === halfway && (out & 1) === 1)) {
      out += 1;
    }
    return (sign | out) >>> 0;
  }
  let out = (halfExponent << 10) | (mantissa >>> 13);
  const remainder = mantissa & 0x1fff;
  if (remainder > 0x1000 || (remainder === 0x1000 && (out & 1) === 1)) {
    // A carry out of the mantissa bumps the exponent, up to infinity.
    out += 1;
  }
  return (sign | out) >>> 0;
}

/** The `f32` a bfloat16 bit pattern denotes (the top half of an `f32`). */
export function bf16BitsToF32(bits: number): number {
  return f32FromBits(bits << 16);
}

/** The bfloat16 bit pattern of an `f32`, rounded to nearest even. */
export function f32ToBf16Bits(value: number): number {
  const bits = f32Bits(value);
  if (Number.isNaN(value)) {
    const top = (bits >>> 16) & 0xffff;
    return ((top & 0x007f) === 0 ? top | 0x0040 : top) >>> 0;
  }
  const rounded = (bits + (0x7fff + ((bits >>> 16) & 1))) >>> 0;
  return (rounded >>> 16) >>> 0;
}

/** The IEEE half-float bit pattern of an `f64`, rounded directly to nearest even without intermediate `f32` rounding. */
export function f64ToF16Bits(value: number): number {
  scratch64View.setFloat64(0, value);
  const bits = scratch64View.getBigUint64(0);
  const sign = Number((bits >> 48n) & 0x8000n);
  const exponent = Number((bits >> 52n) & 0x7ffn);
  const mantissa = bits & 0x000f_ffff_ffff_ffffn;
  if (exponent === 0x7ff) {
    if (mantissa === 0n) {
      return (sign | 0x7c00) >>> 0;
    }
    const payload = Number(mantissa >> 42n);
    return (sign | 0x7c00 | (payload === 0 ? 0x0200 : payload)) >>> 0;
  }
  const halfExponent = exponent - 1008;
  if (halfExponent >= 0x1f) {
    return (sign | 0x7c00) >>> 0;
  }
  if (halfExponent <= 0) {
    if (halfExponent < -10) {
      return sign;
    }
    const significand = mantissa | 0x0010_0000_0000_0000n;
    const shift = BigInt(43 - halfExponent);
    let out = significand >> shift;
    const remainder = significand & ((1n << shift) - 1n);
    const halfway = 1n << (shift - 1n);
    if (remainder > halfway || (remainder === halfway && (out & 1n) === 1n)) {
      out += 1n;
    }
    return (sign | Number(out)) >>> 0;
  }
  let out = (halfExponent << 10) | Number(mantissa >> 42n);
  const remainder = mantissa & 0x0000_03ff_ffff_ffffn;
  const halfway = 0x0000_0200_0000_0000n;
  if (remainder > halfway || (remainder === halfway && (out & 1) === 1)) {
    out += 1;
  }
  return (sign | out) >>> 0;
}

/** The bfloat16 bit pattern of an `f64`, rounded directly to nearest even without intermediate `f32` rounding. */
export function f64ToBf16Bits(value: number): number {
  scratch64View.setFloat64(0, value);
  const bits = scratch64View.getBigUint64(0);
  const sign = Number((bits >> 48n) & 0x8000n);
  const exponent = Number((bits >> 52n) & 0x7ffn);
  const mantissa = bits & 0x000f_ffff_ffff_ffffn;
  if (exponent === 0x7ff) {
    if (mantissa === 0n) {
      return (sign | 0x7f80) >>> 0;
    }
    const payload = Number(mantissa >> 45n);
    return (sign | 0x7f80 | ((payload & 0x007f) === 0 ? 0x0040 : payload)) >>> 0;
  }
  const bfExponent = exponent - 896;
  if (bfExponent >= 0xff) {
    return (sign | 0x7f80) >>> 0;
  }
  if (bfExponent <= 0) {
    if (bfExponent < -7) {
      return sign;
    }
    const significand = mantissa | 0x0010_0000_0000_0000n;
    const shift = BigInt(46 - bfExponent);
    let out = significand >> shift;
    const remainder = significand & ((1n << shift) - 1n);
    const halfway = 1n << (shift - 1n);
    if (remainder > halfway || (remainder === halfway && (out & 1n) === 1n)) {
      out += 1n;
    }
    return (sign | Number(out)) >>> 0;
  }
  let out = (bfExponent << 7) | Number(mantissa >> 45n);
  const remainder = mantissa & 0x0000_1fff_ffff_ffffn;
  const halfway = 0x0000_1000_0000_0000n;
  if (remainder > halfway || (remainder === halfway && (out & 1) === 1)) {
    out += 1;
  }
  return (sign | out) >>> 0;
}

/** The IEEE half-float bit pattern of an integer (`number | bigint`), rounded to nearest even without intermediate `f64` double-rounding. */
export function intToF16Bits(value: number | bigint): number {
  if (typeof value === "number") {
    return f64ToF16Bits(value);
  }
  if (value === 0n) {
    return 0;
  }
  const sign = value < 0n ? 0x8000 : 0;
  const abs = value < 0n ? -value : value;
  if (abs >= 65520n) {
    return (sign | 0x7c00) >>> 0;
  }
  return f64ToF16Bits(Number(value));
}

/** The bfloat16 bit pattern of an integer (`number | bigint`), rounded to nearest even without intermediate `f64` double-rounding. */
export function intToBf16Bits(value: number | bigint): number {
  if (typeof value === "number") {
    return f64ToBf16Bits(value);
  }
  if (value === 0n) {
    return 0;
  }
  const sign = value < 0n ? 0x8000 : 0;
  const abs = value < 0n ? -value : value;
  const bits = abs.toString(2).length;
  if (bits <= 53) {
    return f64ToBf16Bits(Number(value));
  }
  const sh = BigInt(bits - 8);
  let sig = abs >> sh;
  const rem = abs - (sig << sh);
  const half = 1n << (sh - 1n);
  if (rem > half || (rem === half && (sig & 1n) === 1n)) {
    sig += 1n;
  }
  let exp = bits - 1;
  if (sig === 256n) {
    sig = 128n;
    exp += 1;
  }
  const bfExp = exp + 127;
  if (bfExp >= 0xff) {
    return (sign | 0x7f80) >>> 0;
  }
  return (sign | (bfExp << 7) | Number(sig & 0x7fn)) >>> 0;
}

/** IEEE 753 pow conformance: JS `Math.pow` keeps two historical NaNs where the
 * runner follows IEEE 754 — `pow(±1, NaN)` and `pow(±1, ±∞)` are 1, and
 * `pow(NaN, ±0)` is 1. Every other case is `Math.pow` exactly. */
export function power(x: number, y: number): number {
  if (y === 0) return 1;
  if (Number.isNaN(y)) return x === 1 || x === -1 ? 1 : NaN;
  if (!Number.isFinite(y) && (x === 1 || x === -1)) return 1;
  return Math.pow(x, y);
}

/** Fractional bits of the fixed-point working precision (~51 decimal digits). */
const SCALE_BITS = 168;
/** `1.0` in fixed point. */
const ONE = 1n << BigInt(SCALE_BITS);
/** `π` in fixed point, rounded to nearest at the working scale. */
const PI = 0x3243f6a8885a308d313198a2e03707344a40938222an;
/** `π/2` in fixed point, rounded to nearest at the working scale. */
const PI_OVER_2 = 0x1921fb54442d18469898cc51701b839a252049c1115n;

const fixedScratch = new ArrayBuffer(8);
const fixedScratchView = new DataView(fixedScratch);
/** Packing view for the subnormal result grid in `toDouble`. */
const packedView = new DataView(new ArrayBuffer(8));

/** One nonnegative finite double split exactly into `mantissa * 2^exponent`. */
type Parts = { mantissa: bigint; exponent: number };

/** Split `|value|` (any finite double) into an exact `(mantissa, exponent)` pair. */
function decompose(value: number): Parts {
  fixedScratchView.setFloat64(0, value);
  const bits = fixedScratchView.getBigUint64(0);
  const biased = Number((bits >> 52n) & 0x7ffn);
  const fraction = bits & ((1n << 52n) - 1n);
  if (biased === 0) {
    // Subnormal (or zero): the implicit bit is absent and the value is
    // `fraction * 2^-1074` exactly.
    return { mantissa: fraction, exponent: -1074 };
  }
  return { mantissa: fraction | (1n << 52n), exponent: biased - 1075 };
}

/** Divide positive integers to nearest (`(2a + b) / 2b`, half rounds up). */
function divNearest(numerator: bigint, denominator: bigint): bigint {
  return ((numerator << 1n) + denominator) / (denominator << 1n);
}

/** `floor(sqrt(n))` for a nonnegative integer by Newton iteration from a power of two. */
function isqrt(n: bigint): bigint {
  if (n < 2n) {
    return n;
  }
  let x = 1n << BigInt(Math.ceil(n.toString(2).length / 2));
  for (;;) {
    const y = (x + n / x) >> 1n;
    if (y >= x) {
      return x;
    }
    x = y;
  }
}

/** Square root in fixed point: nearest `s` with `s * 2^-SCALE_BITS ≈ sqrt(v * 2^-SCALE_BITS)`. */
function sqrtFixed(v: bigint): bigint {
  const n = v << BigInt(SCALE_BITS);
  const root = isqrt(n);
  const below = n - root * root;
  const above = (root + 1n) * (root + 1n) - n;
  return below <= above ? root : root + 1n;
}

/** `atan(t)` for `0 ≤ t ≤ 1` in fixed point. Five half-angle reductions bring
 * the argument under `1/(1+√2)^5 ≈ 0.034`, where the alternating Taylor series
 * reaches the working scale in under twenty terms; the angle scales back by
 * the same power of two. Every step rounds once at the working scale, so the
 * total error stays below 2^-160 of the result. */
function atanFixed(t: bigint): bigint {
  let h = t;
  for (let step = 0; step < 5; step++) {
    const squared = (h * h) >> BigInt(SCALE_BITS);
    h = divNearest(h << BigInt(SCALE_BITS), ONE + sqrtFixed(ONE + squared));
  }
  const hSquared = (h * h) >> BigInt(SCALE_BITS);
  let term = h;
  let sum = h;
  let k = 1n;
  for (;;) {
    term = (term * hSquared) >> BigInt(SCALE_BITS);
    if (term === 0n) {
      break;
    }
    // The denominator is a plain integer, so the quotient keeps the scale.
    const piece = divNearest(term, 2n * k + 1n);
    sum = k % 2n === 1n ? sum - piece : sum + piece;
    k += 1n;
  }
  return sum << 5n;
}

/** Round a nonnegative fixed-point magnitude to the nearest double, ties to even. */
function toDouble(magnitude: bigint, exponent: number, negative: boolean): number {
  const bits = magnitude.toString(2).length;
  let mantissa: bigint;
  let bias: number;
  if (bits <= 53) {
    mantissa = magnitude;
    bias = exponent;
  } else {
    const shift = BigInt(bits - 54);
    const quotient = magnitude >> shift;
    const remainder = magnitude - (quotient << shift);
    mantissa = quotient >> 1n;
    if ((quotient & 1n) === 1n && (remainder !== 0n || (mantissa & 1n) === 1n)) {
      mantissa += 1n;
    }
    bias = exponent + bits - 53;
  }
  if (bias >= -1074) {
    // EDGE: at or above the minimum normal the grid carries 53 significant
    // bits, so a 53-bit mantissa times `2 ** bias` (which itself never
    // underflows down to `2 ** -1074`) is exactly the double being built —
    // the multiply rounds nothing.
    const value = Number(mantissa) * 2 ** bias;
    return negative ? -value : value;
  }
  // EDGE: the result is subnormal or rounds up to the minimum normal, where
  // the grid carries only 52 explicit bits. Rounding the working precision to
  // a 53-bit mantissa first and multiplying again would round twice: the
  // 53-bit grid coincides with the half-unit grid of the subnormals whenever
  // the bias is -1075, so the extraction can land exactly on a midpoint and
  // the multiply's ties-to-even then picks the wrong side of a true value
  // that is not a midpoint. Round the full working precision once, in integer
  // arithmetic, onto the 2^-1074 grid and pack the bits directly.
  //
  // The gate guarantees `-(exponent + 1074) >= 1`: in the <= 53-bit path
  // `bias = exponent <= -1075`, and in the extraction path `bits >= 54` gives
  // `exponent = bias - bits + 53 <= -1076`.
  const shift = BigInt(-(exponent + 1074));
  const quotient = magnitude >> shift;
  const remainder = magnitude - (quotient << shift);
  const half = 1n << (shift - 1n);
  let units = quotient;
  if (remainder > half || (remainder === half && (quotient & 1n) === 1n)) {
    units += 1n;
  }
  packedView.setBigUint64(0, units | (negative ? 1n << 63n : 0n));
  return packedView.getFloat64(0);
}

/** Whether `left` exceeds `right` as exact doubles. */
function exceeds(left: Parts, right: Parts): boolean {
  if (left.exponent !== right.exponent) {
    return left.exponent > right.exponent;
  }
  return left.mantissa > right.mantissa;
}

/** The fixed-point ratio `numerator/denominator` at the working scale, at most 1. */
function ratioAtScale(numerator: Parts, denominator: Parts): bigint {
  // EDGE: the smaller value's exponent is never above the larger one's, so
  // only the denominator side can need a (possibly huge) positive shift.
  const diff = numerator.exponent - denominator.exponent;
  if (diff >= 0) {
    return divNearest(numerator.mantissa << BigInt(SCALE_BITS + diff), denominator.mantissa);
  }
  return divNearest(
    numerator.mantissa << BigInt(SCALE_BITS),
    denominator.mantissa << BigInt(-diff),
  );
}

/** Correctly rounded `atan2(y, x)`: V8 implements `Math.atan2` with fdlibm,
 * which sits one ulp off the libm result the MIR runner and the Rust target
 * print on roughly one input in six (an empirical sweep). Faber compares
 * printed output byte for byte, so finite nonzero operands are recomputed in
 * BigInt fixed point with far more precision than a double carries and the
 * result rounds once, host-independent and identical to a correct libm. IEEE
 * special cases (zero, infinity, NaN) are exact constants everywhere and defer
 * to the built-in. */
export function atan2(y: number, x: number): number {
  if (Number.isNaN(y) || Number.isNaN(x) || !Number.isFinite(y) || !Number.isFinite(x) || y === 0 || x === 0) {
    return Math.atan2(y, x);
  }
  if (x > 0 && Math.abs(y) < x * 2 ** -40) {
    // EDGE: a ratio below 2^-40 underflows the working scale, and
    // atan(t) = t - t^3/3 agrees with t to better than 2^-80 relative
    // there, so the correctly rounded result is the correctly rounded
    // quotient itself. The near-π quadrants (x < 0) never underflow.
    return y / x;
  }
  const yNegative = y < 0;
  const xNegative = x < 0;
  const a = decompose(Math.abs(y));
  const b = decompose(Math.abs(x));
  const swapped = exceeds(a, b);
  const [numerator, denominator] = swapped ? [b, a] : [a, b];
  let angle = atanFixed(ratioAtScale(numerator, denominator));
  if (swapped) {
    angle = PI_OVER_2 - angle;
  }
  if (xNegative) {
    angle = PI - angle;
  }
  // The result carries the sign of `y` in every quadrant with finite,
  // nonzero operands.
  return toDouble(angle, -SCALE_BITS, yNegative);
}

/** Correctly rounded `hypot(y, x)` for the same reason as `atan2`: V8's
 * `Math.hypot` diverges from a correct libm on roughly one input in four.
 * Both squares are summed exactly at the larger operand's exponent and the
 * root rounds once to the nearest double. A result beyond the double range is
 * infinity, as IEEE `hypot` overflows without trapping; IEEE special operands
 * defer to the built-in. */
export function hypot(y: number, x: number): number {
  if (Number.isNaN(y) || Number.isNaN(x) || !Number.isFinite(y) || !Number.isFinite(x)) {
    return Math.hypot(y, x);
  }
  const a = decompose(Math.abs(y));
  const b = decompose(Math.abs(x));
  if (a.mantissa === 0n) {
    return Math.abs(x);
  }
  if (b.mantissa === 0n) {
    return Math.abs(y);
  }
  const top = Math.max(a.exponent, b.exponent);
  // An operand more than the working scale below the larger one cannot move
  // any bit of the double result; dropping it keeps the shift nonnegative.
  const drop = (parts: Parts): bigint => {
    const shift = SCALE_BITS + parts.exponent - top;
    return shift <= 0 ? 0n : parts.mantissa << BigInt(shift);
  };
  const squares = drop(a) ** 2n + drop(b) ** 2n;
  const root = isqrt(squares);
  const below = squares - root * root;
  const above = (root + 1n) * (root + 1n) - squares;
  const magnitude = below <= above ? root : root + 1n;
  return toDouble(magnitude, top - SCALE_BITS, false);
}
