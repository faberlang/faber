// @ts-ignore TS5097: Node loads the source extension; consumer tsc does not.
import { raise } from "./trap.ts";
/**
 * Faber TypeScript runtime — the `exact` namespace.
 *
 * 64-bit integer cells use the runner's split carrier: exact safe integers are
 * ordinary JS numbers and larger values are BigInts. Narrow integers stay
 * numbers. Integer helpers retain the fast number path when its result is
 * exact, and switch to BigInt before an operation could round.
 */

export type Integer = number | bigint;
const MAX_SAFE_BIGINT = 9007199254740991n;
const MIN_SAFE_BIGINT = -MAX_SAFE_BIGINT;

function asBig(v: Integer): bigint {
  if (typeof v === "bigint") return v;
  if (!Number.isSafeInteger(v)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
  return BigInt(v);
}

/**
 * Normalize an exact result to its carrier. An expression has no width of its
 * own, so any magnitude passes; the store applies the cell's bounds.
 */
export function normalize(v: Integer): Integer {
  if (typeof v === "number") {
    if (!Number.isSafeInteger(v)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    return v + 0;
  }
  return v >= MIN_SAFE_BIGINT && v <= MAX_SAFE_BIGINT ? Number(v) : v;
}

/** A literal outside the 64-bit integer carrier is a store failure. */
export function chkLiteral(v: number | string): never {
  throw raise(String(v) + " does not fit in `i64`", 70); // 70: ProgramLogic (store)
}

export function chk(v: Integer): Integer {
  return normalize(v);
}

export function add(a: Integer, b: Integer): Integer {
  if (typeof a === "number" && typeof b === "number") {
    if (!Number.isSafeInteger(a) || !Number.isSafeInteger(b)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    const result = a + b;
    if (Number.isSafeInteger(result)) return result + 0;
  }
  return normalize(asBig(a) + asBig(b));
}

export function sub(a: Integer, b: Integer): Integer {
  if (typeof a === "number" && typeof b === "number") {
    if (!Number.isSafeInteger(a) || !Number.isSafeInteger(b)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    const result = a - b;
    if (Number.isSafeInteger(result)) return result + 0;
  }
  return normalize(asBig(a) - asBig(b));
}

export function mul(a: Integer, b: Integer): Integer {
  if (typeof a === "number" && typeof b === "number") {
    if (!Number.isSafeInteger(a) || !Number.isSafeInteger(b)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    const result = a * b;
    if (Number.isSafeInteger(result)) return result + 0;
  }
  return normalize(asBig(a) * asBig(b));
}

/** Floor division: rounds toward negative infinity. */
export function div(a: Integer, b: Integer, zeroError = "integer division failed"): Integer {
  if (typeof a === "number" && typeof b === "number") {
    if (!Number.isSafeInteger(a) || !Number.isSafeInteger(b)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    if (b === 0) throw raise(zeroError, 70); // 70: ProgramLogic (arithmetic)
    const remainder = a % b;
    const quotient = (a - remainder) / b;
    const floor = remainder !== 0 && (remainder < 0) !== (b < 0) ? quotient - 1 : quotient;
    if (Number.isSafeInteger(floor)) return floor + 0;
  }
  const x = asBig(a), y = asBig(b);
  if (y === 0n) throw raise(zeroError, 70); // 70: ProgramLogic (arithmetic)
  let q = x / y;
  if (x % y !== 0n && (x < 0n) !== (y < 0n)) q -= 1n;
  return normalize(q);
}

/** Floor remainder: the result takes the divisor's sign. */
export function mod(a: Integer, b: Integer, zeroError = "integer division failed"): Integer {
  if (typeof a === "number" && typeof b === "number") {
    if (!Number.isSafeInteger(a) || !Number.isSafeInteger(b)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    if (b === 0) throw raise(zeroError, 70); // 70: ProgramLogic (arithmetic)
    let remainder = a % b;
    if (remainder !== 0 && (remainder < 0) !== (b < 0)) remainder += b;
    return remainder + 0;
  }
  const x = asBig(a), y = asBig(b);
  if (y === 0n) throw raise(zeroError, 70); // 70: ProgramLogic (arithmetic)
  let r = x % y;
  if (r !== 0n && (r < 0n) !== (y < 0n)) r += y;
  return normalize(r);
}

function shiftCount(n: Integer): bigint {
  const count = asBig(n);
  if (count < 0n) throw raise("negative shift count", 70); // 70: ProgramLogic (arithmetic)
  return count;
}

export function shl(a: Integer, n: Integer): Integer {
  const count = shiftCount(n);
  if (a === 0 || a === 0n) return 0;
  // No static width is larger, so only an unchecked count gets here.
  if (count > 65535n) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
  if (typeof a === "number" && count <= 53n) {
    if (!Number.isSafeInteger(a)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    const result = a * 2 ** Number(count);
    if (Number.isSafeInteger(result)) return result + 0;
  }
  return normalize(asBig(a) << count);
}

export function shr(a: Integer, n: Integer): Integer {
  const count = shiftCount(n);
  if (typeof a === "number") {
    if (!Number.isSafeInteger(a)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    if (count > 53n) return a < 0 ? -1 : 0;
    return Math.floor(a / 2 ** Number(count)) + 0;
  }
  if (count > 1_000_000n) return a < 0n ? -1 : 0;
  return normalize(a >> count);
}

/** Floor remainder of two floats: the divisor's sign, never JS's truncating `%`. */
export function floatRem(a: number, b: number): number {
  const r = a % b;
  return r === 0 ? (b < 0 ? -0 : 0) : (r < 0) !== (b < 0) ? r + b : r;
}

export function neg(a: Integer): Integer {
  if (typeof a === "number") {
    if (!Number.isSafeInteger(a)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    const result = -a;
    if (Number.isSafeInteger(result)) return result + 0;
  }
  return normalize(-asBig(a));
}

export function not(a: Integer): Integer {
  if (typeof a === "number") {
    if (!Number.isSafeInteger(a)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    const result = -a - 1;
    if (Number.isSafeInteger(result)) return result + 0;
  }
  return normalize(~asBig(a));
}

export function abs(a: Integer): Integer {
  if (typeof a === "number") {
    if (!Number.isSafeInteger(a)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    return Math.abs(a) + 0;
  }
  return normalize(a < 0n ? -a : a);
}

export function pow(base: Integer, exponent: Integer): Integer {
  if (typeof base === "number" && typeof exponent === "number") {
    if (!Number.isSafeInteger(base) || !Number.isSafeInteger(exponent)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    if (exponent < 0) throw raise("integer power failed: negative exponent", 70); // 70: ProgramLogic (arithmetic)
    let e = exponent;
    let b = base;
    let accumulator = 1;
    while (e > 0) {
      if (e % 2 !== 0) {
        accumulator *= b;
        if (!Number.isSafeInteger(accumulator)) break;
      }
      e = Math.floor(e / 2);
      if (e > 0) {
        b *= b;
        if (!Number.isSafeInteger(b)) break;
      }
    }
    if (e === 0 && Number.isSafeInteger(accumulator)) return accumulator + 0;
  }
  let e = asBig(exponent);
  if (e < 0n) throw raise("integer power failed: negative exponent", 70); // 70: ProgramLogic (arithmetic)
  let b = asBig(base), accumulator = 1n;
  while (e > 0n) {
    if ((e & 1n) !== 0n) accumulator *= b;
    e >>= 1n;
    if (e > 0n) b *= b;
  }
  return normalize(accumulator);
}

/** The signed high part of `a` (above bit 32). */
export function hi(a: Integer): number {
  if (typeof a === "number") {
    if (!Number.isSafeInteger(a)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    return Math.floor(a / 4294967296);
  }
  return Number(a >> 32n);
}

/** The unsigned low 32-bit part of `a`. */
export function lo(a: Integer): number {
  if (typeof a === "number") {
    if (!Number.isSafeInteger(a)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    const high = Math.floor(a / 4294967296);
    return a - high * 4294967296;
  }
  return Number(BigInt.asUintN(32, a));
}

/** Rejoin a high part and a low 32-bit part into one value. */
export function join(high: number, low: number): Integer {
  if (Number.isSafeInteger(high) && Number.isSafeInteger(low)) {
    const result = high * 4294967296 + (low >>> 0);
    if (Number.isSafeInteger(result)) return result + 0;
  }
  return normalize((BigInt(high) << 32n) + BigInt(low >>> 0));
}

function numberBitwise(a: Integer, b: Integer, op: (a: number, b: number) => number): Integer | undefined {
  if (typeof a !== "number" || typeof b !== "number") return undefined;
  if (!Number.isSafeInteger(a) || !Number.isSafeInteger(b)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
  const ah = Math.floor(a / 4294967296), bh = Math.floor(b / 4294967296);
  const al = a - ah * 4294967296, bl = b - bh * 4294967296;
  const high = op(ah, bh), low = op(al, bl);
  const result = high * 4294967296 + (low >>> 0);
  return Number.isSafeInteger(result) ? result + 0 : undefined;
}

export function and(a: Integer, b: Integer): Integer {
  return numberBitwise(a, b, (x, y) => x & y) ?? normalize(asBig(a) & asBig(b));
}
export function or(a: Integer, b: Integer): Integer {
  return numberBitwise(a, b, (x, y) => x | y) ?? normalize(asBig(a) | asBig(b));
}
export function xor(a: Integer, b: Integer): Integer {
  return numberBitwise(a, b, (x, y) => x ^ y) ?? normalize(asBig(a) ^ asBig(b));
}

/** Trapping stores normalize wide cells, but narrow cells retain number. */
export function store(v: Integer, lo: bigint, hi: bigint, ty: string, pos: string, extra: string): Integer;
export function store(v: Integer, lo: number, hi: number, ty: string, pos: string, extra: string): number;
export function store(v: Integer, lo: Integer, hi: Integer, ty: string, pos: string, extra: string): Integer {
  if (typeof lo === "number" && typeof hi === "number" && typeof v === "number") {
    if (!Number.isSafeInteger(v)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    if (v < lo || v > hi) {
      throw raise(String(v) + " does not fit in `" + ty + "` (" + pos + ")" + extra +
        (lo === 0 && v < 0 ? " (a negative value cannot be stored in an unsigned slot)" : ""), 70); // 70: ProgramLogic (store)
    }
    return v + 0;
  }
  if (typeof lo === "bigint" && typeof hi === "bigint" && typeof v === "number" && Number.isSafeInteger(v)) {
    if (v < lo || v > hi) {
      throw raise(String(v) + " does not fit in `" + ty + "` (" + pos + ")" + extra +
        (lo === 0n && v < 0 ? " (a negative value cannot be stored in an unsigned slot)" : ""), 70); // 70: ProgramLogic (store)
    }
    return v + 0;
  }
  const value = asBig(v), lower = asBig(lo), upper = asBig(hi);
  if (value < lower || value > upper) {
    const pastI64 = value < -9223372036854775808n || value > 9223372036854775807n;
    throw raise(String(value) + " does not fit in `" + ty + "` (" + pos + ")" + extra +
      (pastI64 ? " (integer overflow)" : "") +
      (lower === 0n && value < 0n ? " (a negative value cannot be stored in an unsigned slot)" : ""), 70); // 70: ProgramLogic (store)
  }
  const result = normalize(value);
  return typeof lo === "bigint" ? result : Number(result);
}

/** The saturating store clamps once at its destination. */
export function clamp(v: Integer, lo: bigint, hi: bigint): Integer;
export function clamp(v: Integer, lo: number, hi: number): number;
export function clamp(v: Integer, lo: Integer, hi: Integer): Integer {
  if (typeof lo === "number" && typeof hi === "number" && typeof v === "number") {
    if (!Number.isSafeInteger(v)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    return v < lo ? lo : v > hi ? hi : v + 0;
  }
  if (typeof lo === "bigint" && typeof hi === "bigint" && typeof v === "number" && Number.isSafeInteger(v)) {
    return v < lo ? normalize(lo) : v > hi ? normalize(hi) : v + 0;
  }
  const value = asBig(v), lower = asBig(lo), upper = asBig(hi);
  const result = value < lower ? lower : value > upper ? upper : value;
  const normalized = normalize(result);
  return typeof lo === "bigint" ? normalized : Number(normalized);
}

/** The wrapping store reduces modulo 2^bits, signed or unsigned. */
export function wrap(v: Integer, bits: 64, signed: boolean): Integer;
export function wrap(v: Integer, bits: number, signed: boolean): number;
export function wrap(v: Integer, bits: number, signed: boolean): Integer {
  if (bits < 64 && typeof v === "number") {
    if (!Number.isSafeInteger(v)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    const modulus = 2 ** bits;
    let result = v % modulus;
    if (result < 0) result += modulus;
    if (signed && result >= modulus / 2) result -= modulus;
    return result + 0;
  }
  if (bits === 64 && typeof v === "number" && Number.isSafeInteger(v) && (signed || v >= 0)) {
    return v + 0;
  }
  const value = asBig(v);
  const result = signed ? BigInt.asIntN(bits, value) : BigInt.asUintN(bits, value);
  const normalized = normalize(result);
  return bits === 64 ? normalized : Number(normalized);
}

/** Integer `÷`: true division of exact integers as an f64. */
export function trueDiv(a: Integer, b: Integer): number {
  const divisor = Number(b);
  if (divisor === 0) throw raise("integer division failed", 70); // 70: ProgramLogic (arithmetic)
  return Number(a) / divisor;
}
export function trueDivF32(a: Integer, b: Integer): number {
  if (Number(b) === 0) throw raise("integer division failed", 70); // 70: ProgramLogic (arithmetic)
  return Math.fround(Number(a) / Number(b));
}

/** Normalize an exact integer for JS APIs that only accept numbers. */
export function number(v: Integer): number { return Number(v); }

/** Compare an integer exactly with a floating-point value. */
export function cmpIntFloat(integer: Integer, value: number): number | null {
  if (Number.isNaN(value)) return null;
  if (value === Infinity) return -1;
  if (value === -Infinity) return 1;
  if (typeof integer === "number") {
    if (!Number.isSafeInteger(integer)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    return integer < value ? -1 : integer > value ? 1 : 0;
  }
  // BigInt(number) captures the exact integer represented by this binary float.
  const whole = BigInt(Math.trunc(value));
  if (integer < whole) return -1;
  if (integer > whole) return 1;
  if (Number.isInteger(value)) return 0;
  return value > 0 ? -1 : 1;
}

/** Compare a float exactly with an integer, in float-then-integer argument order. */
export function cmpFloatInt(value: number, integer: Integer): number | null {
  const comparison = cmpIntFloat(integer, value);
  return comparison === null || comparison === 0 ? comparison : -comparison;
}

export function cmp(a: Integer, b: Integer): number {
  if (typeof a === "number" && typeof b === "number") {
    if (!Number.isSafeInteger(a) || !Number.isSafeInteger(b)) throw raise("integer overflow", 70); // 70: ProgramLogic (arithmetic)
    return a < b ? -1 : a > b ? 1 : 0;
  }
  const x = asBig(a), y = asBig(b);
  return x < y ? -1 : x > y ? 1 : 0;
}
